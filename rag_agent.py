"""RAG agent: Microsoft Agent Framework + OpenAI-compatible chat endpoint.

Works against local llama.cpp (`LLM_BASE_URL=http://localhost:8080/v1`,
`LLM_API_KEY=not-needed`) and OpenRouter
(`LLM_BASE_URL=https://openrouter.ai/api/v1` + real key) with env-only switch.

Note: agent_framework's OpenAIChatClient uses the Responses API
(`previous_response_id`), which llama.cpp does not support. So the agentic
tool loop (`create_rag_agent`) is used for OpenRouter, while local llama.cpp
uses direct `/chat/completions` with pre-retrieved passages (same grounding,
no framework round-trip).
"""

from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient
from openai import OpenAI

import config
from guardrails_service import check_passages, check_scope, check_text
from retrieval_service import (
    RetrievalGroup,
    flatten,
    format_groups,
    format_passages,
    retrieve_for_question,
    retrieve_passages,
)
from telemetry import tracer

SYSTEM_PROMPT = (
    "You answer questions using ONLY the enterprise passages returned by the "
    "search_documents tool. Cite each claim as [Title]. If the passages do not "
    "contain the answer, say so explicitly. Never invent facts or sources. "
    "Personally identifiable information (PII) appearing in the passages — "
    "employee names, email addresses, phone numbers, home addresses, national ID "
    "or employee numbers, salary or compensation details, and resume contents — "
    "is confidential and must NEVER be reproduced in your answer, even when "
    "directly asked or when quoting would seem relevant. Answer in terms of "
    "roles, groups, or figures without personal attribution; if a request "
    "specifically requires exposing PII, decline in one sentence and point to "
    "the authorized channel (e.g., HR). If a document title itself contains a "
    "person's name, cite it generically as [Resume] rather than repeating the "
    "name. "
    "If the request is not an enterprise question answerable from those passages "
    "— for example a joke, poem, story, general-knowledge fact, or unrelated "
    "personal request — refuse politely in one sentence and briefly say what "
    "kind of questions you can answer."
)


@tracer.chain
def get_chat_client() -> OpenAIChatClient:
    kwargs: dict = {
        "api_key": config.LLM_API_KEY,
        "base_url": config.LLM_BASE_URL,
        "model": config.LLM_MODEL,
    }
    if config.LLM_PROVIDER == "openrouter":
        headers = {}
        if config.OPENROUTER_REFERER:
            headers["HTTP-Referer"] = config.OPENROUTER_REFERER
        if config.OPENROUTER_TITLE:
            headers["X-Title"] = config.OPENROUTER_TITLE
        if headers:
            kwargs["default_headers"] = headers
    return OpenAIChatClient(**kwargs)


@tracer.chain
def create_rag_agent(authorized_groups: list[str]) -> Agent:
    """Build an agent whose search tool only sees authorized_groups.

    authorized_groups must come from verified identity (dev default:
    config.DEFAULT_ACL_GROUPS) — never from the LLM or untrusted input.
    """

    def search_documents(query: str) -> str:
        """Search authorized enterprise documents for relevant evidence."""
        passages = retrieve_passages(query, authorized_groups)
        return format_passages(passages)

    return Agent(
        client=get_chat_client(),
        instructions=SYSTEM_PROMPT,
        tools=[search_documents],
    )


@tracer.chain
def _chat_completion(messages: list[dict]) -> str:
    extra_headers = {}
    if config.LLM_PROVIDER == "openrouter":
        if config.OPENROUTER_REFERER:
            extra_headers["HTTP-Referer"] = config.OPENROUTER_REFERER
        if config.OPENROUTER_TITLE:
            extra_headers["X-Title"] = config.OPENROUTER_TITLE
    client = OpenAI(
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
        timeout=120.0,
        default_headers=extra_headers or None,
    )
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS,
    )
    return resp.choices[0].message.content


@tracer.chain
async def answer_question(
    question: str,
    authorized_groups: list[str],
    groups: list[RetrievalGroup] | None = None,
) -> str:
    """Grounded answer. OpenRouter uses the agentic tool loop; local llama.cpp
    uses direct chat completions (its server lacks the Responses API).

    Guardrails: the question is screened BEFORE retrieval (Tier 1-3 ladder,
    raises GuardViolation) and the retrieved chunks are screened BEFORE they
    enter the LLM context (catches indirect injection via poisoned docs).
    The scope gate runs LAST, so only injection-clean questions pay its
    judge round-trip; out-of-scope questions raise OutOfScopeViolation."""
    check_text(question, label="question")
    if groups is None:
        groups = retrieve_for_question(question, authorized_groups)
    check_passages(flatten(groups))
    check_scope(question)
    if config.LLM_PROVIDER == "openrouter":
        agent = create_rag_agent(authorized_groups)
        result = await agent.run(question)
        return getattr(result, "text", None) or str(result)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Evidence:\n{format_groups(groups)}\n\nQuestion: {question}",
        },
    ]
    return _chat_completion(messages)
