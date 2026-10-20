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

import httpx
from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient
from phoenix.otel import register

import config
from retrieval_service import format_passages, retrieve_passages

tracer_provider = register(
    project_name="rag_demo",
)


tracer = tracer_provider.get_tracer(__name__)

SYSTEM_PROMPT = (
    "You answer questions using ONLY the enterprise passages returned by the "
    "search_documents tool. Cite each claim as [Title]. If the passages do not "
    "contain the answer, say so explicitly. Never invent facts or sources."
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
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"}
    if config.LLM_PROVIDER == "openrouter":
        if config.OPENROUTER_REFERER:
            headers["HTTP-Referer"] = config.OPENROUTER_REFERER
        if config.OPENROUTER_TITLE:
            headers["X-Title"] = config.OPENROUTER_TITLE
    resp = httpx.post(
        f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers=headers,
        json={
            "model": config.LLM_MODEL,
            "messages": messages,
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": config.LLM_MAX_TOKENS,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


@tracer.chain
async def answer_question(
    question: str, authorized_groups: list[str], passages: list[dict] | None = None
) -> str:
    """Grounded answer. OpenRouter uses the agentic tool loop; local llama.cpp
    uses direct chat completions (its server lacks the Responses API)."""
    if passages is None:
        passages = retrieve_passages(question, authorized_groups)
    if config.LLM_PROVIDER == "openrouter":
        agent = create_rag_agent(authorized_groups)
        result = await agent.run(question)
        return getattr(result, "text", None) or str(result)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Evidence:\n{format_passages(passages)}\n\nQuestion: {question}",
        },
    ]
    return _chat_completion(messages)
