"""RAG answering over any OpenAI-compatible chat endpoint.

Provider-agnostic: only `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` select the
backend (local llama.cpp, OpenRouter, ...). Retrieved passages are placed in the
prompt and answered with a single `/chat/completions` call.
"""

import asyncio

from app import config
from app.clients.llm import get_openai_client, llm_slot
from app.guardrails import check_passages, check_scope, check_text
from app.services.retrieval import (
    RetrievalGroup,
    flatten,
    format_groups,
    retrieve_for_question,
)
from app.telemetry import tracer

SYSTEM_PROMPT = (
    "You answer questions using ONLY the enterprise passages given as Evidence "
    "in the user message. Cite each claim as [Title]. If the passages do not "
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
def _chat_completion(messages: list[dict]) -> str:
    client = get_openai_client(
        config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_TIMEOUT
    )
    with llm_slot(config.LLM_BASE_URL):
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
    scope_verified: bool = False,
    question_checked: bool = False,
) -> str:
    """Grounded answer from the retrieved passages via one chat completion.

    Guardrails: the question is screened BEFORE retrieval (Tier 1-3 ladder,
    raises GuardViolation) and the retrieved chunks are screened BEFORE they
    enter the LLM context (catches indirect injection via poisoned docs).
    The scope gate runs LAST, so only injection-clean questions pay its
    judge round-trip; out-of-scope questions raise OutOfScopeViolation.
    `scope_verified` means the caller already enforced the scope gate and
    `question_checked` that it already ran the injection ladder on the question.

    Every guard, retrieval and LLM call here is blocking, so each runs in a
    worker thread to keep the event loop free for other requests."""
    if not question_checked:
        await asyncio.to_thread(check_text, question, label="question")
    if groups is None:
        groups = await asyncio.to_thread(
            retrieve_for_question, question, authorized_groups
        )
    await asyncio.to_thread(check_passages, flatten(groups))
    if not scope_verified:
        await asyncio.to_thread(check_scope, question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Evidence:\n{format_groups(groups)}\n\nQuestion: {question}",
        },
    ]
    return await asyncio.to_thread(_chat_completion, messages)
