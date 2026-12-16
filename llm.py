"""All LLM calls live here. If your own RAG uses another provider, change only this file."""

import json
import os

import anthropic

GEN_MODEL = os.environ.get("GEN_MODEL", "claude-opus-5-5")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-opus-5-5")

# Reads ANTHROPIC_API_KEY, or the login saved by `ant auth login`.
client = anthropic.Anthropic()


class LLMRefused(Exception):
    """The model declined to answer (stop_reason == "refusal")."""


def _call(model: str, system: str, user: str, output_config: dict) -> str:
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config=output_config,
        # If the model declines on safety grounds, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise LLMRefused(str(response.stop_details))
    # Opus 5.5 also returns "thinking" blocks; we only want the final text.
    return "".join(block.text for block in response.content if block.type == "text").strip()


def ask_text(system: str, user: str) -> str:
    """Used by the RAG pipeline to write an answer."""
    return _call(GEN_MODEL, system, user, {"effort": "low"})


def ask_json(system: str, user: str, schema: dict) -> dict:
    """Used by the judge. The API guarantees the reply matches `schema`."""
    text = _call(
        JUDGE_MODEL,
        system,
        user,
        {"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
    )
    return json.loads(text)
