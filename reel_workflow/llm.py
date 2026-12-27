from __future__ import annotations

import os
from typing import Any, TypeVar

from pydantic import BaseModel

from reel_workflow.env import load_env

load_env()

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.environ.get("GROK_MODEL", "grok-4.7")
IMAGE_MODEL = os.environ.get("GROK_IMAGE_MODEL", "grok-imagine-image-2.0")
DEFAULT_BASE_URL = os.environ.get("XAI_API_BASE") or os.environ.get("GROK_API_BASE") or "https://api.grok.com/v1"
DEFAULT_REASONING = os.environ.get("GROK_REASONING_EFFORT", "low")


def api_key() -> str | None:
    return os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY")


def chat_model(temperature: float = 0.4):
    from langchain_xai import ChatXAI

    key = api_key()
    if not key:
        raise RuntimeError("XAI_API_KEY is not set")
    return ChatXAI(
        model=DEFAULT_MODEL,
        temperature=temperature,
        api_key=key,
        base_url=DEFAULT_BASE_URL,
        use_responses_api=True,
        reasoning_effort=DEFAULT_REASONING,
    )


def structured(schema: type[T], system: str, user: str, temperature: float = 0.3) -> T:
    model = chat_model(temperature=temperature).with_structured_output(schema)
    result = model.invoke(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(parts).strip()
    return str(content).strip()


def citation_urls(message: Any) -> list[str]:
    found: list[str] = []
    buckets = [
        getattr(message, "additional_kwargs", None) or {},
        getattr(message, "response_metadata", None) or {},
    ]
    for bucket in buckets:
        citations = bucket.get("citations") if isinstance(bucket, dict) else None
        if not citations:
            continue
        for item in citations:
            if isinstance(item, str) and item.startswith("http"):
                found.append(item)
            elif isinstance(item, dict):
                url = item.get("url") or item.get("uri")
                if isinstance(url, str) and url.startswith("http"):
                    found.append(url)
    # Preserve order while dropping duplicates.
    return list(dict.fromkeys(found))


def research_with_search(system: str, user: str) -> str:
    model = chat_model(temperature=0.2).bind_tools([{"type": "web_search"}])
    message = model.invoke(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )
    notes = message_text(message.content)
    citations = citation_urls(message)
    if citations:
        notes = notes + "\n\nCitations:\n" + "\n".join(f"- {url}" for url in citations)
    if not notes:
        raise RuntimeError("Grok research returned no notes")
    return notes
