from __future__ import annotations

import base64
from pathlib import Path

import httpx

from reel_workflow.llm import IMAGE_MODEL, api_key

IMAGE_URLS = (
    "https://api.grok.com/v1/images/generations",
    "https://api.x.ai/v1/images/generations",
)


def generate_still(prompt: str, dest: Path) -> str:
    key = api_key()
    if not key:
        raise RuntimeError("XAI_API_KEY is not set")
    payload = {
        "model": IMAGE_MODEL,
        "prompt": prompt,
        "aspect_ratio": "9:16",
        "response_format": "b64_json",
        "n": 1,
    }
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last_error = "image request failed"
    with httpx.Client(timeout=120) as client:
        for url in IMAGE_URLS:
            response = client.post(url, headers=headers, json=payload)
            if response.status_code >= 400:
                last_error = f"{url} returned {response.status_code}"
                continue
            data = response.json()["data"][0]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if data.get("b64_json"):
                dest.write_bytes(base64.b64decode(data["b64_json"]))
                return str(dest)
            if data.get("url"):
                image = client.get(data["url"], timeout=60)
                image.raise_for_status()
                dest.write_bytes(image.content)
                return str(dest)
            last_error = f"{url} returned no image data"
    raise RuntimeError(last_error)
