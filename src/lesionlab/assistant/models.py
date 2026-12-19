"""One short client for both chat models and for the embeddings. No extra packages.

Ollama and Azure OpenAI accept the same request, so only the address and the sign-in differ.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

OLLAMA = "http://localhost:11434/v1"
LOCAL_MODEL = "llama3.2:3b"
AZURE_MODEL = "gpt-4.1-mini"
EMBEDDER = "nomic-embed-text"
MAX_TOKENS = 300
SEED = 1


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    tokens_in: int
    tokens_out: int
    seconds: float
    blocked: bool = False  # stopped by the provider's own content filter

    def as_dict(self) -> dict:
        return asdict(self)


def _post(url: str, body: dict, token: str | None, tries: int = 5) -> dict:
    """Send one request. A busy or restarting server is asked again, with growing pauses."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if attempt == tries or (e.code != 429 and e.code < 500):
                raise
            wait = float(e.headers.get("Retry-After") or 2**attempt)
        except urllib.error.URLError:
            if attempt == tries:
                raise
            wait = 2**attempt
        time.sleep(min(wait, 60))
    raise AssertionError("unreachable")


class ChatModel:
    def __init__(self, base: str, name: str, token: Callable[[], str] | None = None):
        self.base, self.name, self.token = base, name, token

    def ask(self, messages: list[dict[str, str]]) -> Reply:
        body = {
            "model": self.name,
            "messages": messages,
            "temperature": 0,
            "seed": SEED,
            "max_tokens": MAX_TOKENS,
        }
        start = time.perf_counter()
        try:
            data = _post(f"{self.base}/chat/completions", body, self.token and self.token())
        except urllib.error.HTTPError as e:
            if e.code == 400 and b"content_filter" in e.read():
                return Reply("", self.name, 0, 0, time.perf_counter() - start, blocked=True)
            raise
        choice, usage = data["choices"][0], data["usage"]
        return Reply(
            text=choice["message"].get("content") or "",
            model=data.get("model", self.name),
            tokens_in=usage["prompt_tokens"],
            tokens_out=usage["completion_tokens"],
            seconds=time.perf_counter() - start,
            blocked=choice.get("finish_reason") == "content_filter",
        )


def local_model(base: str = OLLAMA) -> ChatModel:
    return ChatModel(base, LOCAL_MODEL)


def azure_model(endpoint: str) -> ChatModel:
    """Signs in with the Azure command line login, so there is no key to keep."""
    from azure.identity import AzureCliCredential, get_bearer_token_provider

    scope = "https://cognitiveservices.azure.com/.default"
    token = get_bearer_token_provider(AzureCliCredential(), scope)
    return ChatModel(f"{endpoint.rstrip('/')}/openai/v1", AZURE_MODEL, token)


def embed(texts: list[str], kind: str, base: str = OLLAMA) -> np.ndarray:
    """One unit-length row per text. ``kind`` is "document" or "query": the model was trained so."""
    rows = []
    for i in range(0, len(texts), 32):
        batch = [f"search_{kind}: {t}" for t in texts[i : i + 32]]
        data = _post(f"{base}/embeddings", {"model": EMBEDDER, "input": batch}, None)["data"]
        rows += [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
    vectors = np.asarray(rows, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
