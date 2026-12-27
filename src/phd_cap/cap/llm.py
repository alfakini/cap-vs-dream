"""The Claude call behind ``phd-cap gen``, and its cache. The only place CaP talks to a language model, and only on
the Mac: a batch never calls it.

One request, one answer, kept on disk under a hash of the request. Asking again for the same request reads the file,
so a generated program is the one answer the model gave, not the best of several. The paper runs at temperature 0
for the same reason. Claude Opus 5.5 takes no sampling settings, so there is no temperature here to set: the cache
and the rule of one answer per request are what make a program a single, reviewable artifact.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MODEL = "claude-opus-5-5"
EFFORT = "high"  # thinking depth: Claude Opus 5.5's default is medium
MAX_TOKENS = 16000


class GenerationError(RuntimeError):
    """The model did not give a program: it refused, ran out of tokens or answered with no text."""


@dataclass(frozen=True)
class Request:
    system: str
    messages: tuple[tuple[str, str], ...]  # (role, text), starting with the user's
    model: str = MODEL
    effort: str = EFFORT
    max_tokens: int = MAX_TOKENS

    @property
    def key(self) -> str:
        """A hash of everything that shapes the answer."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Reply:
    text: str
    cached: bool
    model: str  # which model answered
    key: str  # the request's hash: its file in the cache


class Claude:
    """Answers :class:`Request` s from ``cache`` (a folder), calling the API only for one it has not seen."""

    def __init__(self, cache: Path, client: Any = None) -> None:
        self.cache = cache
        self._client = client

    def complete(self, request: Request) -> Reply:
        path = self.cache / f"{request.key}.json"
        if path.is_file():
            kept = json.loads(path.read_text())
            return Reply(kept["response"]["text"], True, kept["response"]["model"], request.key)
        response = self._call(request)
        self.cache.mkdir(parents=True, exist_ok=True)
        entry = {"request": asdict(request), "response": response}
        partial = path.with_suffix(".tmp")  # written whole or not at all: a half file would break every later run
        partial.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
        partial.replace(path)
        return Reply(response["text"], False, response["model"], request.key)

    def _call(self, request: Request) -> dict[str, Any]:
        import anthropic  # here and not at the top: a cache hit, or a run that stops early, never pays for it

        try:
            if self._client is None:
                self._client = anthropic.Anthropic()
            message = self._client.messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": request.effort},
                system=request.system,
                messages=[{"role": role, "content": text} for role, text in request.messages],
            )
        except anthropic.AnthropicError as error:  # no key, refused, rate limited, no network
            raise GenerationError(f"{type(error).__name__}: {error}") from error
        text = "".join(block.text for block in message.content if block.type == "text")
        if message.stop_reason != "end_turn" or not text:
            raise GenerationError(f"the model stopped with {message.stop_reason!r} and {len(text)} characters of text")
        usage = message.usage
        return {
            "text": text,
            "model": message.model,
            "stop_reason": message.stop_reason,
            "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
        }
