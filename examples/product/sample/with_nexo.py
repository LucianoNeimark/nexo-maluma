"""The statically imported candidate for the bundled support example."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .support import _provider

if TYPE_CHECKING:
    from openai import AsyncOpenAI


async def classify(text: str, client: AsyncOpenAI) -> dict[str, str]:
    classify_local = getattr(client, "nexo", None)
    if classify_local is not None:
        label = await classify_local(text)
        if label is not None:
            return {"label": label}
    return await _provider(text, client)
