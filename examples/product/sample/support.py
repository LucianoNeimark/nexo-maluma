"""Clasifica tickets sin guardar el texto. La aplicación inyecta un cliente."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai import AsyncOpenAI


async def classify(text: str, client: AsyncOpenAI) -> dict[str, str]:
    return await _provider(text, client)


async def _provider(text: str, client: AsyncOpenAI) -> dict[str, str]:
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Clasificá el mensaje de soporte en una única categoría. "
                    "Respondé solo con la etiqueta envios, pagos, devoluciones o cuenta."
                ),
            },
            {"role": "user", "content": text},
        ],
        temperature=0,
    )
    label = response.choices[0].message.content.strip()
    if label not in {"envios", "pagos", "devoluciones", "cuenta"}:
        raise ValueError("El proveedor no devolvió una etiqueta válida.")
    return {"label": label}
