
from typing import Literal

from pydantic import BaseModel, Field


class CardTypeResult(BaseModel):
    """Результат определения типа банковской карты."""

    card_type: Literal["debit", "unknown"] = Field(
        description="Определённый тип банковской карты."
    )
    reason: str = Field(
        description="Краткое объяснение принятого решения."
    )


class CardFreeResult(BaseModel):
    """Результат определения бесплатности банковской карты."""

    card_free: bool = Field(
        description="Указано ли в диалоге, что банковская карта бесплатная."
    )
    children_card_free: bool = Field(
        description="Указано ли в диалоге, что Детская СберКарта бесплатная."
    )
    reason: str = Field(
        description="Краткое объяснение принятого решения."
    )