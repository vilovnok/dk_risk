
from typing import Literal

from pydantic import BaseModel, Field


class CardTypeResult(BaseModel):
    """Результат определения типа банковской карты."""

    card_type: Literal["debit", "credit", "unknown"] = Field(
        description="Определённый тип банковской карты."
    )
    reason: str = Field(
        description="Краткое объяснение принятого решения."
    )
