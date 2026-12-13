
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


class CardCriterionResult(BaseModel):
    """Результат оценки одного критерия."""

    name: str = Field(
        description="Точное название критерия."
    )
    answer: Literal[0, 1] = Field(
        description="1 — критерий выполнен, 0 — критерий не выполнен."
    )
    mention: str = Field(
        description=(
            "Цитата из диалога, подтверждающая выполнение критерия. "
            "Если answer = 0, поле должно быть пустой строкой."
        )
    )
    reason: str = Field(
        description=(
            "Объяснение принятого решения по критерию. "
            "Обязательно заполняется независимо от значения answer."
        )
    )


class CardCriteriaResult(BaseModel):
    """Результат оценки всех критериев Детской СберКарты."""

    criteria: list[CardCriterionResult] = Field(
        description="Список оценок всех семи критериев Детской СберКарты."
    )
