
from typing import Literal

from pydantic import BaseModel, Field


class CardTypeResult(BaseModel):
    """Результат определения типа банковской карты и оценки её стоимости."""

    card_type: Literal["debit", "unknown"] = Field(
        description="Определённый тип банковской карты."
    )
    reason: str = Field(
        description="Краткое объяснение принятого решения."
    )
    debit_card_cost_correct_final: Literal[0, 1] = Field(
        description=(
            "1 — сотрудник корректно озвучил финальную стоимость дебетовой карты; "
            "0 — не озвучил или не исправил ошибочную стоимость."
        )
    )
    debit_card_cost_reason: str = Field(
        description="Краткое объяснение оценки корректности финальной стоимости."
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
