import json
import re
from typing import Any, Protocol

from pydantic import ValidationError

from classifier.llm import GigaChatClient
from classifier.schemas import CardCriteriaResult
from classifier.prompts.card_add_criteria import (
    REMAINING_CRITERIA,
    build_system_prompt,
)


class CardAddCriteriaModel(Protocol):
    """Интерфейс модели оценки оставшихся критериев СберКарты."""

    def classify(self, input_data: dict[str, Any]) -> CardCriteriaResult:
        ...


class GigaChatCardAddCriteriaModel:
    """Модель оценки 22 оставшихся критериев СберКарты с помощью LLM."""

    def __init__(self, client: GigaChatClient):
        self.client = client
        self.system_prompt = build_system_prompt()

    def classify(
        self,
        input_data: dict[str, Any],
    ) -> CardCriteriaResult:
        """
        Оценивает оставшиеся критерии СберКарты по диалогу.

        Ожидает входной объект с полями:
        - id
        - part_system_prompt
        """

        dialogue = self._extract_dialogue(input_data)
        user_prompt = self._build_user_prompt(dialogue)

        response = self.client.invoke(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )

        return self._parse_response(response)

    @staticmethod
    def _extract_dialogue(
        input_data: dict[str, Any],
    ) -> str:
        """Извлекает текст диалога из part_system_prompt."""

        part_system_prompt = input_data.get("part_system_prompt")

        if not isinstance(part_system_prompt, str):
            raise ValueError(
                "Поле part_system_prompt отсутствует "
                "или имеет некорректный формат."
            )

        try:
            parsed_prompt = json.loads(part_system_prompt)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Не удалось разобрать JSON в part_system_prompt."
            ) from exc

        data = parsed_prompt.get("data")

        if not isinstance(data, dict):
            raise ValueError(
                "В part_system_prompt отсутствует объект data."
            )

        dialogue = data.get("dialogue")

        if not isinstance(dialogue, str) or not dialogue.strip():
            raise ValueError(
                "В part_system_prompt отсутствует текст диалога."
            )

        return dialogue.strip()

    @staticmethod
    def _build_user_prompt(dialogue: str) -> str:
        """Формирует пользовательский запрос к модели."""

        return f"""Проанализируй следующий диалог между клиентом и сотрудником банка.

Оцени все критерии, перечисленные в системном промпте.

Диалог:
{dialogue}
"""

    @staticmethod
    def _parse_response(response: str) -> CardCriteriaResult:
        """Разбирает и валидирует JSON-ответ модели."""

        cleaned_response = response.strip()

        # Удаляем Markdown-обёртку, если модель её вернула.
        cleaned_response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned_response,
            flags=re.IGNORECASE,
        ).strip()

        try:
            parsed_response = json.loads(cleaned_response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Модель вернула некорректный JSON: {response}"
            ) from exc

        if not isinstance(parsed_response, dict):
            raise ValueError(
                "Ответ модели должен быть JSON-объектом."
            )

        try:
            result = CardCriteriaResult.model_validate(parsed_response)
        except ValidationError as exc:
            raise ValueError(
                f"Ответ модели не соответствует схеме "
                f"CardCriteriaResult: {exc}"
            ) from exc

        # Проверяем количество критериев.
        if len(result.criteria) != len(REMAINING_CRITERIA):
            raise ValueError(
                f"Модель должна вернуть ровно "
                f"{len(REMAINING_CRITERIA)} критериев, "
                f"получено: {len(result.criteria)}."
            )

        # Проверяем отсутствие дублирующихся названий.
        names = [criterion.name for criterion in result.criteria]

        if len(names) != len(set(names)):
            raise ValueError(
                "Ответ модели содержит дублирующиеся критерии."
            )

        # Проверяем, что модель вернула все ожидаемые критерии.
        expected_names = set(REMAINING_CRITERIA)
        actual_names = set(names)

        missing_names = expected_names - actual_names
        unexpected_names = actual_names - expected_names

        if missing_names or unexpected_names:
            errors = []

            if missing_names:
                errors.append(
                    f"Отсутствуют критерии: {sorted(missing_names)}"
                )

            if unexpected_names:
                errors.append(
                    f"Неожиданные критерии: {sorted(unexpected_names)}"
                )

            raise ValueError(
                "Названия критериев в ответе модели не соответствуют "
                "REMAINING_CRITERIA. " + "; ".join(errors)
            )

        return result