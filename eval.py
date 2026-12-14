
import argparse
import json
import logging
import threading

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from classifier.card_type_model import GigaChatCardTypeModel
from classifier.card_criteria_model import GigaChatCardCriteriaModel
from classifier.llm import GigaChatClient

from classifier.card_add_criteria_model import GigaChatCardAddCriteriaModel
from classifier.prompts.card_add_criteria import REMAINING_CRITERIA

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_DIR / "predicts" / "pool_1_prepared.json"

RESULTS_DIR = PROJECT_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

DEFAULT_WORKERS = 5
MAX_RETRIES = 3
MAX_ATTEMPTS = MAX_RETRIES + 1

DEBIT_CATEGORY = (
    'Из диалога понятно, что сотрудник пытается продать "Дебетовую карту"'
)

CARD_CRITERIA = [
    "Сотрудник озвучил преимущества Детской СберКарты",
    "Сотрудник озвучил корректно финальные преимущества Детской СберКарты",
    "Сотрудник предложил клиенту ознакомиться с тарифами по Детской СберКарте",
    "Сотрудник озвучил корректно финальные тарифы по Детской СберКарте",    
    "Сотрудник озвучил возможности Детской СберКарты",
    "Сотрудник озвучил корректно финальные условия по Детской СберКарте",
    "Сотрудник озвучил корректно финальные возможности Детской СберКарты",
]

DEBIT_CARD_COST_CRITERION = (
    "Сотрудник озвучил корректно финальную стоимость карты/Сберкарты"
)

_thread_local = threading.local()


# ============================================================
# LOGGING
# ============================================================

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Файл с данными не найден: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Ожидался JSON-массив объектов.")

    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(f"Запись {index} не является JSON-объектом.")

        if "part_system_prompt" not in record:
            raise ValueError(
                f"В записи {index} отсутствует part_system_prompt."
            )

    return data


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def get_models() -> tuple[
    GigaChatCardTypeModel,
    GigaChatCardCriteriaModel,
    GigaChatCardAddCriteriaModel,
]:
    """Создаёт по одному экземпляру каждой ноды на каждый поток."""

    card_type_model = getattr(
        _thread_local,
        "card_type_model",
        None,
    )
    card_criteria_model = getattr(
        _thread_local,
        "card_criteria_model",
        None,
    )
    card_add_criteria_model = getattr(
        _thread_local,
        "card_add_criteria_model",
        None,
    )

    if (
        card_type_model is None
        or card_criteria_model is None
        or card_add_criteria_model is None
    ):
        card_type_model = GigaChatCardTypeModel(
            client=GigaChatClient()
        )

        card_criteria_model = GigaChatCardCriteriaModel(
            client=GigaChatClient()
        )

        card_add_criteria_model = GigaChatCardAddCriteriaModel(
            client=GigaChatClient()
        )

        _thread_local.card_type_model = card_type_model
        _thread_local.card_criteria_model = card_criteria_model
        _thread_local.card_add_criteria_model = card_add_criteria_model

    return (
        card_type_model,
        card_criteria_model,
        card_add_criteria_model,
    )


# ============================================================
# RESULT SERIALIZATION
# ============================================================

def serialize_prediction(prediction: Any) -> dict:
    if hasattr(prediction, "model_dump"):
        return prediction.model_dump()

    if hasattr(prediction, "dict"):
        return prediction.dict()

    if isinstance(prediction, dict):
        return prediction

    raise TypeError("Неизвестный формат результата классификации.")


import re

def normalize_category_name(name: str) -> str:
    """Нормализует название критерия для сравнения."""

    return re.sub(
        r"\s+",
        " ",
        name,
    ).strip().casefold()

# ============================================================
# PREDICTION VALIDATION
# ============================================================


# def validate_card_criteria(
#     criteria_result: dict[str, Any],
# ) -> dict[str, dict[str, Any]]:
#     """
#     Проверяет результат второй ноды.

#     Требования:
#     - присутствуют все восемь критериев;
#     - отсутствуют лишние критерии;
#     - названия критериев уникальны;
#     - answer принимает только значения 0 или 1;
#     - mention является строкой;
#     - при answer=0 mention должен быть пустым.
#     """

#     criteria = criteria_result.get("criteria")

#     if not isinstance(criteria, list):
#         raise ValueError(
#             "Нода CardCriteriaModel не вернула список criteria."
#         )

#     if len(criteria) != len(CARD_CRITERIA):
#         raise ValueError(
#             f"Ожидалось {len(CARD_CRITERIA)} критериев, "
#             f"получено {len(criteria)}."
#         )

#     predictions = {}

#     for item in criteria:
#         if not isinstance(item, dict):
#             raise ValueError(
#                 "Элемент criteria должен быть JSON-объектом."
#             )

#         name = str(item.get("name", "")).strip()

#         if not name:
#             raise ValueError(
#                 "В результате ноды обнаружен критерий без названия."
#             )

#         # if name not in CARD_CRITERIA:
#         #     raise ValueError(
#         #         f"Неизвестный критерий в результате ноды: {name}"
#         #     )

#         if name in predictions:
#             raise ValueError(
#                 f"Обнаружен повторяющийся критерий: {name}"
#             )

#         answer = item.get("answer")

#         if type(answer) is not int or answer not in {0, 1}:
#             raise ValueError(
#                 f"Некорректный answer для критерия '{name}': {answer}"
#             )

#         mention = item.get("mention")

#         if not isinstance(mention, str):
#             raise ValueError(
#                 f"Поле mention должно быть строкой: {name}"
#             )

#         reason = item.get("reason")

#         if not isinstance(reason, str):
#             raise ValueError(
#                 f"Поле reason должно быть строкой: {name}"
#             )

#         predictions[name] = {
#             "name": name,
#             "answer": answer,
#             "mention": mention,
#             "reason": reason,
#         }

#     missing = set(CARD_CRITERIA) - set(predictions)

#     # if missing:
#     #     raise ValueError(
#     #         f"Нода не вернула следующие критерии: {sorted(missing)}"
#     #     )

#     return predictions

def validate_criteria(
    criteria_result: dict[str, Any],
    expected_criteria: list[str],
    node_name: str,
) -> dict[str, dict[str, Any]]:
    """
    Проверяет результат ноды с критериями.

    Проверяет:
    - корректность списка criteria;
    - точное количество критериев;
    - отсутствие лишних критериев;
    - отсутствие дубликатов;
    - наличие всех ожидаемых критериев;
    - answer принимает только значения 0 или 1;
    - mention и reason являются строками;
    - при answer=0 поле mention должно быть пустым.
    """

    criteria = criteria_result.get("criteria")

    if not isinstance(criteria, list):
        raise ValueError(
            f"{node_name}: отсутствует корректный список criteria."
        )

    if len(criteria) != len(expected_criteria):
        raise ValueError(
            f"{node_name}: ожидалось {len(expected_criteria)} критериев, "
            f"получено {len(criteria)}."
        )

    expected_names = {
        normalize_category_name(name)
        for name in expected_criteria
    }

    predictions = {}

    for item in criteria:
        if not isinstance(item, dict):
            raise ValueError(
                f"{node_name}: элемент criteria должен быть JSON-объектом."
            )

        name = normalize_category_name(
            str(item.get("name", ""))
        )

        if not name:
            raise ValueError(
                f"{node_name}: обнаружен критерий без названия."
            )

        if name not in expected_names:
            raise ValueError(
                f"{node_name}: неизвестный критерий: {name}"
            )

        if name in predictions:
            raise ValueError(
                f"{node_name}: обнаружен повторяющийся критерий: {name}"
            )

        answer = item.get("answer")

        if type(answer) is not int or answer not in {0, 1}:
            raise ValueError(
                f"{node_name}: некорректный answer "
                f"для критерия '{name}': {answer}"
            )

        mention = item.get("mention")

        if not isinstance(mention, str):
            raise ValueError(
                f"{node_name}: поле mention должно быть строкой: {name}"
            )

        if answer == 0 and mention.strip():
            raise ValueError(
                f"{node_name}: mention должен быть пустым "
                f"при answer=0: {name}"
            )

        reason = item.get("reason")

        if not isinstance(reason, str):
            raise ValueError(
                f"{node_name}: поле reason должно быть строкой: {name}"
            )

        predictions[name] = {
            "name": name,
            "answer": answer,
            "mention": mention,
            "reason": reason,
        }

    missing = expected_names - set(predictions)

    if missing:
        raise ValueError(
            f"{node_name}: отсутствуют критерии: {sorted(missing)}"
        )

    return predictions




# ============================================================
# GOLD ANSWER EXTRACTION
# ============================================================

import re


def extract_gold_answer(
    source_result: Any,
    criterion_name: str,
) -> dict:
    """
    Ищет эталонный answer в source_result.

    Название критерия нормализуется:
    - удаляются пробелы в начале и конце;
    - несколько пробелов заменяются одним;
    - учитываются табуляции и переносы строк.
    """

    if not isinstance(source_result, list):
        return {
            "status": "missing_category",
            "gold_answer": None,
        }

    normalized_criterion = normalize_category_name(criterion_name)

    matches = [
        item for item in source_result
        if isinstance(item, dict)
        and normalize_category_name(
            str(item.get("name", ""))
        ) == normalized_criterion
    ]

    if not matches:
        return {
            "status": "missing_category",
            "gold_answer": None,
        }

    answers = {
        str(item.get("answer", "")).strip()
        for item in matches
    }

    if len(answers) != 1:
        return {
            "status": "ambiguous_answer",
            "gold_answer": None,
        }

    answer = answers.pop()

    if answer not in {"0", "1"}:
        return {
            "status": "invalid_answer",
            "gold_answer": None,
        }

    return {
        "status": "valid",
        "gold_answer": int(answer),
    }

def evaluate_debit_card_cost(
    predicted_answer: int,
    source_result: Any,
) -> dict:
    """Оценивает корректность финальной стоимости дебетовой карты."""

    if type(predicted_answer) is not int or predicted_answer not in {0, 1}:
        return {
            "status": "invalid_prediction",
            "is_correct": None,
        }

    gold_result = extract_gold_answer(
        source_result,
        DEBIT_CARD_COST_CRITERION,
    )

    if gold_result["status"] != "valid":
        return {
            "status": gold_result["status"],
            "is_correct": None,
        }

    gold = gold_result["gold_answer"]
    is_correct = predicted_answer == gold

    return {
        "status": "correct" if is_correct else "incorrect",
        "is_correct": is_correct,
        "gold_answer": gold,
        "predicted_answer": predicted_answer,
    }


# ============================================================
# DEBIT EVALUATION
# ============================================================

def evaluate_debit(
    predicted_card_type: str,
    source_result: Any,
) -> dict:
    """Оценивает debit=1 и unknown=0 по эталонному критерию."""

    if predicted_card_type not in {"debit", "unknown"}:
        return {
            "status": "invalid_prediction",
            "is_correct": None,
        }

    gold_result = extract_gold_answer(
        source_result,
        DEBIT_CATEGORY,
    )

    if gold_result["status"] != "valid":
        return {
            "status": gold_result["status"],
            "is_correct": None,
        }

    gold = gold_result["gold_answer"]
    predicted = 1 if predicted_card_type == "debit" else 0

    is_correct = predicted == gold

    return {
        "status": "correct" if is_correct else "incorrect",
        "is_correct": is_correct,
        "gold_answer": gold,
        "predicted_answer": predicted,
    }


# ============================================================
# CRITERIA EVALUATION
# ============================================================

def calculate_group_metrics(
    metric_groups: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """
    Рассчитывает групповые метрики на основе метрик отдельных критериев.

    Macro Precision / Recall / F1 / Specificity:
    - рассчитываются как среднее по критериям;
    - неопределённые значения исключаются;
    - F1 = 0 учитывается как полноценное значение.

    CPR:
    - доля правильных предсказаний среди всех оценённых
      предсказаний группы.
    """

    group_metrics = {}

    for group_name, criteria_metrics in metric_groups.items():
        precisions = []
        recalls = []
        f1_scores = []
        specificities = []

        total_tp = 0
        total_fp = 0
        total_tn = 0
        total_fn = 0
        total_unscored = 0

        for metric in criteria_metrics:
            tp = metric["tp"]
            fp = metric["fp"]
            tn = metric["tn"]
            fn = metric["fn"]

            total_tp += tp
            total_fp += fp
            total_tn += tn
            total_fn += fn
            total_unscored += metric.get("unscored", 0)

            # Precision: исключаем критерии без положительных предсказаний.
            if tp + fp > 0:
                precisions.append(tp / (tp + fp))

            # Recall: исключаем критерии без положительных примеров Golden.
            if tp + fn > 0:
                recalls.append(tp / (tp + fn))

            # F1: учитываем FP-only и FN-only случаи как F1 = 0.
            f1_denominator = 2 * tp + fp + fn

            if f1_denominator > 0:
                f1_scores.append(
                    2 * tp / f1_denominator
                )

            # Specificity: исключаем критерии без отрицательных примеров.
            if tn + fp > 0:
                specificities.append(
                    tn / (tn + fp)
                )

        scored_predictions = (
            total_tp + total_fp + total_tn + total_fn
        )

        correct_predictions = total_tp + total_tn

        group_metrics[group_name] = {
            "criteria_total": len(criteria_metrics),

            "macro_precision": (
                sum(precisions) / len(precisions)
                if precisions else None
            ),
            "macro_precision_criteria": len(precisions),

            "macro_recall": (
                sum(recalls) / len(recalls)
                if recalls else None
            ),
            "macro_recall_criteria": len(recalls),

            "macro_f1": (
                sum(f1_scores) / len(f1_scores)
                if f1_scores else None
            ),
            "macro_f1_criteria": len(f1_scores),

            "mean_specificity": (
                sum(specificities) / len(specificities)
                if specificities else None
            ),
            "specificity_criteria": len(specificities),

            "cpr": (
                correct_predictions / scored_predictions
                if scored_predictions else None
            ),

            "scored_predictions": scored_predictions,
            "unscored_predictions": total_unscored,

            "tp": total_tp,
            "fp": total_fp,
            "tn": total_tn,
            "fn": total_fn,
            "correct_predictions": correct_predictions,
        }

    return group_metrics



def evaluate_criteria(
    predicted_criteria: dict[str, dict[str, Any]],
    source_result: Any,
    criterion_names: list[str],
) -> dict:
    """
    Сопоставляет предсказания ноды с Golden.

    Для каждого критерия сравниваются:
    - predicted_answer;
    - gold_answer.

    Если Golden-разметка отсутствует или некорректна,
    критерий получает статус unscored.
    """

    criteria_evaluation = {}

    for criterion_name in criterion_names:
        normalized_criterion_name = normalize_category_name(
            criterion_name
        )
        prediction = predicted_criteria[normalized_criterion_name]

        gold_result = extract_gold_answer(
            source_result=source_result,
            criterion_name=criterion_name,
        )

        if gold_result["status"] != "valid":
            criteria_evaluation[criterion_name] = {
                "status": gold_result["status"],
                "predicted_answer": prediction["answer"],
                "gold_answer": None,
                "is_correct": None,
                "mention": prediction["mention"],
                "reason": prediction["reason"],
            }
            continue

        gold_answer = gold_result["gold_answer"]
        predicted_answer = prediction["answer"]

        is_correct = predicted_answer == gold_answer

        criteria_evaluation[criterion_name] = {
            "status": "correct" if is_correct else "incorrect",
            "predicted_answer": predicted_answer,
            "gold_answer": gold_answer,
            "is_correct": is_correct,
            "mention": prediction["mention"],
            "reason": prediction["reason"],
        }

    return criteria_evaluation


def evaluate_overall(
    debit_evaluation: dict,
    debit_card_cost_evaluation: dict,
    criteria_evaluation: dict,
) -> dict:
    """
    Общая оценка всех 31 предсказаний:
    1. Определение типа карты.
    2. Корректность финальной стоимости карты.
    3. Семь критериев второй ноды.
    4. Двадцать два критерия третьей ноды.
    """

    evaluations = [
        debit_evaluation,
        debit_card_cost_evaluation,
        *criteria_evaluation.values(),
    ]

    # Общая оценка возможна, только если все сравнения имеют gold-ответ.
    if any(
        item.get("status") not in {"correct", "incorrect"}
        for item in evaluations
    ):
        return {
            "status": "unscored",
            "overall_score": None,
        }

    all_correct = all(item["is_correct"] for item in evaluations)

    return {
        "status": "scored",
        "overall_score": int(all_correct),
        "debit_correct": debit_evaluation["is_correct"],
        "debit_card_cost_correct": debit_card_cost_evaluation["is_correct"],
        "criteria_correct": sum(
            item["is_correct"] for item in criteria_evaluation.values()
        ),
        "criteria_total": len(criteria_evaluation),
        "total_correct": sum(item["is_correct"] for item in evaluations),
        "total_comparisons": len(evaluations),
    }

# ============================================================
# RECORD PROCESSING
# ============================================================

def process_record(
    index: int,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Последовательно запускает три ноды с повторными попытками."""

    record_id = record.get("id")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            (
            card_type_model,
            card_criteria_model,
            card_add_criteria_model,
            ) = get_models()

            # ------------------------------------------------
            # Нода 1: определение типа карты.
            # ------------------------------------------------

            card_type_prediction = card_type_model.classify(record)
            card_type_dict = serialize_prediction(card_type_prediction)

            predicted_card_type = str(
                card_type_dict.get("card_type", "")
            ).strip().lower()

            if predicted_card_type not in {"debit", "unknown"}:
                raise ValueError(
                    f"Неизвестный card_type: {predicted_card_type}"
                )

            predicted_debit_card_cost = card_type_dict.get(
                "debit_card_cost_correct_final"
            )

            if (
                type(predicted_debit_card_cost) is not int
                or predicted_debit_card_cost not in {0, 1}
            ):
                raise ValueError(
                    "Некорректный debit_card_cost_correct_final: "
                    f"{predicted_debit_card_cost}"
                )

            # ------------------------------------------------
            # Нода 2: оценка восьми критериев Детской СберКарты.
            # ------------------------------------------------

            card_criteria_prediction = card_criteria_model.classify(record)
            card_criteria_dict = serialize_prediction(
                card_criteria_prediction
            )

            # predicted_criteria = validate_card_criteria(
            #     card_criteria_dict
            # )
            card_add_criteria_prediction = card_add_criteria_model.classify(record)

            card_add_criteria_dict = serialize_prediction(
                card_add_criteria_prediction
            )

            predicted_criteria = validate_criteria(
                card_criteria_dict,
                CARD_CRITERIA,
                "Нода 2",
            )

            predicted_additional_criteria = validate_criteria(
                card_add_criteria_dict,
                REMAINING_CRITERIA,
                "Нода 3",
            )

            # ------------------------------------------------
            # Сопоставление с Golden.
            # ------------------------------------------------

            source_result = record.get("result")

            debit_evaluation = evaluate_debit(
                predicted_card_type=predicted_card_type,
                source_result=source_result,
            )

            debit_card_cost_evaluation = evaluate_debit_card_cost(
                predicted_answer=predicted_debit_card_cost,
                source_result=source_result,
            )

            # Оценка 7 критериев второй ноды
            criteria_evaluation = evaluate_criteria(
                predicted_criteria=predicted_criteria,
                source_result=source_result,
                criterion_names=CARD_CRITERIA,
            )

            # Оценка 22 критериев третьей ноды
            additional_criteria_evaluation = evaluate_criteria(
                predicted_criteria=predicted_additional_criteria,
                source_result=source_result,
                criterion_names=REMAINING_CRITERIA,
            )

            # Объединяем оценки обеих нод
            all_criteria_evaluation = {
                **criteria_evaluation,
                **additional_criteria_evaluation,
            }

            overall_evaluation = evaluate_overall(
                debit_evaluation=debit_evaluation,
                debit_card_cost_evaluation=debit_card_cost_evaluation,
                criteria_evaluation=all_criteria_evaluation,
            )

            if attempt > 1:
                logging.info(
                    "Запись %s (id=%s) успешно обработана "
                    "с попытки %s/%s",
                    index,
                    record_id,
                    attempt,
                    MAX_ATTEMPTS,
                )

            return {
                "index": index,
                "id": record_id,
                "status": "success",
                "attempts": attempt,
                "prediction": {
                    "card_type": card_type_dict,
                    "card_criteria": card_criteria_dict,
                    "card_add_criteria": card_add_criteria_dict,
                },
                "predicted_card_type": predicted_card_type,
                "predicted_criteria": predicted_criteria,
                "predicted_additional_criteria": predicted_additional_criteria,

                "debit_evaluation": debit_evaluation,
                "criteria_evaluation": criteria_evaluation,
                "additional_criteria_evaluation": additional_criteria_evaluation,
                "overall_evaluation": overall_evaluation,

                "predicted_debit_card_cost": predicted_debit_card_cost,
                "debit_card_cost_evaluation": debit_card_cost_evaluation,

                "source_result": source_result,
                "dialog": record.get("dialog"),
                "error": None,
            }

        except Exception as exc:
            if attempt < MAX_ATTEMPTS:
                logging.warning(
                    "Ошибка обработки записи %s (id=%s), "
                    "попытка %s/%s. Повтор: %s/%s. Ошибка: %s: %s",
                    index,
                    record_id,
                    attempt,
                    MAX_ATTEMPTS,
                    attempt + 1,
                    MAX_ATTEMPTS,
                    type(exc).__name__,
                    exc,
                )
            else:
                logging.exception(
                    "Запись %s (id=%s) не обработана после %s попыток",
                    index,
                    record_id,
                    MAX_ATTEMPTS,
                )

                return {
                    "index": index,
                    "id": record_id,
                    "status": "error",
                    "attempts": attempt,
                    "prediction": None,
                    "predicted_card_type": None,
                    "predicted_criteria": None,
                    "debit_evaluation": None,
                    "criteria_evaluation": None,
                    "overall_evaluation": None,
                    "predicted_debit_card_cost": None,
                    "debit_card_cost_evaluation": None,
                    "predicted_additional_criteria": None,
                    "additional_criteria_evaluation": None,
                    "source_result": record.get("result"),
                    "dialog": record.get("dialog"),
                    "error": f"{type(exc).__name__}: {exc}",
                }


# ============================================================
# METRICS
# ============================================================

def calculate_binary_metrics(
    scored_pairs: list[tuple[int, int]],
) -> dict[str, Any]:
    """Рассчитывает бинарные метрики по парам (gold, prediction)."""

    tp = fp = tn = fn = 0

    for gold, predicted in scored_pairs:
        if gold == 1 and predicted == 1:
            tp += 1
        elif gold == 0 and predicted == 1:
            fp += 1
        elif gold == 0 and predicted == 0:
            tn += 1
        elif gold == 1 and predicted == 0:
            fn += 1

    total = tp + fp + tn + fn

    accuracy = (tp + tn) / total if total else None
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None

    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def calculate_debit_metrics(results: list[dict]) -> dict:
    """Рассчитывает метрики первой ноды."""

    successful = [
        item for item in results
        if item.get("status") == "success"
    ]

    evaluations = [
        item.get("debit_evaluation") or {}
        for item in successful
    ]

    scored_pairs = [
        (
            evaluation["gold_answer"],
            evaluation["predicted_answer"],
        )
        for evaluation in evaluations
        if evaluation.get("status") in {"correct", "incorrect"}
    ]

    status_counts = Counter(
        evaluation.get("status", "missing")
        for evaluation in evaluations
    )

    return {
        **calculate_binary_metrics(scored_pairs),
        "unscored": len(successful) - len(scored_pairs),
        "evaluation_statuses": dict(status_counts),
    }


def calculate_debit_card_cost_metrics(
    results: list[dict],
) -> dict:
    """Рассчитывает метрики оценки финальной стоимости дебетовой карты."""

    successful = [
        item for item in results
        if item.get("status") == "success"
    ]

    evaluations = [
        item.get("debit_card_cost_evaluation") or {}
        for item in successful
    ]

    scored_pairs = [
        (
            evaluation["gold_answer"],
            evaluation["predicted_answer"],
        )
        for evaluation in evaluations
        if evaluation.get("status") in {"correct", "incorrect"}
    ]

    status_counts = Counter(
        evaluation.get("status", "missing")
        for evaluation in evaluations
    )

    return {
        **calculate_binary_metrics(scored_pairs),
        "unscored": len(successful) - len(scored_pairs),
        "evaluation_statuses": dict(status_counts),
    }


def calculate_criteria_metrics(
    results: list[dict],
    criterion_names: list[str],
    evaluation_field: str,
) -> dict:
    """Рассчитывает отдельные метрики для каждого критерия."""

    metrics = {}

    for criterion_name in criterion_names:
        scored_pairs = []
        status_counts = Counter()

        for item in results:
            if item.get("status") != "success":
                continue

            evaluation = (
                item.get(evaluation_field) or {}
            ).get(criterion_name)

            if not evaluation:
                status_counts["missing_prediction"] += 1
                continue

            status = evaluation.get("status")
            status_counts[status or "missing"] += 1

            if status in {"correct", "incorrect"}:
                scored_pairs.append((
                    evaluation["gold_answer"],
                    evaluation["predicted_answer"],
                ))

        metrics[criterion_name] = {
            **calculate_binary_metrics(scored_pairs),
            "unscored": sum(
                count
                for status, count in status_counts.items()
                if status not in {"correct", "incorrect"}
            ),
            "evaluation_statuses": dict(status_counts),
        }

    return metrics


def calculate_overall_metrics(results: list[dict]) -> dict:
    """Агрегирует общие оценки записей."""

    successful = [
        item for item in results
        if item.get("status") == "success"
    ]

    evaluations = [
        item.get("overall_evaluation") or {}
        for item in successful
    ]

    scored = [
        evaluation
        for evaluation in evaluations
        if evaluation.get("status") == "scored"
    ]

    score_counts = Counter(
        evaluation["overall_score"]
        for evaluation in scored
    )

    status_counts = Counter(
        evaluation.get("status", "missing")
        for evaluation in evaluations
    )

    total_scored = len(scored)
    score_1 = score_counts.get(1, 0)
    score_0 = score_counts.get(0, 0)

    return {
        "total": len(successful),
        "scored": total_scored,
        "unscored": len(successful) - total_scored,
        "score_1": score_1,
        "score_0": score_0,
        "overall_accuracy": (
            score_1 / total_scored
            if total_scored
            else None
        ),
        "evaluation_statuses": dict(status_counts),
    }


# ============================================================
# ERROR COLLECTION
# ============================================================

def collect_errors(results: list[dict]) -> list[dict]:
    """Собирает записи с ошибками классификации или Golden-разметки."""

    errors = []

    for item in results:
        if item.get("status") != "success":
            continue

        overall = item.get("overall_evaluation") or {}

        cost_evaluation = item.get("debit_card_cost_evaluation") or {}

        if (
            overall.get("status") == "scored"
            and overall.get("overall_score") == 1
            and cost_evaluation.get("status") == "correct"
        ):
            continue

        errors.append({
            "id": item.get("id"),
            "dialog": item.get("dialog"),
            "golden": item.get("source_result"),
            "prediction": item.get("prediction"),
            "criteria_evaluation": item.get("criteria_evaluation"),
            "additional_criteria_evaluation": item.get(
                "additional_criteria_evaluation"
            ),
            "overall_evaluation": overall,
            "debit_evaluation": item.get("debit_evaluation"),
            "debit_card_cost_evaluation": cost_evaluation,
        })

    return errors


# ============================================================
# JSON SAVING / RUN HISTORY
# ============================================================

def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")

    temp_path.replace(path)


def update_run_log(run_info: dict[str, Any]) -> None:
    log_path = RESULTS_DIR / "run_log.json"

    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as file:
            run_log = json.load(file)
    else:
        run_log = []

    run_log.append({
        "run_id": run_info["run_id"],
        "started_at": run_info["started_at"],
        "finished_at": run_info["finished_at"],
        "input_file": run_info["input_file"],
        "workers": run_info["workers"],
        "total": run_info["total"],
        "success": run_info["success"],
        "errors": run_info["errors"],
        "debit_metrics": run_info["debit_metrics"],
        "criteria_metrics": run_info["criteria_metrics"],
        "additional_criteria_metrics": run_info["additional_criteria_metrics"],
        "overall_metrics": run_info["overall_metrics"],
        "debit_card_cost_metrics": run_info["debit_card_cost_metrics"],
        "group_metrics": run_info["group_metrics"],
        "run_file": run_info["run_file"],
    })

    save_json(log_path, run_log)


# ============================================================
# EVALUATION
# ============================================================

def run_evaluation(
    input_path: Path,
    workers: int = DEFAULT_WORKERS,
) -> Path:
    if workers < 1:
        raise ValueError("Количество потоков должно быть больше нуля.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(input_path)

    started_at = datetime.now().astimezone()
    run_id = started_at.strftime("run_%Y%m%d_%H%M%S_%f")

    logging.info("Начало обработки")
    logging.info("Количество записей: %s", len(dataset))
    logging.info("Количество потоков: %s", workers)
    logging.info("Run ID: %s", run_id)

    results = []

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_record, index, record): index
            for index, record in enumerate(dataset)
        }

        completed = 0

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1

            if completed % 10 == 0 or completed == len(dataset):
                logging.info(
                    "Прогресс: %s/%s",
                    completed,
                    len(dataset),
                )

    results.sort(key=lambda item: item["index"])

    success_count = sum(
        item["status"] == "success"
        for item in results
    )

    error_count = sum(
        item["status"] == "error"
        for item in results
    )

    debit_metrics = calculate_debit_metrics(results)
    debit_card_cost_metrics = calculate_debit_card_cost_metrics(results)
    
    # Метрики 7 критериев второй ноды
    criteria_metrics = calculate_criteria_metrics(
        results=results,
        criterion_names=CARD_CRITERIA,
        evaluation_field="criteria_evaluation",
    )

    # Метрики 22 критериев третьей ноды
    additional_criteria_metrics = calculate_criteria_metrics(
        results=results,
        criterion_names=REMAINING_CRITERIA,
        evaluation_field="additional_criteria_evaluation",
    )


    # --------------------------------------------------------
    # Групповые метрики
    # --------------------------------------------------------

    group_metrics = calculate_group_metrics({
        "Тип карты и стоимость дебетовой карты": [
            debit_metrics,
            debit_card_cost_metrics,
        ],
        "Критерии Детской СберКарты": list(
            criteria_metrics.values()
        ),
        "Остальные критерии": list(
            additional_criteria_metrics.values()
        ),
    })

    # Временно

    # Диагностика Golden для проблемного критерия
    criterion_name = (
        "Сотрудник сказал, если карта/Сберкарта "
        "заблокирована/не используется клиентом необходимо закрыть ее счет"
    )

    logging.info(
        "Статусы Golden для критерия '%s': %s",
        criterion_name,
        additional_criteria_metrics[criterion_name]["evaluation_statuses"],
    )

    # Проверяем названия критериев непосредственно в Golden
    for item in results:
        if item.get("status") != "success":
            continue

        source_result = item.get("source_result")

        if isinstance(source_result, list):
            names = [
                x.get("name")
                for x in source_result
                if isinstance(x, dict)
                and (
                    "заблокирована" in str(x.get("name", "")).lower()
                    or "не используется" in str(x.get("name", "")).lower()
                )
            ]

            if names:
                logging.info(
                    "Пример названия критерия в Golden (id=%s): %s",
                    item.get("id"),
                    names,
                )
                break



    overall_metrics = calculate_overall_metrics(results)

    finished_at = datetime.now().astimezone()
    run_file = RUNS_DIR / f"{run_id}.json"

    run_info = {
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "input_file": str(input_path),
        "workers": workers,
        "total": len(dataset),
        "success": success_count,
        "errors": error_count,

        "debit_metrics": debit_metrics,
        "criteria_metrics": criteria_metrics,
        "additional_criteria_metrics": additional_criteria_metrics,
        "overall_metrics": overall_metrics,
        "debit_card_cost_metrics": debit_card_cost_metrics,
        "group_metrics": group_metrics,

        "metrics_scope_note": (
            "debit_metrics оценивает первую ноду по критерию определения "
            "дебетовой карты. debit_card_cost_metrics содержит отдельные "
            "бинарные метрики первой ноды по корректности финальной "
            "стоимости дебетовой карты. criteria_metrics содержит отдельные "
            "бинарные метрики второй ноды по каждому из семи критериев "
            "Детской СберКарты. additional_criteria_metrics содержит "
            "бинарные метрики третьей ноды по каждому из 22 оставшихся "
            "критериев. overall_metrics показывает долю записей, в которых "
            "все 31 сравнение (тип карты, стоимость и 29 критериев) "
            "совпало с Golden. Записи без полной оценки всех 31 сравнений "
            "не входят в знаменатель overall_accuracy."
        ),
        "results": results,
    }

    errors = collect_errors(results)

    errors_file = RUNS_DIR / f"{run_id}_errors.json"
    save_json(errors_file, errors)

    logging.info("Количество записей с ошибками классификации: %s", len(errors))
    logging.info("Файл с ошибками: %s", errors_file)

    save_json(run_file, run_info)
    save_json(RESULTS_DIR / "latest.json", run_info)

    update_run_log({
        **run_info,
        "run_file": str(Path("runs") / run_file.name),
    })

    # --------------------------------------------------------
    # LOGGING METRICS
    # --------------------------------------------------------

    logging.info("=" * 50)
    logging.info("МЕТРИКИ ОПРЕДЕЛЕНИЯ ТИПА КАРТЫ")

    for metric in (
        "tp",
        "fp",
        "tn",
        "fn",
        "total",
        "unscored",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ):
        logging.info(
            "%s: %s",
            metric,
            debit_metrics.get(metric),
        )

    logging.info("-" * 50)
    logging.info("МЕТРИКИ КРИТЕРИЕВ ДЕТСКОЙ СБЕРКАРТЫ")

    for criterion_name, metric in criteria_metrics.items():
        logging.info("Критерий: %s", criterion_name)

        for metric_name in (
            "total",
            "tp",
            "fp",
            "tn",
            "fn",
            "unscored",
            "accuracy",
            "precision",
            "recall",
            "f1",
        ):
            logging.info(
                "  %s: %s",
                metric_name,
                metric.get(metric_name),
            )

    logging.info("-" * 50)
    logging.info("МЕТРИКИ ОСТАЛЬНЫХ КРИТЕРИЕВ (ТРЕТЬЯ НОДА)")

    for criterion_name, metric in additional_criteria_metrics.items():
        logging.info("Критерий: %s", criterion_name)

        for metric_name in (
            "total",
            "tp",
            "fp",
            "tn",
            "fn",
            "unscored",
            "accuracy",
            "precision",
            "recall",
            "f1",
        ):
            logging.info(
                "  %s: %s",
                metric_name,
                metric.get(metric_name),
            )

    logging.info("-" * 50)
    logging.info("МЕТРИКИ КОРРЕКТНОСТИ ФИНАЛЬНОЙ СТОИМОСТИ ДЕБЕТОВОЙ КАРТЫ")

    for metric in (
        "tp",
        "fp",
        "tn",
        "fn",
        "total",
        "unscored",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ):
        logging.info(
            "%s: %s",
            metric,
            debit_card_cost_metrics.get(metric),
        )

    logging.info("-" * 50)
    logging.info("ГРУППОВЫЕ МЕТРИКИ")

    for group_name, metrics in group_metrics.items():
        logging.info("Группа: %s", group_name)

        for metric_name in (
            "criteria_total",
            "macro_precision",
            "macro_precision_criteria",
            "macro_recall",
            "macro_recall_criteria",
            "macro_f1",
            "macro_f1_criteria",
            "mean_specificity",
            "specificity_criteria",
            "cpr",
            "scored_predictions",
            "unscored_predictions",
            "tp",
            "fp",
            "tn",
            "fn",
        ):
            logging.info(
                "  %s: %s",
                metric_name,
                metrics.get(metric_name),
            )

    logging.info("-" * 50)
    logging.info("ОБЩАЯ ОЦЕНКА ПО ВСЕМ 31 ПРЕДСКАЗАНИЯМ")

    for metric in (
        "total",
        "scored",
        "unscored",
        "score_1",
        "score_0",
        "overall_accuracy",
    ):
        logging.info(
            "%s: %s",
            metric,
            overall_metrics.get(metric),
        )

    logging.info("=" * 50)
    logging.info("Результаты: %s", run_file)



    return run_file


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Совместная обработка нод определения типа карты "
            "и оценки критериев Детской СберКарты."
        )
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Количество параллельных потоков.",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_PATH,
        help="Путь к исходному JSON.",
    )

    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    run_evaluation(
        input_path=args.input,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
