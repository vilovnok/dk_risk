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
from classifier.card_free_model import GigaChatCardFreeModel
from classifier.llm import GigaChatClient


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

# Дополнительные критерии, которые включаются в совместную проверку
# в зависимости от двух флагов, возвращаемых CardFreeModel.
CARD_FREE_ALL_CRITERIA = [
    "Сотрудник озвучил корректно финальную стоимость карты/Сберкарты",
    "Сотрудник озвучил преимущества Детской СберКарты",
    "Сотрудник озвучил корректно финальные преимущества Детской СберКарты",
    "Сотрудник озвучил корректно финальные тарифы по Детской СберКарте",
]

CARD_FREE_ONLY_CRITERION = (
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

def get_models() -> tuple[GigaChatCardTypeModel, GigaChatCardFreeModel]:
    """Создаёт по одному экземпляру каждой ноды на каждый поток."""

    card_type_model = getattr(_thread_local, "card_type_model", None)
    card_free_model = getattr(_thread_local, "card_free_model", None)

    if card_type_model is None or card_free_model is None:
        # Отдельные клиенты исключают совместное использование одного
        # экземпляра клиента двумя моделями в рамках потока.
        card_type_model = GigaChatCardTypeModel(client=GigaChatClient())
        card_free_model = GigaChatCardFreeModel(client=GigaChatClient())

        _thread_local.card_type_model = card_type_model
        _thread_local.card_free_model = card_free_model

    return card_type_model, card_free_model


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


# ============================================================
# CONDITIONAL CRITERIA
# ============================================================

def get_active_additional_criteria(
    card_free: bool,
    children_card_free: bool,
) -> list[str]:
    """
    Возвращает список дополнительных критериев по комбинации флагов.

    true + true  -> все пять критериев;
    true + false -> только критерий финальной стоимости;
    false + любое значение -> дополнительных критериев нет.
    """

    if not card_free:
        return []

    if children_card_free:
        return CARD_FREE_ALL_CRITERIA.copy()

    return [CARD_FREE_ONLY_CRITERION]


def get_active_criteria(
    card_type: str,
    card_free: bool,
    children_card_free: bool,
) -> list[str]:
    criteria = []

    if card_type == "debit":
        criteria.append(DEBIT_CATEGORY)

    criteria.extend(
        get_active_additional_criteria(
            card_free=card_free,
            children_card_free=children_card_free,
        )
    )

    return criteria


# ============================================================
# GOLD ANSWER EXTRACTION
# ============================================================

def extract_gold_answer(source_result: Any, criterion_name: str) -> dict:
    """
    Ищет эталонный answer в source_result.

    Название критерия нормализуется через strip(), поскольку в исходных
    данных name может содержать завершающие пробелы или переносы строк.
    """

    if not isinstance(source_result, list):
        return {"status": "missing_category", "gold_answer": None}

    matches = [
        item for item in source_result
        if isinstance(item, dict)
        and str(item.get("name", "")).strip() == criterion_name.strip()
    ]

    if not matches:
        return {"status": "missing_category", "gold_answer": None}

    answers = {str(item.get("answer", "")).strip() for item in matches}

    if len(answers) != 1:
        return {"status": "ambiguous_answer", "gold_answer": None}

    answer = answers.pop()
    if answer not in {"0", "1"}:
        return {"status": "invalid_answer", "gold_answer": None}

    return {"status": "valid", "gold_answer": int(answer)}


# ============================================================
# DEBIT EVALUATION
# ============================================================

def evaluate_debit(predicted_card_type: str, source_result: Any) -> dict:
    """Оценивает debit=1 и unknown=0 по эталонному критерию."""

    if predicted_card_type not in {"debit", "unknown"}:
        return {"status": "invalid_prediction", "is_correct": None}

    gold_result = extract_gold_answer(source_result, DEBIT_CATEGORY)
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

def collect_errors(results: list[dict]) -> list[dict]:
    errors = []

    for item in results:
        if item.get("status") != "success":
            continue

        overall = item.get("overall_evaluation") or {}

        if overall.get("status") == "scored" and overall.get("overall_score") == 1:
            continue

        if overall.get("status") not in {"unscored", "scored"}:
            continue

        errors.append({
            "id": item.get("id"),
            "dialog": item.get("dialog"),
            "golden": item.get("source_result"),
            "active_criteria": item.get("active_criteria", []),
        })

    return errors

# ============================================================
# RECORD PROCESSING
# ============================================================

def process_record(index: int, record: dict[str, Any]) -> dict[str, Any]:
    """Последовательно запускает обе ноды с повторными попытками."""

    record_id = record.get("id")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            card_type_model, card_free_model = get_models()

            # Нода 1: определение типа карты.
            card_type_prediction = card_type_model.classify(record)
            card_type_dict = serialize_prediction(card_type_prediction)

            predicted_card_type = str(
                card_type_dict.get("card_type", "")
            ).strip().lower()

            if predicted_card_type not in {"debit", "unknown"}:
                raise ValueError(
                    f"Неизвестный card_type: {predicted_card_type}"
                )

            # Нода 2: определение только двух флагов бесплатности.
            card_free_prediction = card_free_model.classify(record)
            card_free_dict = serialize_prediction(card_free_prediction)

            card_free = card_free_dict.get("card_free")
            children_card_free = card_free_dict.get("children_card_free")

            if not isinstance(card_free, bool):
                raise ValueError(
                    "Нода CardFreeModel вернула некорректный card_free."
                )
            if not isinstance(children_card_free, bool):
                raise ValueError(
                    "Нода CardFreeModel вернула некорректный "
                    "children_card_free."
                )

            active_additional_criteria = get_active_additional_criteria(
                card_free=card_free,
                children_card_free=children_card_free,
            )
            active_criteria = get_active_criteria(
                card_type=predicted_card_type,
                card_free=card_free,
                children_card_free=children_card_free,
            )

            debit_evaluation = evaluate_debit(
                predicted_card_type=predicted_card_type,
                source_result=record.get("result"),
            )

            overall_evaluation = evaluate_overall(
                active_criteria=active_criteria,
                source_result=record.get("result"),
            )

            if attempt > 1:
                logging.info(
                    "Запись %s (id=%s) успешно обработана с попытки %s/%s",
                    index, record_id, attempt, MAX_ATTEMPTS,
                )

            return {
                "index": index,
                "id": record_id,
                "status": "success",
                "attempts": attempt,
                "prediction": {
                    "card_type": card_type_dict,
                    "card_free": card_free_dict,
                },
                "predicted_card_type": predicted_card_type,
                "card_free": card_free,
                "children_card_free": children_card_free,
                "active_additional_criteria": active_additional_criteria,
                "active_criteria": active_criteria,
                "debit_evaluation": debit_evaluation,
                "overall_evaluation": overall_evaluation,
                "source_result": record.get("result"),
                "error": None,
                "id": record.get("id"),
                "dialog": record.get("dialog"),
            }

        except Exception as exc:
            if attempt < MAX_ATTEMPTS:
                logging.warning(
                    "Ошибка обработки записи %s (id=%s), попытка %s/%s. "
                    "Повтор: %s/%s. Ошибка: %s: %s",
                    index, record_id, attempt, MAX_ATTEMPTS,
                    attempt + 1, MAX_ATTEMPTS, type(exc).__name__, exc,
                )
            else:
                logging.exception(
                    "Запись %s (id=%s) не обработана после %s попыток",
                    index, record_id, MAX_ATTEMPTS,
                )
                return {
                    "index": index,
                    "id": record_id,
                    "status": "error",
                    "attempts": attempt,
                    "prediction": None,
                    "predicted_card_type": None,
                    "card_free": None,
                    "children_card_free": None,
                    "active_additional_criteria": None,
                    "active_criteria": None,
                    "debit_evaluation": None,
                    "overall_evaluation": None,
                    "source_result": record.get("result"),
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
    """Метрики основной ноды; неоцениваемые ответы учитываются отдельно."""

    successful = [item for item in results if item.get("status") == "success"]
    evaluations = [
        item.get("debit_evaluation") or {}
        for item in successful
    ]

    scored_pairs = [
        (evaluation["gold_answer"], evaluation["predicted_answer"])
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


def calculate_overall_metrics(results: list[dict]) -> dict:
    """
    Рассчитывает общую оценку по всем успешно обработанным записям.

    overall_score:
        1 -> все активные критерии имеют answer=1;
        0 -> хотя бы один активный критерий имеет answer=0.
    """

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

    overall_score_rate = (
        score_1 / total_scored
        if total_scored
        else None
    )

    return {
        "total": len(successful),
        "scored": total_scored,
        "unscored": len(successful) - total_scored,
        "score_1": score_1,
        "score_0": score_0,
        "overall_score_rate": overall_score_rate,
        "evaluation_statuses": dict(status_counts),
    }



def calculate_activation_statistics(results: list[dict]) -> dict:
    """Показывает, сколько записей активировали 5, 1 или 0 критериев."""

    successful = [item for item in results if item.get("status") == "success"]
    counts = Counter(
        len(item.get("active_additional_criteria") or [])
        for item in successful
    )

    return {
        "records_with_5_additional_criteria": counts.get(5, 0),
        "records_with_1_additional_criterion": counts.get(1, 0),
        "records_with_0_additional_criteria": counts.get(0, 0),
    }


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
        "overall_metrics": run_info["overall_metrics"],
        "activation_statistics": run_info["activation_statistics"],
        "run_file": run_info["run_file"],
    })

    save_json(log_path, run_log)
    

def evaluate_overall(
    active_criteria: list[str],
    source_result: Any,
) -> dict:
    """
    Формирует итоговую оценку записи на основе answer
    всех критериев из active_criteria.

    Правила:
    - все answer = 1 -> overall_score = 1;
    - хотя бы один answer = 0 -> overall_score = 0;
    - отсутствующий или некорректный критерий -> unscored;
    - пустой active_criteria -> no_active_criteria.
    """

    if not active_criteria:
        return {
            "status": "no_active_criteria",
            "overall_score": None,
            "total_criteria": 0,
            "matched_criteria": 0,
            "positive_criteria": 0,
            "negative_criteria": 0,
            "criteria_evaluation": [],
        }

    criteria_evaluation = []
    has_invalid_criteria = False

    for criterion_name in active_criteria:
        gold_result = extract_gold_answer(
            source_result=source_result,
            criterion_name=criterion_name,
        )

        criterion_result = {
            "name": criterion_name,
            "status": gold_result["status"],
            "gold_answer": gold_result.get("gold_answer"),
        }

        if gold_result["status"] != "valid":
            has_invalid_criteria = True

        criteria_evaluation.append(criterion_result)

    matched_criteria = sum(
        item["status"] == "valid"
        for item in criteria_evaluation
    )

    positive_criteria = sum(
        item["gold_answer"] == 1
        for item in criteria_evaluation
        if item["status"] == "valid"
    )

    negative_criteria = sum(
        item["gold_answer"] == 0
        for item in criteria_evaluation
        if item["status"] == "valid"
    )

    # Если хотя бы один критерий невозможно проверить,
    # итоговая оценка записи не рассчитывается.
    if has_invalid_criteria:
        return {
            "status": "unscored",
            "overall_score": None,
            "total_criteria": len(active_criteria),
            "matched_criteria": matched_criteria,
            "positive_criteria": positive_criteria,
            "negative_criteria": negative_criteria,
            "criteria_evaluation": criteria_evaluation,
        }

    # Все критерии найдены и имеют корректные ответы.
    overall_score = int(negative_criteria == 0)

    return {
        "status": "scored",
        "overall_score": overall_score,
        "total_criteria": len(active_criteria),
        "matched_criteria": matched_criteria,
        "positive_criteria": positive_criteria,
        "negative_criteria": negative_criteria,
        "criteria_evaluation": criteria_evaluation,
    }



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
                logging.info("Прогресс: %s/%s", completed, len(dataset))

    results.sort(key=lambda item: item["index"])

    success_count = sum(item["status"] == "success" for item in results)
    error_count = sum(item["status"] == "error" for item in results)

    debit_metrics = calculate_debit_metrics(results)
    overall_metrics = calculate_overall_metrics(results)
    activation_statistics = calculate_activation_statistics(results)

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
        "overall_metrics": overall_metrics,
        "activation_statistics": activation_statistics,
        "metrics_scope_note": (
            "debit_metrics оценивает первую ноду по основному критерию. "
            "overall_metrics агрегирует результаты сопоставления всех "
            "активных критериев с Golden. Итоговая оценка записи равна 1, "
            "если все активные критерии имеют answer=1, иначе 0. "
            "Это агрегированная оценка, а не классическая Accuracy."
        ),
        "results": results,
    }

    errors = collect_errors(results)

    errors_file = RUNS_DIR / f"{run_id}_errors.json"
    save_json(errors_file, errors)

    logging.info("Количество записей с ошибками: %s", len(errors))
    logging.info("Файл с ошибками: %s", errors_file)

    save_json(run_file, run_info)
    save_json(RESULTS_DIR / "latest.json", run_info)

    update_run_log({
        **run_info,
        "run_file": str(Path("runs") / run_file.name),
    })

    logging.info("-" * 50)
    logging.info("ОЦЕНКА ОСНОВНОГО КРИТЕРИЯ")
    for metric in ("tp", "fp", "tn", "fn", "total", "unscored",
                   "accuracy", "precision", "recall", "f1"):
        logging.info("%s: %s", metric, debit_metrics.get(metric))

    logging.info("Статистика активации дополнительных критериев: %s",
                 activation_statistics)
    logging.info(
        "Метрики дополнительных критериев пока не рассчитаны: "
        "для них нет предсказаний модели."
    )
    logging.info("-" * 50)
    logging.info("Результаты: %s", run_file)
    logging.info("=" * 50)


    logging.info("-" * 50)
    logging.info("ОБЩАЯ ОЦЕНКА ПО АКТИВНЫМ КРИТЕРИЯМ")

    for metric in (
        "total",
        "scored",
        "unscored",
        "score_1",
        "score_0",
        "overall_score_rate",
    ):
        logging.info(
            "%s: %s",
            metric,
            overall_metrics.get(metric),
        )

    errors = collect_errors(results)

    save_json(
        RUNS_DIR / f"{run_id}_errors.json",
        errors,
    )


    return run_file


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Совместная обработка нод определения типа и бесплатности карты."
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
    run_evaluation(input_path=args.input, workers=args.workers)


if __name__ == "__main__":
    main()
