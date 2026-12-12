import argparse
import json
import logging
import threading

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any


from classifier.card_type_model import GigaChatCardTypeModel
from classifier.llm import GigaChatClient


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

INPUT_PATH = PROJECT_DIR / "predicts" / "pool_1_prepared.json"

RESULTS_DIR = PROJECT_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

DEFAULT_WORKERS = 5

DEBIT_CATEGORY = (
    'Из диалога понятно, что сотрудник пытается продать "Дебетовую карту"'
)

DEFAULT_WORKERS = 5
MAX_RETRIES = 3
MAX_ATTEMPTS = MAX_RETRIES + 1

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
    """Загружает исходный датасет."""

    if not path.exists():
        raise FileNotFoundError(
            f"Файл с данными не найден: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "Ожидался JSON-массив объектов."
        )

    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(
                f"Запись {index} не является JSON-объектом."
            )

        if "part_system_prompt" not in record:
            raise ValueError(
                f"В записи {index} отсутствует part_system_prompt."
            )

    return data


# ============================================================
# MODEL INITIALIZATION
# ============================================================

def get_model() -> GigaChatCardTypeModel:
    """Возвращает экземпляр модели для текущего потока."""

    model = getattr(_thread_local, "model", None)

    if model is None:
        client = GigaChatClient()

        model = GigaChatCardTypeModel(
            client=client
        )

        _thread_local.model = model

    return model


# ============================================================
# RESULT SERIALIZATION
# ============================================================

def serialize_prediction(prediction: Any) -> dict:
    """Преобразует результат Pydantic в обычный словарь."""

    if hasattr(prediction, "model_dump"):
        return prediction.model_dump()

    if hasattr(prediction, "dict"):
        return prediction.dict()

    if isinstance(prediction, dict):
        return prediction

    raise TypeError(
        "Неизвестный формат результата классификации."
    )


# ============================================================
# DEBIT EVALUATION
# ============================================================

def evaluate_debit(predicted_card_type: str, source_result) -> dict:
    """
    Оценивает бинарную классификацию:
    debit   -> положительный класс (1)
    unknown -> отрицательный класс (0)
    """

    if predicted_card_type not in {"debit", "unknown"}:
        return {
            "status": "invalid_prediction",
            "is_correct": None,
        }

    if not isinstance(source_result, list):
        return {
            "status": "missing_category",
            "is_correct": None,
        }

    matching_categories = [
        item
        for item in source_result
        if isinstance(item, dict)
        and item.get("category") == DEBIT_CATEGORY
    ]

    if not matching_categories:
        return {
            "status": "missing_category",
            "is_correct": None,
        }

    answers = {
        str(item.get("answer"))
        for item in matching_categories
    }

    if len(answers) != 1:
        return {
            "status": "ambiguous_answer",
            "is_correct": None,
        }

    answer = answers.pop()

    if answer not in {"0", "1"}:
        return {
            "status": "invalid_answer",
            "is_correct": None,
        }

    predicted_answer = "1" if predicted_card_type == "debit" else "0"

    is_correct = predicted_answer == answer

    return {
        "status": "correct" if is_correct else "incorrect",
        "is_correct": is_correct,
        "gold_answer": int(answer),
        "predicted_answer": int(predicted_answer),
    }


# ============================================================
# RECORD PROCESSING
# ============================================================


def process_record(
    index: int,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Обрабатывает одну запись с повторными попытками при ошибках."""

    record_id = record.get("id")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            model = get_model()

            prediction = model.classify(record)

            prediction_dict = serialize_prediction(prediction)

            predicted_card_type = str(
                prediction_dict.get("card_type", "")
            ).strip().lower()

            if predicted_card_type not in {
                "debit",
                "credit",
                "unknown",
            }:
                raise ValueError(
                    f"Неизвестный card_type: {predicted_card_type}"
                )

            debit_evaluation = evaluate_debit(
                predicted_card_type=predicted_card_type,
                source_result=record.get("result"),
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
                "prediction": prediction_dict,
                "predicted_card_type": predicted_card_type,
                "debit_evaluation": debit_evaluation,
                "source_result": record.get("result"),
                "error": None,
            }

        except Exception as exc:
            if attempt < MAX_ATTEMPTS:
                logging.warning(
                    "Ошибка обработки записи %s (id=%s). "
                    "Попытка %s/%s не удалась. "
                    "Повторная попытка %s/%s. Ошибка: %s: %s",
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
                    "Запись %s (id=%s) не обработана "
                    "после %s попыток",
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
                    "debit_evaluation": None,
                    "source_result": record.get("result"),
                    "error": f"{type(exc).__name__}: {exc}",
                }


# ============================================================
# DEBIT METRICS
# ============================================================

def calculate_debit_metrics(results: list[dict]) -> dict:
    """
    Рассчитывает метрики бинарной классификации:
    debit   = 1
    unknown = 0
    """

    successful_results = [
        item
        for item in results
        if item.get("status") == "success"
    ]

    scored_results = [
        item
        for item in successful_results
        if item.get("debit_evaluation", {}).get("status")
        in {"correct", "incorrect"}
    ]

    tp = 0
    fp = 0
    tn = 0
    fn = 0

    for item in scored_results:
        evaluation = item["debit_evaluation"]

        gold = evaluation["gold_answer"]
        predicted = evaluation["predicted_answer"]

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

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None
        and recall is not None
        and (precision + recall) > 0
        else 0.0 if precision == 0 or recall == 0 else None
    )

    unscored = len(successful_results) - len(scored_results)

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
        "unscored": unscored,
    }


# ============================================================
# JSON SAVING
# ============================================================

def save_json(path: Path, data: Any) -> None:
    """Сохраняет JSON в UTF-8."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    temp_path.replace(path)


# ============================================================
# RUN HISTORY
# ============================================================

def update_run_log(run_info: dict[str, Any]) -> None:
    """Обновляет историю запусков."""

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
    """Запускает многопоточную обработку датасета."""

    if workers < 1:
        raise ValueError(
            "Количество потоков должно быть больше нуля."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUNS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = load_dataset(input_path)

    started_at = datetime.now().astimezone()

    run_id = started_at.strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    logging.info("Начало обработки")
    logging.info("Количество записей: %s", len(dataset))
    logging.info("Количество потоков: %s", workers)
    logging.info("Run ID: %s", run_id)

    results = []

    # --------------------------------------------------------
    # PARALLEL PROCESSING
    # --------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        futures = {
            executor.submit(
                process_record,
                index,
                record,
            ): index
            for index, record in enumerate(dataset)
        }

        completed = 0

        for future in as_completed(futures):

            result = future.result()

            results.append(result)

            completed += 1

            if (
                completed % 10 == 0
                or completed == len(dataset)
            ):
                logging.info(
                    "Прогресс: %s/%s",
                    completed,
                    len(dataset),
                )

    # Восстанавливаем исходный порядок записей.
    results.sort(
        key=lambda item: item["index"]
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    success_count = sum(
        item["status"] == "success"
        for item in results
    )

    error_count = sum(
        item["status"] == "error"
        for item in results
    )

    debit_metrics = calculate_debit_metrics(results)

    finished_at = datetime.now().astimezone()

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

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
        "results": results,
    }

    # Полные результаты текущего запуска.
    save_json(
        run_file,
        run_info,
    )

    # Результаты последнего запуска.
    save_json(
        RESULTS_DIR / "latest.json",
        run_info,
    )

    # История запусков.
    update_run_log({
        **run_info,
        "run_file": str(
            Path("runs") / run_file.name
        ),
    })

    # --------------------------------------------------------
    # FINAL LOG
    # --------------------------------------------------------

    logging.info("=" * 50)
    logging.info("Обработка завершена")
    logging.info("Всего записей: %s", len(dataset))
    logging.info("Успешно: %s", success_count)
    logging.info("Ошибок: %s", error_count)

    logging.info("-" * 50)
    logging.info("ОЦЕНКА DEBIT")
    logging.info(
        "Предсказано debit: %s",
        debit_metrics["debit_predictions"],
    )
    logging.info(
        "Правильно: %s",
        debit_metrics["correct"],
    )
    logging.info(
        "Неправильно: %s",
        debit_metrics["incorrect"],
    )
    logging.info(
        "Без оценки: %s",
        debit_metrics["unscored"],
    )
    logging.info(
        "Accuracy debit: %s%%",
        debit_metrics["accuracy_percent"],
    )

    logging.info("-" * 50)
    logging.info("Результаты: %s", run_file)
    logging.info("=" * 50)

    print("\nБинарная оценка классификации:")
    print(f"  TP:        {debit_metrics['tp']}")
    print(f"  FP:        {debit_metrics['fp']}")
    print(f"  TN:        {debit_metrics['tn']}")
    print(f"  FN:        {debit_metrics['fn']}")
    print(f"  Unscored:  {debit_metrics['unscored']}")
    print(f"  Accuracy:  {debit_metrics['accuracy']}")
    print(f"  Precision: {debit_metrics['precision']}")
    print(f"  Recall:    {debit_metrics['recall']}")
    print(f"  F1:        {debit_metrics['f1']}")

    return run_file


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Оценка модели определения типа карты."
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
