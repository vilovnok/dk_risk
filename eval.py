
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

# Отдельный экземпляр модели для каждого потока.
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
    """
    Возвращает экземпляр модели для текущего потока.

    Каждый поток использует собственный GigaChatClient,
    чтобы избежать одновременного обращения к одному объекту.
    """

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
# RECORD PROCESSING
# ============================================================

def process_record(
    index: int,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Обрабатывает одну запись датасета."""

    record_id = record.get("id")

    try:
        model = get_model()

        prediction = model.classify(record)

        return {
            "index": index,
            "id": record_id,
            "status": "success",
            "prediction": serialize_prediction(prediction),
            "source_result": record.get("result"),
            "error": None,
        }

    except Exception as exc:
        logging.exception(
            "Ошибка обработки записи %s (id=%s)",
            index,
            record_id,
        )

        return {
            "index": index,
            "id": record_id,
            "status": "error",
            "prediction": None,
            "source_result": record.get("result"),
            "error": f"{type(exc).__name__}: {exc}",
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
    logging.info("Результаты: %s", run_file)
    logging.info("=" * 50)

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
