from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import classification_report

from hackeggs.io import read_competition_data


def main() -> None:
    args = parse_args()
    data = read_competition_data(args.data_dir.expanduser().resolve())

    if data.train is None or data.label_column is None:
        raise ValueError("train.csv with labels is required for evaluation")

    predictions = read_predictions(args.predictions_jsonl.expanduser().resolve())
    train = data.train.reset_index(drop=True)
    y_pred = [item["label"] for item in predictions]
    y_true = [
        str(train.iloc[item.get("row_index", index)][data.label_column])
        for index, item in enumerate(predictions)
    ]

    print(classification_report(y_true, y_pred, zero_division=0))


def read_predictions(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved Qwen predictions against train labels.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=Path("outputs/ollama_predictions.jsonl"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
