from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from hackeggs.io import load_classes, read_competition_data, resolve_video_path
from hackeggs.ollama import DEFAULT_MODEL, OllamaVideoClassifier
from hackeggs.submission import build_submission
from hackeggs.video import sample_video_frames


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    predictions_jsonl = args.predictions_jsonl.expanduser().resolve()
    classes_path = args.classes.expanduser().resolve()

    data = read_competition_data(data_dir)
    classes = load_classes(data, classes_path)
    classifier = OllamaVideoClassifier(
        model=args.model,
        base_url=args.ollama_url,
        timeout=args.timeout,
        temperature=args.temperature,
        num_predict=args.num_predict,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if args.split == "train":
        if data.train is None:
            raise ValueError("--split train requires train.csv")
        rows = data.train
    else:
        rows = data.test

    rows = rows.head(args.limit) if args.limit else rows
    row_ids: list[object] = []
    labels: list[str] = []

    with predictions_jsonl.open("w", encoding="utf-8") as fp:
        for row_index, row in tqdm(rows.iterrows(), total=len(rows), desc=f"Ollama {args.split} predictions"):
            raw_video_value = row[data.video_column]
            video_path = resolve_video_path(data_dir, raw_video_value)
            frames = sample_video_frames(video_path, num_frames=args.num_frames)
            prediction = classifier.predict(frames=frames, classes=classes, video_path=video_path)

            row_id = row.iloc[0]
            row_ids.append(row_id)
            labels.append(prediction.label)
            fp.write(
                json.dumps(
                    {
                        "row_index": int(row_index),
                        "row_id": row_id,
                        "split": args.split,
                        "video": str(raw_video_value),
                        "video_path": str(video_path),
                        "label": prediction.label,
                        "confidence": prediction.confidence,
                        "evidence": prediction.evidence,
                        "raw_text": prediction.raw_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    if args.split == "train":
        return

    sample = data.sample_submission.head(args.limit) if args.limit else data.sample_submission
    submission = build_submission(
        sample_submission=sample,
        row_ids=row_ids,
        labels=labels,
        classes=classes,
    )
    submission.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict boxing actions with Qwen2.5-VL via Ollama.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.txt"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission.csv"))
    parser.add_argument(
        "--predictions-jsonl",
        type=Path,
        default=Path("outputs/ollama_predictions.jsonl"),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--num-frames", type=int, default=12)
    parser.add_argument("--num-predict", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=("test", "train"), default="test")
    return parser.parse_args()


if __name__ == "__main__":
    main()
