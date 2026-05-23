from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


VIDEO_COLUMNS = ("video", "video_id", "filename", "file_name", "path", "filepath", "file_path", "id")
LABEL_COLUMNS = ("label", "target", "class", "action", "category")


@dataclass(frozen=True)
class CompetitionData:
    data_dir: Path
    train_csv: Path | None
    test_csv: Path
    sample_submission_csv: Path
    train: pd.DataFrame | None
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    video_column: str
    label_column: str | None


def read_competition_data(data_dir: Path) -> CompetitionData:
    train_csv = data_dir / "train.csv"
    test_csv = data_dir / "test.csv"
    sample_submission_csv = data_dir / "sample_submission.csv"

    if not test_csv.exists():
        raise FileNotFoundError(f"Missing {test_csv}")
    if not sample_submission_csv.exists():
        raise FileNotFoundError(f"Missing {sample_submission_csv}")

    train = pd.read_csv(train_csv) if train_csv.exists() else None
    test = pd.read_csv(test_csv)
    sample_submission = pd.read_csv(sample_submission_csv)

    video_column = find_first_column(test, VIDEO_COLUMNS)
    if video_column is None:
        video_column = test.columns[0]

    label_column = find_first_column(train, LABEL_COLUMNS) if train is not None else None

    return CompetitionData(
        data_dir=data_dir,
        train_csv=train_csv if train_csv.exists() else None,
        test_csv=test_csv,
        sample_submission_csv=sample_submission_csv,
        train=train,
        test=test,
        sample_submission=sample_submission,
        video_column=video_column,
        label_column=label_column,
    )


def find_first_column(df: pd.DataFrame | None, candidates: tuple[str, ...]) -> str | None:
    if df is None:
        return None
    lower_to_original = {column.lower(): column for column in df.columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    return None


def load_classes(data: CompetitionData, classes_path: Path) -> list[str]:
    classes_from_file = [
        line.strip()
        for line in classes_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if classes_from_file:
        return classes_from_file

    if data.train is not None and data.label_column is not None:
        labels = data.train[data.label_column].dropna().astype(str).unique().tolist()
        return sorted(labels)

    sample_columns = data.sample_submission.columns.tolist()
    if len(sample_columns) > 2:
        return sample_columns[1:]

    raise ValueError(
        "Could not infer classes. Add one class per line to configs/classes.txt "
        "or provide train.csv with a label column."
    )


def resolve_video_path(data_dir: Path, raw_value: object) -> Path:
    raw = str(raw_value)
    path = Path(raw)
    if path.is_absolute() and path.exists():
        return path

    candidates = [
        data_dir / raw,
        data_dir / "train" / raw,
        data_dir / "test" / raw,
        data_dir / "videos" / raw,
        data_dir / "train_videos" / raw,
        data_dir / "test_videos" / raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    if path.suffix:
        raise FileNotFoundError(f"Video not found for value {raw!r}")

    for suffix in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        for base in (
            data_dir,
            data_dir / "train",
            data_dir / "test",
            data_dir / "videos",
            data_dir / "train_videos",
            data_dir / "test_videos",
        ):
            candidate = base / f"{raw}{suffix}"
            if candidate.exists():
                return candidate

    raise FileNotFoundError(f"Video not found for value {raw!r}")
