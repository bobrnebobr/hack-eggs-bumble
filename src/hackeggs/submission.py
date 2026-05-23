from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def build_submission(
    sample_submission: pd.DataFrame,
    row_ids: Iterable[object],
    labels: Iterable[str],
    classes: list[str],
) -> pd.DataFrame:
    submission = sample_submission.copy()
    row_ids = list(row_ids)
    labels = list(labels)

    if len(submission) != len(labels):
        raise ValueError(
            f"sample_submission has {len(submission)} rows, but got {len(labels)} predictions"
        )

    if len(submission.columns) == 2 and submission.columns[1] not in classes:
        submission.iloc[:, 1] = labels
        return submission

    class_columns = [column for column in submission.columns if column in classes]
    if class_columns:
        for column in class_columns:
            submission[column] = 0.0
        for row_index, label in enumerate(labels):
            if label in submission.columns:
                submission.at[row_index, label] = 1.0
        return submission

    if len(submission.columns) == 1:
        submission["label"] = labels
        return submission

    id_column = submission.columns[0]
    label_column = submission.columns[1]
    submission[id_column] = row_ids
    submission[label_column] = labels
    return submission

