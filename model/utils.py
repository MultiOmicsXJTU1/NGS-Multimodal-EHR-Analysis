import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent


def _find_file(env_name: str, candidates: Iterable[str]) -> Path | None:
    """Return the first existing path, preferring an explicit environment variable."""
    value = os.environ.get(env_name)
    paths = [Path(value)] if value else []
    paths.extend(ROOT / name for name in candidates)
    for path in paths:
        if path.exists() and path.is_file():
            return path
    return None


def _read_table(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _load_first(env_name: str, candidates: Iterable[str]) -> pd.DataFrame:
    return _read_table(_find_file(env_name, candidates))


# These names cover the files used by the experiment scripts.  Override them
# with PERSON_DATA, LABEL_DATA, and EXAMINE_DATA when using another layout.
person_df = _load_first(
    "PERSON_DATA",
    (
        "person_df.xlsx",
        "person.xlsx",
        "患者信息.xlsx",
        "患者信息.csv",
        "person_df.csv",
    ),
)
label_df = _load_first(
    "LABEL_DATA",
    (
        "label_df.xlsx",
        "labels.xlsx",
        "疾病标签.xlsx",
        "疾病标签.csv",
        "label_df.csv",
    ),
)
examine_df = _load_first(
    "EXAMINE_DATA",
    (
        "examine_df.xlsx",
        "laboratory.xlsx",
        "检验数据.xlsx",
        "检验数据.csv",
        "examine_df.csv",
    ),
)


# Label order used in the reported ten-label evaluation.  If label_df contains
# an explicit ordered label column, it takes precedence over this fallback.
keep_labels = [
    "呼吸心跳骤停",
    "急性肝功能衰竭",
    "细菌性肺炎",
    "肺功能不全",
    "急性呼吸窘迫综合征",
    "多脏器功能衰竭",
    "病毒性脑炎",
    "颅内感染",
    "感染性休克",
    "脓毒血症",
]


def _label_column(df: pd.DataFrame) -> str | None:
    for name in ("ICD_NAME", "疾病名称", "label_name", "label", "诊断"):
        if name in df.columns:
            return name
    return None


if not label_df.empty:
    column = _label_column(label_df)
    if column is not None:
        values = [x for x in label_df[column].dropna().tolist() if str(x).strip()]
        if values:
            # Preserve first appearance and restrict to the labels used by the
            # experiments when those labels are present in the source table.
            ordered = list(dict.fromkeys(values))
            if set(keep_labels).issubset(set(ordered)):
                keep_labels = [x for x in ordered if x in set(keep_labels)]
            else:
                keep_labels = ordered


label_to_int = {name: i for i, name in enumerate(keep_labels)}
id_to_label: dict[object, list[int]] = {}


def _pick(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


if not label_df.empty:
    id_col = _pick(label_df, ("完整住院号", "住院号", "patient_id", "id"))
    name_col = _label_column(label_df)
    if id_col and name_col:
        for pid, group in label_df.groupby(id_col, dropna=True):
            labels: list[int] = []
            for value in group[name_col].dropna():
                if value in label_to_int:
                    labels.append(label_to_int[value])
                elif str(value).isdigit() and 0 <= int(value) < len(keep_labels):
                    labels.append(int(value))
            if labels:
                id_to_label[pid] = sorted(set(labels))


# Compatibility aliases used by the original scripts (the misspelling is kept
# intentionally so existing imports continue to work).
int_to_lable = {i: name for name, i in label_to_int.items()}


if torch.cuda.is_available():
    device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
else:
    device = torch.device("cpu")


__all__ = [
    "person_df",
    "label_df",
    "examine_df",
    "keep_labels",
    "label_to_int",
    "id_to_label",
    "int_to_lable",
    "device",
]
