"""Чтение/запись сырого rent_v08.csv в исходном формате."""
from pathlib import Path

import pandas as pd

RAW_ENCODING = "cp1251"
RAW_SEP = "|"


def load_raw_str(path: Path) -> pd.DataFrame:
    """Читает rent_v08.csv как строки, чтобы сохранить исходный вид теста.

    Всё остаётся строками — это нужно, чтобы test_raw.csv после сохранения
    был побайтово совместим с тем, что отдаёт продуктовая система.
    """
    return pd.read_csv(
        path,
        sep=RAW_SEP,
        encoding=RAW_ENCODING,
        dtype=str,
        keep_default_na=False,
        na_values=[""],
    )


def load_raw(path: Path) -> pd.DataFrame:
    """Читает rent_v08.csv с приведением типов — для EDA и моделирования."""
    return pd.read_csv(
        path,
        sep=RAW_SEP,
        encoding=RAW_ENCODING,
        decimal=",",
        thousands=" ",
        parse_dates=["publication_date"],
        dayfirst=True,
    )


def save_raw(df: pd.DataFrame, path: Path) -> None:
    """Сохраняет DataFrame в исходном формате (для test_raw.csv)."""
    df.to_csv(
        path,
        index=False,
        sep=RAW_SEP,
        encoding=RAW_ENCODING,
    )