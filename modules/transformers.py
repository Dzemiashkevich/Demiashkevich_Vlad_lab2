"""Трансформеры для rent_v08: чистка, групповое заполнение, FE."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "rent_rub"

# ============================================================
# Маппинги категорий (после strip/lower/rstrip)
# ============================================================

HOUSE_TYPE_MAP = {
    "панель": "панельный", "панельн": "панельный",
    "панельный": "панельный", "панельный дом": "панельный",
    "кирпич": "кирпичный", "кирпичный": "кирпичный", "кирпичный дом": "кирпичный",
    "монолит": "монолитный", "монолитный": "монолитный", "монолитный дом": "монолитный",
    "блок": "блочный", "блочн": "блочный", "блочный": "блочный", "блочный дом": "блочный",
    "дерево": "деревянный", "деревян": "деревянный",
    "деревянный": "деревянный", "деревянный дом": "деревянный",
}

CATEGORY_MAP = {
    "house_type": HOUSE_TYPE_MAP,
    "elevator": {"да": "да", "нет": "нет"},
    "appliances": {"да": "да", "нет": "нет"},
    "pets_allowed": {"да": "да", "нет": "нет"},
    "seller_type": {"собственник": "собственник", "агентство": "агентство"},
    "furniture": {"полностью": "полностью", "частично": "частично", "нет": "нет"},
    "parking": {"нет": "нет", "открытая": "открытая", "подземная": "подземная"},
    "renovation": {
        "косметический": "косметический",
        "евроремонт": "евроремонт",
        "без ремонта": "без ремонта",
        "дизайнерский": "дизайнерский",
    },
}

DOMAIN_CLIPS = {
    "ceiling_height": (2.0, 4.5),
    "distance_to_center_km": (0.3, 50.0),
    "metro_distance_m": (0.0, 10_000.0),
    "total_area": (10.0, 300.0),
    "year_built": (1900.0, 2026.0),
    "floors_total": (1.0, 60.0),
    "floor": (1.0, 60.0),
    "rooms": (0.0, 10.0),
    "max_tenants": (1.0, 20.0),
    "photos_count": (0.0, 50.0),
}

NUMERIC_RAW_COLS = [
    "total_area",
    "rooms",
    "max_tenants",
    "metro_distance_m",
    "distance_to_center_km",
    "ceiling_height",
    "photos_count",
    "year_built",
    "floors_total",
    "floor",
]

ENGINEERED_COLS = [
    "floor_ratio",
    "is_first_floor",
    "is_last_floor",
    "ceiling_was_outlier",
]

NUMERIC_PIPELINE_COLS = NUMERIC_RAW_COLS + ENGINEERED_COLS

CATEGORICAL_COLS = [
    "district",
    "house_type",
    "elevator",
    "renovation",
    "furniture",
    "appliances",
    "parking",
    "pets_allowed",
    "seller_type",
]

DROP_COLS = ["listing_id", "publication_date"]

DEFAULT_LOG_COLS = ["total_area", "metro_distance_m", "distance_to_center_km"]


class LogFeatureAdder(BaseEstimator, TransformerMixin):
    """Добавляет log1p-признаки для указанных числовых колонок."""

    def __init__(self, cols=None, prefix="log1p_"):
        self.cols = cols if cols is not None else list(DEFAULT_LOG_COLS)
        self.prefix = prefix

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                vals = pd.to_numeric(X[col], errors="coerce").clip(lower=0.0)
                X[f"{self.prefix}{col}"] = np.log1p(vals)
        return X

# ============================================================
# 1. Нормализация категорий
# ============================================================

class CategoricalNormalizer(BaseEstimator, TransformerMixin):
    def __init__(self, mappings=None):
        self.mappings = mappings or CATEGORY_MAP

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col, mapping in self.mappings.items():
            if col not in X.columns:
                continue
            s = (X[col].astype("string")
                 .str.strip().str.lower().str.rstrip("."))
            X[col] = s.replace(mapping)
        return X


# ============================================================
# 2. rooms: str → number, "студия" → 0
# ============================================================

class RoomsToNumber(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "rooms" in X.columns:
            s = X["rooms"].astype("string").str.strip().str.lower()
            s = s.replace({"студия": "0", "studio": "0"})
            X["rooms"] = pd.to_numeric(s, errors="coerce")
        return X


# ============================================================
# 3. Невалидные значения → NaN
# ============================================================

class InvalidValueCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "floors_total" in X.columns:
            X.loc[X["floors_total"] <= 0, "floors_total"] = np.nan
        if {"floor", "floors_total"}.issubset(X.columns):
            bad = X["floor"] > X["floors_total"]
            X.loc[bad, "floor"] = np.nan
        return X


# ============================================================
# 4. ceiling_height: флаг ДО клиппинга + клиппинг
# ============================================================

class CeilingOutlierFlagger(BaseEstimator, TransformerMixin):
    def __init__(self, lower=2.0, upper=4.5):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "ceiling_height" in X.columns:
            X["ceiling_was_outlier"] = (
                (X["ceiling_height"] > self.upper) |
                (X["ceiling_height"] < self.lower)
            ).astype(int)
            X["ceiling_height"] = X["ceiling_height"].clip(self.lower, self.upper)
        return X


# ============================================================
# 5. Доменный клиппинг остальных
# ============================================================

class DomainClipper(BaseEstimator, TransformerMixin):
    def __init__(self, clips=None):
        self.clips = clips or DOMAIN_CLIPS

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col, (lo, hi) in self.clips.items():
            if col in X.columns:
                X[col] = X[col].clip(lower=lo, upper=hi)
        return X


# ============================================================
# 6. Групповое заполнение пропусков
# ============================================================

class GroupImputer(BaseEstimator, TransformerMixin):
    """Заполняет target_col агрегатом по группам в group_cols.

    - fit учится только на train;
    - в transform группы, которых не было в train, получают fallback;
    - add_indicator=True создаёт {target_col}_was_missing.
    """

    def __init__(
        self,
        target_col,
        group_cols,
        strategy="auto",
        bin_cols=None,
        min_group_size=10,
        add_indicator=True,
    ):
        self.target_col = target_col
        self.group_cols = group_cols
        self.strategy = strategy
        self.bin_cols = bin_cols
        self.min_group_size = min_group_size
        self.add_indicator = add_indicator

    def _get_bin_cols(self):
        return self.bin_cols if self.bin_cols is not None else {}

    def _prepare_groups(self, X):
        bin_cols = self._get_bin_cols()
        g = pd.DataFrame(index=X.index)
        for col in self.group_cols:
            if col in bin_cols:
                g[col] = pd.cut(
                    X[col], bins=bin_cols[col], duplicates="drop"
                ).astype(str)
            else:
                g[col] = X[col].astype(str)
        return g

    def _choose_strategy(self, s):
        if self.strategy in ("mode", "median", "mean"):
            return self.strategy
        if s.dtype.kind in "OSU":
            return "mode"
        return "median"

    def fit(self, X, y=None):
        s = X[self.target_col].dropna()
        strat = self._choose_strategy(s)

        if strat == "mode":
            m = s.mode()
            self.fallback_ = m.iloc[0] if len(m) else "unknown"
            agg = lambda x: x.mode().iloc[0] if len(x.mode()) else np.nan
        elif strat == "mean":
            self.fallback_ = float(s.mean()) if len(s) else 0.0
            agg = "mean"
        else:
            self.fallback_ = float(s.median()) if len(s) else 0.0
            agg = "median"

        g = self._prepare_groups(X)
        g[self.target_col] = X[self.target_col]
        aggs = g.groupby(self.group_cols, observed=True)[self.target_col].agg(agg)
        counts = g.groupby(self.group_cols, observed=True)[self.target_col].count()
        self.group_aggs_ = aggs.loc[counts >= self.min_group_size]
        return self

    def transform(self, X):
        X = X.copy()
        mask = X[self.target_col].isna()
        if not mask.any():
            if self.add_indicator and f"{self.target_col}_was_missing" not in X.columns:
                X[f"{self.target_col}_was_missing"] = 0
            return X

        g = self._prepare_groups(X.loc[mask])
        merged = g.merge(
            self.group_aggs_.rename("_fill").reset_index(),
            on=self.group_cols,
            how="left",
        )
        fill = merged["_fill"].fillna(self.fallback_).values
        X.loc[mask, self.target_col] = fill

        if self.add_indicator:
            X[f"{self.target_col}_was_missing"] = mask.astype(int)
        return X


# ============================================================
# 7. Feature engineering
# ============================================================

class RentFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, ref_year=2026):
        self.ref_year = ref_year

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if {"floor", "floors_total"}.issubset(X.columns):
            safe = X["floors_total"].replace(0, np.nan)
            X["floor_ratio"] = X["floor"] / safe
            X["is_first_floor"] = (X["floor"] == 1).astype(int)
            X["is_last_floor"] = (X["floor"] == X["floors_total"]).astype(int)

        return X


# ============================================================
# 8. rooms_cat
# ============================================================

class RoomsCategorizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if "rooms" in X.columns:
            r = X["rooms"]
            X["rooms_cat"] = pd.Series(
                np.where(r >= 4, "4plus",
                         r.fillna(-1).astype("Int64").astype(str)),
                index=X.index,
            ).replace("-1", "unknown")
        return X