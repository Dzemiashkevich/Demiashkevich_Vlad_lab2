"""Инференс на сырой тестовой выборке.

Запуск:
    python inference.py --test_path data/interim/test_raw.csv
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from modules.transformers import (  # noqa: F401
    TARGET, CategoricalNormalizer, RoomsToNumber, InvalidValueCleaner,
    CeilingOutlierFlagger, DomainClipper, GroupImputer,
    RentFeatureBuilder, RoomsCategorizer,
)
from modules.io import load_raw


def predict(model, df: pd.DataFrame) -> np.ndarray:
    X = df.drop(columns=[TARGET], errors="ignore")
    return model.predict(X)


def main(test_path: str) -> None:
    test_path = Path(test_path)
    assert test_path.exists(), f"Файл не найден: {test_path}"

    model = joblib.load(Path(__file__).parent / "models" / "best_model.joblib")
    test_df = load_raw(test_path)

    y_pred = predict(model, test_df)

    out_df = test_df.copy()
    out_df["predict"] = y_pred
    out_csv = test_path.with_name(f"{test_path.stem}_predicts.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"Predictions saved: {out_csv}")

    if TARGET in test_df.columns and test_df[TARGET].notna().any():
        mask = test_df[TARGET].notna()
        y_true = test_df.loc[mask, TARGET]
        y_hat = y_pred[mask.values]
        r2 = r2_score(y_true, y_hat)
        mae = mean_absolute_error(y_true, y_hat)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_hat)))
        line = f"R2={r2:.4f}|MAE={mae:.2f}|RMSE={rmse:.2f}"
        out_metrics = test_path.with_name(f"{test_path.stem}_metrics.txt")
        out_metrics.write_text(line, encoding="utf-8")
        print(f"Metrics saved: {out_metrics}")
        print(line)
    else:
        print("rent_rub отсутствует в тесте — метрики не считаются.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_path", required=True, type=str)
    args = parser.parse_args()
    main(args.test_path)