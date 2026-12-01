"""XGBoost sobre resíduos e híbrido Kalman + XGBoost.

- XGBoost residual: em vez de prever o nível, prevê o incremento
  delta = y_{t+h} - u_t, somando de volta o valor da origem. Ajuda quando a
  série tem nível alto e o que varia é a mudança.
- Híbrido Kalman + XGBoost: o Kalman dá a previsão de nível (baseline) e o
  XGBoost aprende o resíduo que o Kalman deixa, a partir dos atributos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


def _xgb(seed: int) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=0,
        tree_method="hist",
    )


def predict_xgb_residual(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    target: str,
    origin_column: str,
    seed: int,
) -> np.ndarray:
    """Treina no delta (alvo - valor na origem) e reconstrói o nível previsto."""
    x_train = train.loc[:, columns].to_numpy(dtype=float)
    x_test = test.loc[:, columns].to_numpy(dtype=float)
    delta_train = train[target].to_numpy(dtype=float) - train[origin_column].to_numpy(dtype=float)
    model = _xgb(seed)
    model.fit(x_train, delta_train)
    delta_pred = model.predict(x_test)
    return test[origin_column].to_numpy(dtype=float) + delta_pred


def predict_hybrid_kalman_xgb(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    target: str,
    kalman_train_pred: np.ndarray,
    kalman_test_pred: np.ndarray,
    seed: int,
) -> np.ndarray:
    """XGBoost aprende o resíduo que o Kalman deixa e corrige a previsão."""
    x_train = train.loc[:, columns].to_numpy(dtype=float)
    x_test = test.loc[:, columns].to_numpy(dtype=float)
    residual_train = train[target].to_numpy(dtype=float) - np.asarray(kalman_train_pred, dtype=float)
    model = _xgb(seed)
    model.fit(x_train, residual_train)
    residual_pred = model.predict(x_test)
    return np.asarray(kalman_test_pred, dtype=float) + residual_pred
