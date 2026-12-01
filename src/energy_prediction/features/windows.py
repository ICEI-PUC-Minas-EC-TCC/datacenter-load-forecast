"""Janelas deslizantes multivariadas para os modelos neurais.

Constrói amostras (n, lookback, n_features) e o alvo h passos à frente, usando
apenas observações anteriores à origem. Partilha a mesma convenção causal da
tabela supervisionada dos modelos clássicos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_windows(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devolve (X, y, origins).

    X[i] cobre as posições [origin-lookback+1, origin]; y[i] é o alvo em
    origin+horizon; origins[i] é o índice da origem na série.
    """
    values = frame[feature_columns].to_numpy(dtype=float)
    target = frame[target_column].to_numpy(dtype=float)
    n = len(frame)
    origins = np.arange(lookback - 1, n - horizon)
    x = np.empty((len(origins), lookback, len(feature_columns)), dtype=float)
    y = np.empty(len(origins), dtype=float)
    for position, origin in enumerate(origins):
        x[position] = values[origin - lookback + 1 : origin + 1]
        y[position] = target[origin + horizon]
    return x, y, origins


def split_by_origin(
    origins: np.ndarray,
    n_series: int,
    test_fraction: float,
    validation_fraction: float,
    purge: int,
) -> dict[str, np.ndarray]:
    """Corte temporal das janelas, alinhado ao split dos modelos clássicos."""
    n = len(origins)
    test_count = int(n * test_fraction)
    remaining = n - test_count - purge
    validation_count = int(remaining * validation_fraction)
    train_count = remaining - validation_count
    positions = np.arange(n)
    return {
        "train": positions[:train_count],
        "validation": positions[train_count : train_count + validation_count],
        "test": positions[n - test_count :],
    }
