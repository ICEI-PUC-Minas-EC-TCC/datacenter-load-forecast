"""Tabela supervisionada para a série de CPU do Alibaba v2018.

Alvo: cpu_util_percent h passos à frente. Atributos causais: defasagens e
estatísticas móveis da CPU, exógenas contemporâneas (memória, rede, disco) e
posição no ciclo diário. As exógenas em t são permitidas (contemporâneas); valor
futuro não entra. A ablação A/B/C seleciona subconjuntos de atributos.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

EXOGENOUS = ["mem", "net_in", "net_out", "disk"]


def feature_columns(cpu_lags: list[int], rolling_windows: list[int]) -> dict[str, list[str]]:
    cpu_cols = [f"cpu_lag_{lag}" for lag in cpu_lags]
    for window in rolling_windows:
        cpu_cols.append(f"cpu_roll_mean_{window}")
        cpu_cols.append(f"cpu_roll_std_{window}")
    cpu_cols += ["sin_day", "cos_day"]
    return {
        "A": cpu_cols,                                   # só CPU
        "B": cpu_cols + ["mem"],                          # CPU + memória
        "C": cpu_cols + EXOGENOUS,                        # CPU + mem + rede + disco
    }


def build_supervised_v2(
    frame: pd.DataFrame,
    *,
    cpu_lags: list[int],
    rolling_windows: list[int],
    horizons: list[int],
    grid_seconds: int,
) -> pd.DataFrame:
    """Uma linha por origem, com lookback causal e alvos diretos por horizonte."""
    cpu = frame["cpu"].to_numpy(dtype=float)
    timestamps = frame["timestamp"].to_numpy(dtype=float)
    n = len(frame)
    max_lag = max([*cpu_lags, *rolling_windows])
    max_horizon = max(horizons)
    if n <= max_lag + max_horizon:
        raise ValueError("Série curta demais para lags e horizontes configurados.")

    origins = np.arange(max_lag, n - max_horizon)
    rows: dict[str, np.ndarray] = {
        "origin_index": origins,
        "timestamp": timestamps[origins],
        "cpu_at_origin": cpu[origins],
    }
    for lag in cpu_lags:
        rows[f"cpu_lag_{lag}"] = cpu[origins - lag]
    for window in rolling_windows:
        means = np.empty(len(origins), dtype=float)
        stds = np.empty(len(origins), dtype=float)
        for position, origin in enumerate(origins):
            past = cpu[origin - window : origin]
            means[position] = past.mean()
            stds[position] = past.std(ddof=0)
        rows[f"cpu_roll_mean_{window}"] = means
        rows[f"cpu_roll_std_{window}"] = stds
    # exógenas contemporâneas na origem
    for column in EXOGENOUS:
        if column in frame.columns:
            rows[column] = frame[column].to_numpy(dtype=float)[origins]
        else:
            rows[column] = np.zeros(len(origins), dtype=float)
    # posição no ciclo de 24 h
    seconds_in_day = 86400.0
    phase = (timestamps[origins] % seconds_in_day) / seconds_in_day
    rows["sin_day"] = np.sin(2.0 * math.pi * phase)
    rows["cos_day"] = np.cos(2.0 * math.pi * phase)
    for horizon in horizons:
        rows[f"y_{horizon}"] = cpu[origins + horizon]
    table = pd.DataFrame(rows)
    # exógenas podem ter NaN (disco anômalo); preenche com a média do treino na execução
    return table


def split_origins(
    n_origins: int,
    *,
    test_fraction: float,
    validation_fraction: float,
    purge_steps: int,
) -> dict[str, np.ndarray]:
    """Corte temporal com purga imediatamente antes do teste."""
    test_count = int(n_origins * test_fraction)
    if test_count < 1:
        raise ValueError("Bloco de teste vazio.")
    remaining = n_origins - test_count - purge_steps
    if remaining < 2:
        raise ValueError("Série curta demais para treino, validação e purga.")
    validation_count = int(remaining * validation_fraction)
    if validation_count < 1:
        raise ValueError("Bloco de validação vazio.")
    train_count = remaining - validation_count
    positions = np.arange(n_origins)
    train_end = train_count
    validation_end = train_count + validation_count
    test_start = n_origins - test_count
    return {
        "train": positions[:train_end],
        "validation": positions[train_end:validation_end],
        "purge": positions[validation_end:test_start],
        "test": positions[test_start:],
    }
