"""Testes dos módulos da V2: potência, Kalman, residual, janelas e análise."""

import numpy as np
import pandas as pd
import pytest

from energy_prediction.evaluation.analysis import (
    block_bootstrap_skill,
    peak_metrics,
    permutation_importance,
)
from energy_prediction.features.supervised_v2 import build_supervised_v2, feature_columns, split_origins
from energy_prediction.features.windows import build_windows, split_by_origin
from energy_prediction.models.statistical import fit_kalman, kalman_filter_level, kalman_forecast
from energy_prediction.power.model import (
    energy_relative_error,
    it_energy_kwh,
    normalize_utilization,
    server_power,
)


def _series(n: int) -> pd.DataFrame:
    idx = np.arange(n)
    return pd.DataFrame({
        "timestamp": idx * 300.0,
        "cpu": 40 + 10 * np.sin(idx / 5.0),
        "mem": 80 + 0 * idx,
        "net_in": 30.0 + idx % 3,
        "net_out": 25.0 + idx % 2,
        "disk": 5.0 + idx % 4,
        "n_rows": 100,
    })


def test_power_endpoints():
    assert server_power(np.array([0.0]), 200.0, 500.0, 1.4)[0] == pytest.approx(200.0)
    assert server_power(np.array([1.0]), 200.0, 500.0, 1.4)[0] == pytest.approx(500.0)


def test_normalize_cpu_percent():
    out = normalize_utilization(np.array([0.0, 50.0, 100.0, 120.0]), 100.0)
    assert out.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.0])


def test_energy_monotonic_in_utilization():
    low = it_energy_kwh(server_power(np.full(10, 0.2), 200, 500, 1.4), 300)
    high = it_energy_kwh(server_power(np.full(10, 0.8), 200, 500, 1.4), 300)
    assert high > low
    assert energy_relative_error(110.0, 100.0) == pytest.approx(0.1)


def test_kalman_tracks_level():
    rng = np.random.default_rng(0)
    level = np.cumsum(rng.normal(scale=0.5, size=300)) + 40
    noisy = level + rng.normal(scale=1.0, size=300)
    q, rr = fit_kalman(noisy)
    filtered, ll = kalman_filter_level(noisy, q, rr)
    # o filtrado deve seguir o nível verdadeiro melhor que a observação crua
    assert np.mean(np.abs(filtered - level)) < np.mean(np.abs(noisy - level))


def test_kalman_forecast_uses_only_past():
    s = np.arange(50, dtype=float)
    q, rr = fit_kalman(s[:30])
    fc = kalman_forecast(s, np.array([20, 25]), horizon=3, q=q, rr=rr)
    assert len(fc) == 2 and np.all(np.isfinite(fc))


def test_supervised_v2_is_causal_and_has_targets():
    table = build_supervised_v2(_series(200), cpu_lags=[1, 2, 6], rolling_windows=[3, 6],
                                horizons=[1, 3, 6], grid_seconds=300)
    cols = feature_columns([1, 2, 6], [3, 6])
    assert set(["A", "B", "C"]).issubset(cols.keys())
    assert "mem" in cols["B"] and "disk" in cols["C"] and "mem" not in cols["A"]
    assert "y_1" in table and "y_6" in table


def test_split_origins_has_purge_before_test():
    table = build_supervised_v2(_series(300), cpu_lags=[1, 2, 6], rolling_windows=[3, 6],
                                horizons=[1, 3, 6], grid_seconds=300)
    parts = split_origins(len(table), test_fraction=0.2, validation_fraction=0.2, purge_steps=10)
    assert len(parts["purge"]) == 10
    assert parts["train"].max() < parts["test"].min()


def test_windows_shape_and_causality():
    frame = _series(120)
    x, y, origins = build_windows(frame, ["cpu", "mem"], "cpu", lookback=10, horizon=3)
    assert x.shape == (len(origins), 10, 2)
    # última posição da janela é a origem; alvo é 3 passos à frente
    assert x[0, -1, 0] == pytest.approx(frame["cpu"].to_numpy()[origins[0]])
    assert y[0] == pytest.approx(frame["cpu"].to_numpy()[origins[0] + 3])


def test_peak_metrics_flags_underestimation():
    y = np.array([10.0, 20.0, 90.0, 95.0])
    pred = np.array([10.0, 20.0, 70.0, 70.0])  # subestima os picos
    res = peak_metrics(y, pred, percentile=50.0)
    assert res["peak_bias"] < 0
    assert res["n_peaks"] == 2


def test_bootstrap_and_importance():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    pers = y + rng.normal(scale=1.0, size=200)
    model = y + rng.normal(scale=0.4, size=200)
    res = block_bootstrap_skill(y, model, pers, block_size=12, n_boot=300, seed=2)
    assert res["skill_lower"] <= res["skill_point"] <= res["skill_upper"]
    x = rng.normal(size=(150, 2))
    yy = 4 * x[:, 0]
    imp = permutation_importance(lambda mm: 4 * mm[:, 0], x, yy, ["a", "b"], seed=3, n_repeats=4)
    assert imp[0]["feature"] == "a"
