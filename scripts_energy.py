"""Gera a análise de energia a partir das previsões da V2 no horizonte de 30 min.

Usa o melhor preditor do horizonte de 30 min (maior erro, logo a propagação do
erro para energia é informativa). Recalcula as previsões do melhor modelo e
aplica o modelo de potência de Fan com sensibilidade em r.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from energy_prediction.data.load_alibaba import build_or_load_cache
from energy_prediction.evaluation.metrics import mae
from energy_prediction.features.supervised_v2 import build_supervised_v2, feature_columns, split_origins
from energy_prediction.power.model import (
    energy_relative_error,
    it_energy_kwh,
    normalize_utilization,
    server_power,
)
from energy_prediction.visualization.plots import plot_energy_by_r
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config/v2.yaml"


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    series = build_or_load_cache(
        usage_archive=ROOT / cfg["usage_archive"], meta_csv=ROOT / cfg["meta_csv"],
        cache_path=ROOT / cfg["cache_path"], n_machines=int(cfg["n_machines"]),
        grid_seconds=int(cfg["grid_seconds"]), seed=seed,
    )
    sup = build_supervised_v2(series, cpu_lags=list(cfg["cpu_lags"]),
                              rolling_windows=list(cfg["rolling_windows"]),
                              horizons=list(cfg["horizons"]), grid_seconds=int(cfg["grid_seconds"]))
    parts = split_origins(len(sup), test_fraction=float(cfg["test_fraction"]),
                          validation_fraction=float(cfg["validation_fraction"]),
                          purge_steps=int(cfg["purge_steps"]))
    train = sup.iloc[parts["train"]].reset_index(drop=True)
    test = sup.iloc[parts["test"]].reset_index(drop=True)
    cols = feature_columns(list(cfg["cpu_lags"]), list(cfg["rolling_windows"]))["A"]
    for c in cols:
        if train[c].isna().any() or test[c].isna().any():
            fill = float(train[c].mean()); train[c] = train[c].fillna(fill); test[c] = test[c].fillna(fill)

    horizon = 6  # 30 min, onde o erro de previsão é maior
    target = f"y_{horizon}"
    model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=0, tree_method="hist")
    model.fit(train.loc[:, cols].to_numpy(float), train[target].to_numpy(float))
    pred = model.predict(test.loc[:, cols].to_numpy(float))
    y_obs = test[target].to_numpy(float)
    grid = int(cfg["grid_seconds"])
    p_idle, p_max = float(cfg["power_p_idle_watts"]), float(cfg["power_p_max_watts"])

    rows, eo, ep = [], [], []
    for r in cfg["power_r_values"]:
        u_obs = normalize_utilization(y_obs, 100.0)
        u_pred = normalize_utilization(pred, 100.0)
        e_obs = it_energy_kwh(server_power(u_obs, p_idle, p_max, float(r)), grid)
        e_pred = it_energy_kwh(server_power(u_pred, p_idle, p_max, float(r)), grid)
        eo.append(e_obs); ep.append(e_pred)
        rows.append({"r": float(r), "horizon": horizon, "model": "xgboost_A",
                     "mae_cpu": mae(y_obs, pred),
                     "energy_observed_kwh": e_obs, "energy_predicted_kwh": e_pred,
                     "energy_relative_error": energy_relative_error(e_pred, e_obs)})
    energy = pd.DataFrame(rows)
    out = ROOT / "results/v2/tables/energy_h6.csv"
    energy.to_csv(out, index=False)
    plot_energy_by_r(energy["r"].tolist(), eo, ep, ROOT / "results/v2/figures/v2_energy_by_r.png")
    print(energy.to_string(index=False))


if __name__ == "__main__":
    main()
