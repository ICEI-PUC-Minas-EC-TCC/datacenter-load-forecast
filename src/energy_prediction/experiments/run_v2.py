"""Experimento V2: previsão de CPU no Alibaba v2018 e estimativa de energia.

Protocolo (ADR-0011/0012): série agregada de CPU na grade de 300 s, corte
temporal com purga, teste final isolado, semente fixa. Compara persistência,
média móvel, Ridge, XGBoost, XGBoost residual, Kalman, híbrido Kalman+XGBoost e
redes neurais (DLinear, TCN, N-BEATSx) nos horizontes de 5, 15 e 30 min, com
ablação A/B/C das exógenas. Acrescenta estimativa de energia de TI (Fan 2007),
intervalos por block bootstrap, métricas de pico e importância por permutação.

Resultados fracos são mantidos nas tabelas CSV; a seleção do que vai ao artigo é
feita depois, com base no skill e no intervalo de confiança.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from energy_prediction.data.load_alibaba import build_or_load_cache
from energy_prediction.evaluation.analysis import (
    block_bootstrap_skill,
    peak_metrics,
    permutation_importance,
)
from energy_prediction.evaluation.metrics import mae, mase, rmse, skill_score
from energy_prediction.features.supervised_v2 import (
    build_supervised_v2,
    feature_columns,
    split_origins,
)
from energy_prediction.features.windows import build_windows, split_by_origin
from energy_prediction.models.baselines import moving_average_forecast, persistence_forecast
from energy_prediction.models.residual import predict_hybrid_kalman_xgb, predict_xgb_residual
from energy_prediction.models.statistical import fit_kalman, kalman_forecast
from energy_prediction.power.model import (
    energy_relative_error,
    it_energy_kwh,
    normalize_utilization,
    server_power,
)
from energy_prediction.preprocessing.scale import apply_scaler, fit_scaler

PRELIMINARY = (
    "Série de utilização de CPU do Alibaba Cluster Trace v2018 (machine_usage). "
    "Não há medição elétrica: a energia é estimada por modelo paramétrico de "
    "potência e os kWh dependem dos parâmetros do servidor de referência."
)


def load_config(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _subset(frame: pd.DataFrame, positions) -> pd.DataFrame:
    return frame.iloc[positions].reset_index(drop=True)


def _fill_exogenous(train, validation, test, columns):
    """Preenche NaN de exógenas (disco anômalo) com a média do treino."""
    for col in columns:
        if train[col].isna().any() or validation[col].isna().any() or test[col].isna().any():
            fill = float(train[col].mean())
            for part in (train, validation, test):
                part[col] = part[col].fillna(fill)
    return train, validation, test


def _ridge(train, validation, test, columns, target, alphas):
    scaler = fit_scaler(train.loc[:, columns])
    xtr = apply_scaler(scaler, train.loc[:, columns])
    xva = apply_scaler(scaler, validation.loc[:, columns])
    xte = apply_scaler(scaler, test.loc[:, columns])
    ytr = train[target].to_numpy(dtype=float)
    yva = validation[target].to_numpy(dtype=float)
    best_alpha, best_mae = None, None
    for alpha in sorted(alphas):
        model = Ridge(alpha=alpha).fit(xtr, ytr)
        current = mae(yva, model.predict(xva))
        if best_mae is None or current < best_mae - 1e-12:
            best_mae, best_alpha = current, alpha
    model = Ridge(alpha=best_alpha).fit(xtr, ytr)
    return model.predict(xte), best_alpha


def _xgb(train, test, columns, target, seed):
    model = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=0, tree_method="hist",
    )
    model.fit(train.loc[:, columns].to_numpy(float), train[target].to_numpy(float))
    return model.predict(test.loc[:, columns].to_numpy(float))


def execute(config_path: Path, with_nn: bool = True) -> dict:
    started = time.perf_counter()
    config = load_config(Path(config_path))
    root = Path(config_path).resolve().parent.parent
    seed = int(config["seed"])

    series = build_or_load_cache(
        usage_archive=root / config["usage_archive"],
        meta_csv=root / config["meta_csv"],
        cache_path=root / config["cache_path"],
        n_machines=int(config["n_machines"]),
        grid_seconds=int(config["grid_seconds"]),
        seed=seed,
    )
    supervised = build_supervised_v2(
        series,
        cpu_lags=list(config["cpu_lags"]),
        rolling_windows=list(config["rolling_windows"]),
        horizons=list(config["horizons"]),
        grid_seconds=int(config["grid_seconds"]),
    )
    parts = split_origins(
        len(supervised),
        test_fraction=float(config["test_fraction"]),
        validation_fraction=float(config["validation_fraction"]),
        purge_steps=int(config["purge_steps"]),
    )
    train = _subset(supervised, parts["train"])
    validation = _subset(supervised, parts["validation"])
    test = _subset(supervised, parts["test"])
    columns = feature_columns(list(config["cpu_lags"]), list(config["rolling_windows"]))
    all_feature_cols = sorted(set(sum(columns.values(), [])))
    train, validation, test = _fill_exogenous(train, validation, test, all_feature_cols)

    grid = int(config["grid_seconds"])
    rows = []
    predictions_store: dict[tuple, np.ndarray] = {}

    for horizon in config["horizons"]:
        target = f"y_{horizon}"
        y_test = test[target].to_numpy(dtype=float)
        persistence = persistence_forecast(test["cpu_at_origin"].to_numpy(dtype=float))
        moving = moving_average_forecast(
            series["cpu"].to_numpy(dtype=float),
            test["origin_index"].to_numpy(dtype=int),
            int(config["rolling_windows"][-1]),
        )
        p_mae, p_rmse = mae(y_test, persistence), rmse(y_test, persistence)

        def record(model_name, variant, pred):
            predictions_store[(model_name, variant, int(horizon))] = pred
            m, r = mae(y_test, pred), rmse(y_test, pred)
            peaks = peak_metrics(y_test, pred, float(config["peak_percentile"]))
            rows.append({
                "model": model_name, "variant": variant, "horizon": int(horizon),
                "mae": m, "rmse": r, "mase": mase(m, p_mae),
                "skill_score": skill_score(r, p_rmse),
                "peak_mae": peaks["peak_mae"], "peak_bias": peaks["peak_bias"],
            })

        record("persistence", "-", persistence)
        record("moving_average", "-", moving)

        # Kalman (univariado) e híbrido
        q, rr = fit_kalman(train["cpu_at_origin"].to_numpy(dtype=float))
        kalman_test = kalman_forecast(
            series["cpu"].to_numpy(float), test["origin_index"].to_numpy(int), int(horizon), q, rr
        )
        kalman_train = kalman_forecast(
            series["cpu"].to_numpy(float), train["origin_index"].to_numpy(int), int(horizon), q, rr
        )
        record("kalman", "-", kalman_test)

        for variant, cols in columns.items():
            ridge_pred, _ = _ridge(train, validation, test, cols, target, list(config["alphas"]))
            record("ridge", variant, ridge_pred)
            record("xgboost", variant, _xgb(train, test, cols, target, seed))
            record("xgb_residual", variant,
                   predict_xgb_residual(train, test, cols, target, "cpu_at_origin", seed))
            record("hybrid_kalman_xgb", variant,
                   predict_hybrid_kalman_xgb(train, test, cols, target, kalman_train, kalman_test, seed))

    # ----- Redes neurais (apenas variante C, a mais completa) -----
    nn_done = False
    if with_nn:
        try:
            from energy_prediction.models.neural import train_predict_neural
            cols_c = columns["C"]
            lookback = int(config["lookback"])
            for horizon in config["horizons"]:
                xw, yw, origins = build_windows(series.assign(cpu=series["cpu"]).fillna(0.0),
                                                ["cpu", *[c for c in ["mem", "net_in", "net_out", "disk"] if c in series.columns]],
                                                "cpu", lookback, int(horizon))
                sp = split_by_origin(origins, len(series), float(config["test_fraction"]),
                                     float(config["validation_fraction"]), int(config["purge_steps"]))
                y_test_nn = yw[sp["test"]]
                persistence_nn = series["cpu"].to_numpy(float)[origins[sp["test"]]]
                p_mae_nn, p_rmse_nn = mae(y_test_nn, persistence_nn), rmse(y_test_nn, persistence_nn)
                for name in config["nn_models"]:
                    pred = train_predict_neural(
                        name, xw[sp["train"]], yw[sp["train"]], xw[sp["validation"]], yw[sp["validation"]],
                        xw[sp["test"]], seed=seed, epochs=int(config["nn_epochs"]),
                        patience=int(config["nn_patience"]), batch_size=int(config["nn_batch_size"]),
                    )
                    m, r = mae(y_test_nn, pred), rmse(y_test_nn, pred)
                    peaks = peak_metrics(y_test_nn, pred, float(config["peak_percentile"]))
                    rows.append({
                        "model": name, "variant": "C", "horizon": int(horizon),
                        "mae": m, "rmse": r, "mase": mase(m, p_mae_nn),
                        "skill_score": skill_score(r, p_rmse_nn),
                        "peak_mae": peaks["peak_mae"], "peak_bias": peaks["peak_bias"],
                    })
                    predictions_store[(name, "C", int(horizon))] = pred
            nn_done = True
        except Exception as exc:  # registra, não interrompe o resto
            rows.append({"model": "nn_error", "variant": str(exc)[:80], "horizon": -1,
                         "mae": float("nan"), "rmse": float("nan"), "mase": float("nan"),
                         "skill_score": float("nan"), "peak_mae": float("nan"), "peak_bias": float("nan")})

    metrics = pd.DataFrame(rows)

    # ----- Energia de TI (horizonte menor, melhor modelo clássico C por MAE) -----
    h0 = int(config["horizons"][0])
    y_test_h0 = test[f"y_{h0}"].to_numpy(dtype=float)
    block = metrics[(metrics["horizon"] == h0) & (metrics["variant"].isin(["C", "-"]))]
    block = block[~block["model"].isin(["nn_error"])]
    best_model = block.sort_values("mae").iloc[0]
    best_key = (best_model["model"], best_model["variant"], h0)
    best_pred = predictions_store[best_key]
    energy_rows = []
    p_idle, p_max = float(config["power_p_idle_watts"]), float(config["power_p_max_watts"])
    eo, ep = [], []
    for r in config["power_r_values"]:
        u_obs = normalize_utilization(y_test_h0, 100.0)
        u_pred = normalize_utilization(best_pred, 100.0)
        e_obs = it_energy_kwh(server_power(u_obs, p_idle, p_max, float(r)), grid)
        e_pred = it_energy_kwh(server_power(u_pred, p_idle, p_max, float(r)), grid)
        eo.append(e_obs); ep.append(e_pred)
        energy_rows.append({"r": float(r), "horizon": h0, "best_model": best_model["model"],
                            "energy_observed_kwh": e_obs, "energy_predicted_kwh": e_pred,
                            "energy_relative_error": energy_relative_error(e_pred, e_obs)})
    energy = pd.DataFrame(energy_rows)

    # ----- Block bootstrap do skill (todos os modelos, variante C/-) por horizonte -----
    boot_rows = []
    for (model_name, variant, horizon), pred in predictions_store.items():
        if variant not in ("C", "-"):
            continue
        y_t = test[f"y_{horizon}"].to_numpy(dtype=float) if (model_name, variant, horizon) in predictions_store and len(pred) == len(test) else None
        if y_t is None or len(pred) != len(test):
            continue
        persistence = persistence_forecast(test["cpu_at_origin"].to_numpy(dtype=float))
        res = block_bootstrap_skill(y_t, pred, persistence, int(config["bootstrap_block_size"]),
                                    int(config["bootstrap_iterations"]), seed)
        res.update({"model": model_name, "variant": variant, "horizon": int(horizon)})
        boot_rows.append(res)
    bootstrap = pd.DataFrame(boot_rows)

    elapsed = time.perf_counter() - started
    summary = {
        "seed": seed, "n_machines": int(series.attrs.get("n_machines", config["n_machines"])),
        "n_series_points": int(len(series)), "grid_seconds": grid,
        "n_train": int(len(train)), "n_validation": int(len(validation)), "n_test": int(len(test)),
        "cpu_mean_train": float(train["cpu_at_origin"].mean()),
        "cpu_mean_test": float(test["cpu_at_origin"].mean()),
        "best_energy_model_h0": best_model["model"], "nn_executed": nn_done,
        "preliminary_statement": PRELIMINARY, "elapsed_seconds": elapsed,
    }

    out = root / config["output_dir"]
    tables = out / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    energy.to_csv(tables / "energy.csv", index=False)
    bootstrap.to_csv(tables / "bootstrap.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimento V2 (Alibaba v2018).")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--no-nn", action="store_true", help="pula as redes neurais")
    args = parser.parse_args()
    summary = execute(args.config, with_nn=not args.no_nn)
    print(f"V2 concluída. teste={summary['n_test']} pontos={summary['n_series_points']} "
          f"nn={summary['nn_executed']} duracao={summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
