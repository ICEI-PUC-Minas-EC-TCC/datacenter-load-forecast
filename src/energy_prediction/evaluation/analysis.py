"""Importância por permutação e intervalo por block bootstrap do skill score."""

from __future__ import annotations

import numpy as np

from energy_prediction.evaluation.metrics import mae, rmse, skill_score


def permutation_importance(
    predict_fn,
    x_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    seed: int,
    n_repeats: int = 10,
) -> list[dict]:
    """Importância por permutação medida pela piora da MAE no teste."""
    rng = np.random.default_rng(seed)
    base = np.asarray(x_test, dtype=float)
    baseline_mae = mae(y_test, predict_fn(base))
    results = []
    for index, name in enumerate(feature_names):
        deltas = np.empty(n_repeats, dtype=float)
        for repeat in range(n_repeats):
            permuted = base.copy()
            permuted[:, index] = rng.permutation(permuted[:, index])
            deltas[repeat] = mae(y_test, predict_fn(permuted)) - baseline_mae
        results.append(
            {
                "feature": name,
                "importance_mean": float(deltas.mean()),
                "importance_std": float(deltas.std(ddof=0)),
                "baseline_mae": float(baseline_mae),
            }
        )
    results.sort(key=lambda row: row["importance_mean"], reverse=True)
    return results


def block_bootstrap_skill(
    y_true: np.ndarray,
    y_model: np.ndarray,
    y_persistence: np.ndarray,
    block_size: int,
    n_boot: int,
    seed: int,
    lower_percentile: float = 2.5,
    upper_percentile: float = 97.5,
) -> dict:
    """Intervalo do skill score por block bootstrap sobre os resíduos no teste."""
    truth = np.asarray(y_true, dtype=float)
    model = np.asarray(y_model, dtype=float)
    persistence = np.asarray(y_persistence, dtype=float)
    n = len(truth)
    if not (len(model) == len(persistence) == n):
        raise ValueError("As três séries precisam do mesmo comprimento.")
    if block_size < 1 or block_size > n:
        raise ValueError("Tamanho de bloco fora do intervalo válido.")

    point = skill_score(rmse(truth, model), rmse(truth, persistence))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    estimates = np.empty(n_boot, dtype=float)
    for iteration in range(n_boot):
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        index = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        model_rmse = rmse(truth[index], model[index])
        persistence_rmse = rmse(truth[index], persistence[index])
        estimates[iteration] = np.nan if persistence_rmse == 0.0 else 1.0 - (model_rmse / persistence_rmse)
    valid = estimates[~np.isnan(estimates)]
    return {
        "skill_point": float(point),
        "skill_lower": float(np.percentile(valid, lower_percentile)),
        "skill_upper": float(np.percentile(valid, upper_percentile)),
        "block_size": int(block_size),
        "n_boot": int(n_boot),
        "n_valid": int(len(valid)),
    }


def peak_metrics(y_true: np.ndarray, y_pred: np.ndarray, percentile: float = 90.0) -> dict:
    """Métricas focadas em picos: erro nas observações acima de um percentil.

    Avalia a capacidade de antecipar demanda alta, relevante para
    dimensionamento energético com margem de segurança.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    threshold = float(np.percentile(truth, percentile))
    mask = truth >= threshold
    if not mask.any():
        return {"peak_threshold": threshold, "peak_mae": float("nan"), "peak_bias": float("nan"), "n_peaks": 0}
    peak_mae = float(np.mean(np.abs(truth[mask] - pred[mask])))
    peak_bias = float(np.mean(pred[mask] - truth[mask]))  # negativo = subestima o pico
    return {
        "peak_threshold": threshold,
        "peak_mae": peak_mae,
        "peak_bias": peak_bias,
        "n_peaks": int(mask.sum()),
    }
