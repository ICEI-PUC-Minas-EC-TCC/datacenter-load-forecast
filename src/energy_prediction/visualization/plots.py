"""Figuras gravadas em arquivo, sem interface gráfica."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_gpu_series(frame: pd.DataFrame, destination: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.plot(frame["timestamp"], frame["gpu"], color="#1f4e79", linewidth=1.0)
    axis.set_title("Duty cycle agregado de GPU (resultados preliminares)")
    axis.set_xlabel("timestamp anonimizado")
    axis.set_ylabel("média do duty cycle")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=120)
    plt.close(fig)


def plot_horizon_forecasts(
    timestamps: pd.Series,
    observed: pd.Series,
    forecasts: dict[str, pd.Series],
    destination: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(10, 4))
    axis.plot(timestamps, observed, color="black", linewidth=1.4, label="observado")
    for name, values in forecasts.items():
        axis.plot(timestamps, values, linewidth=1.0, label=name)
    axis.set_title("Horizonte 1, teste: observado e previsto (resultados preliminares)")
    axis.set_xlabel("timestamp anonimizado")
    axis.set_ylabel("duty cycle agregado")
    axis.legend(fontsize=8)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=120)
    plt.close(fig)


def plot_mae_by_model(metrics_df, horizon_labels: dict, destination: Path) -> None:
    """Barras agrupadas de MAE por modelo e horizonte (modelos selecionados)."""
    import numpy as np

    models = list(dict.fromkeys(metrics_df["model"]))
    horizons = sorted(h for h in metrics_df["horizon"].unique() if h >= 0)
    fig, axis = plt.subplots(figsize=(11, 5))
    width = 0.8 / max(len(horizons), 1)
    x = np.arange(len(models))
    for i, h in enumerate(horizons):
        vals = []
        for m in models:
            row = metrics_df[(metrics_df["model"] == m) & (metrics_df["horizon"] == h)]
            vals.append(float(row["mae"].iloc[0]) if len(row) else np.nan)
        axis.bar(x + i * width, vals, width, label=horizon_labels.get(h, f"h={h}"))
    axis.set_xticks(x + width * (len(horizons) - 1) / 2)
    axis.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
    axis.set_ylabel("MAE no teste (pontos percentuais de CPU)")
    axis.set_title("MAE por modelo e horizonte, Alibaba v2018 (frota agregada)")
    axis.legend(title="horizonte", fontsize=8)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=120)
    plt.close(fig)


def plot_skill_ci(bootstrap_df, horizon_labels: dict, destination: Path) -> None:
    """Skill com intervalo de confiança (barras de erro) por modelo, num horizonte."""
    import numpy as np

    fig, axis = plt.subplots(figsize=(9, 5))
    df = bootstrap_df.sort_values("skill_point")
    labels = [f"{r.model}/{r.variant}" for r in df.itertuples()]
    y = np.arange(len(df))
    point = df["skill_point"].to_numpy()
    lower = point - df["skill_lower"].to_numpy()
    upper = df["skill_upper"].to_numpy() - point
    axis.errorbar(point, y, xerr=[lower, upper], fmt="o", color="#1f4e79", capsize=3)
    axis.axvline(0.0, color="#c55a11", linestyle="--", linewidth=1)
    axis.set_yticks(y)
    axis.set_yticklabels(labels, fontsize=8)
    axis.set_xlabel("skill score vs. persistência (IC 95%)")
    axis.set_title("Skill com intervalo por block bootstrap")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=120)
    plt.close(fig)


def plot_series_overview(series_df, destination: Path) -> None:
    """Série agregada de CPU da frota ao longo do tempo."""
    fig, axis = plt.subplots(figsize=(11, 4))
    axis.plot(series_df["timestamp"] / 86400.0, series_df["cpu"], color="#1f4e79", linewidth=0.9)
    axis.set_xlabel("tempo (dias)")
    axis.set_ylabel("CPU média ponderada (%)")
    axis.set_title("Utilização agregada de CPU, Alibaba v2018 (4033 máquinas)")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=120)
    plt.close(fig)


def plot_energy_by_r(r_values, observed_kwh, predicted_kwh, destination: Path) -> None:
    """Barras de energia de TI observada e prevista por valor de r."""
    fig, axis = plt.subplots(figsize=(8, 4.5))
    positions = range(len(r_values))
    width = 0.38
    axis.bar([p - width / 2 for p in positions], observed_kwh, width,
             label="utilização observada", color="#1f4e79")
    axis.bar([p + width / 2 for p in positions], predicted_kwh, width,
             label="utilização prevista", color="#c55a11")
    axis.set_xticks(list(positions))
    axis.set_xticklabels([f"r = {r}" for r in r_values])
    axis.set_ylabel("energia de TI estimada (kWh)")
    axis.set_title("Energia de TI por sensibilidade em r (resultados preliminares)")
    axis.legend(fontsize=8)
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=120)
    plt.close(fig)
