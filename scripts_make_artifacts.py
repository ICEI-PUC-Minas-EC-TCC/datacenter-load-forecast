"""Gera figuras e tabelas selecionadas da V2 para o artigo.

Critério de seleção (limite de 25 páginas): no artigo entram os modelos
representativos de cada família, não todas as 30+ linhas. As tabelas CSV
completas ficam em results/v2 para consulta.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energy_prediction.visualization.plots import (
    plot_mae_by_model,
    plot_series_overview,
    plot_skill_ci,
)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results/v2"
FIG = RES / "figures"
TAB = RES / "tables"
HLAB = {1: "5 min", 3: "15 min", 6: "30 min"}

# modelos representativos de cada família para o artigo
SELECTED = ["persistence", "kalman", "ridge", "xgboost", "hybrid_kalman_xgb", "dlinear", "tcn", "nbeatsx"]


def main() -> None:
    metrics = pd.read_csv(RES / "metrics.csv")
    series = pd.read_parquet(ROOT / "data/processed/alibaba_v2018_fleet_300s.parquet")
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    # Para cada modelo, escolhe a melhor variante por MAE média entre horizontes
    best_variant = {}
    for model in SELECTED:
        block = metrics[(metrics["model"] == model) & (metrics["horizon"] >= 0)]
        if block.empty:
            continue
        mean_mae = block.groupby("variant")["mae"].mean()
        best_variant[model] = mean_mae.idxmin()

    chosen_rows = []
    for model, variant in best_variant.items():
        sub = metrics[(metrics["model"] == model) & (metrics["variant"] == variant)]
        chosen_rows.append(sub)
    chosen = pd.concat(chosen_rows, ignore_index=True)

    plot_series_overview(series, FIG / "v2_cpu_series.png")
    plot_mae_by_model(chosen, HLAB, FIG / "v2_mae_by_model.png")

    boot = pd.read_csv(TAB / "bootstrap.csv")
    boot_h6 = boot[boot["horizon"] == 6]
    boot_h6 = boot_h6[boot_h6["model"].isin(SELECTED)]
    if not boot_h6.empty:
        plot_skill_ci(boot_h6, HLAB, FIG / "v2_skill_ci_h6.png")

    # Tabela LaTeX de MAE por modelo x horizonte (pt-BR, vírgula decimal)
    def fmt(v):
        return f"{v:.3f}".replace(".", ",")

    pivot = chosen.pivot_table(index=["model", "variant"], columns="horizon", values="mae")
    pivot = pivot.reindex([(m, best_variant[m]) for m in SELECTED if m in best_variant])
    skill = chosen.pivot_table(index=["model", "variant"], columns="horizon", values="skill_score")
    skill = skill.reindex(pivot.index)

    lines_mae = []
    for (model, variant), row in pivot.iterrows():
        label = model if variant == "-" else f"{model} ({variant})"
        lines_mae.append(f"{label} & {fmt(row[1])} & {fmt(row[3])} & {fmt(row[6])} \\\\")
    (TAB / "mae_latex.txt").write_text("\n\\hline\n".join(lines_mae), encoding="utf-8")

    lines_skill = []
    for (model, variant), row in skill.iterrows():
        label = model if variant == "-" else f"{model} ({variant})"
        lines_skill.append(f"{label} & {fmt(row[1])} & {fmt(row[3])} & {fmt(row[6])} \\\\")
    (TAB / "skill_latex.txt").write_text("\n\\hline\n".join(lines_skill), encoding="utf-8")

    print("figuras e tabelas geradas em", RES)
    print("modelos/variantes escolhidos:", best_variant)


if __name__ == "__main__":
    main()
