"""Constrói o cache Parquet da série agregada do Alibaba v2018.

Lê os 9 GB de machine_usage em streaming uma única vez e grava a série agregada
na grade de 300 s. Reexecuções dos experimentos leem o Parquet, não os 9 GB.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from energy_prediction.data.load_alibaba import build_or_load_cache

BASE = Path("data/clusterdata-master/cluster-trace-v2018/data")
CACHE = Path("data/processed/alibaba_v2018_fleet_300s.parquet")


def main() -> None:
    n_machines = int(sys.argv[1]) if len(sys.argv) > 1 else 4033
    started = time.perf_counter()
    series = build_or_load_cache(
        usage_archive=BASE / "machine_usage.tar.gz",
        meta_csv=BASE / "machine_meta.csv",
        cache_path=CACHE,
        n_machines=n_machines,
        grid_seconds=300,
        seed=42,
    )
    elapsed = time.perf_counter() - started
    msg = [
        f"cache: {CACHE}",
        f"maquinas: {series.attrs.get('n_machines', 'n/a')}",
        f"pontos na grade: {len(series)}",
        f"periodo (s): {int(series['timestamp'].min())} a {int(series['timestamp'].max())}",
        f"cpu media: {series['cpu'].mean():.2f} | min {series['cpu'].min():.2f} | max {series['cpu'].max():.2f}",
        f"duracao: {elapsed:.1f} s",
    ]
    report = "\n".join(msg)
    Path("cache_build_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
