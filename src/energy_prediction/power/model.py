"""Modelo paramétrico de potência de Fan, Weber e Barroso (2007).

Forma não linear real do artigo original:

    P(u) = P_idle + (P_max - P_idle) * (2u - u^r),  com u em [0, 1].

O parâmetro r é calibrado por família de hardware; aqui entra como análise de
sensibilidade. Este módulo não é aprendizado de máquina: é um modelo
físico/empírico calibrado por dados externos de benchmark (SPECpower), não pelo
Alibaba, que não contém medição elétrica.
"""

from __future__ import annotations

import numpy as np


def normalize_utilization(values: np.ndarray, reference_max: float | None = None) -> np.ndarray:
    """Normaliza a utilização para [0, 1] por min-max com piso em zero.

    O máximo de referência deve vir do treino, para não vazar o teste. Valores
    acima do máximo são truncados em 1; negativos, em 0. A CPU do Alibaba já vem
    em [0, 100], então o padrão é dividir por 100.
    """
    array = np.asarray(values, dtype=float)
    top = float(reference_max) if reference_max is not None else float(array.max())
    if top <= 0.0:
        raise ValueError("Máximo de referência precisa ser positivo para normalizar.")
    return np.clip(array / top, 0.0, 1.0)


def server_power(utilization_unit: np.ndarray, p_idle: float, p_max: float, r: float) -> np.ndarray:
    """Potência do servidor em watts para utilização já em [0, 1]."""
    if p_max < p_idle:
        raise ValueError("P_max não pode ser menor que P_idle.")
    if r <= 0.0:
        raise ValueError("O expoente r precisa ser positivo.")
    u = np.asarray(utilization_unit, dtype=float)
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("A utilização precisa estar em [0, 1] antes de aplicar o modelo.")
    return p_idle + (p_max - p_idle) * (2.0 * u - np.power(u, r))


def it_energy_kwh(power_watts: np.ndarray, step_seconds: float) -> float:
    """Energia de TI em kWh: soma de P*dt convertida de watt-segundo para kWh."""
    if step_seconds <= 0.0:
        raise ValueError("O passo temporal precisa ser positivo.")
    power = np.asarray(power_watts, dtype=float)
    return float(power.sum()) * step_seconds / 3_600_000.0


def energy_relative_error(energy_predicted: float, energy_observed: float) -> float:
    """Erro relativo de energia (E_previsto - E_observado) / E_observado."""
    if energy_observed == 0.0:
        raise ZeroDivisionError("Energia observada é zero; erro relativo indefinido.")
    return (energy_predicted - energy_observed) / energy_observed
