"""Filtro de Kalman para previsão de nível local em séries de utilização.

Modelo de nível local (random walk mais ruído de observação):

    estado:      x_t = x_{t-1} + w_t,   w_t ~ N(0, q)
    observação:  z_t = x_t + v_t,       v_t ~ N(0, rr)

A previsão h passos à frente de um passeio aleatório é o último nível filtrado.
q e rr são estimados no treino por máxima verossimilhança aproximada numa grade
pequena, o que mantém o modelo determinístico e sem dependência externa.
"""

from __future__ import annotations

import numpy as np


def kalman_filter_level(z: np.ndarray, q: float, rr: float) -> tuple[np.ndarray, float]:
    """Roda o filtro de nível local e devolve o estado filtrado e a verossimilhança."""
    z = np.asarray(z, dtype=float)
    n = len(z)
    x = np.empty(n, dtype=float)
    p = 1.0
    x_prev = z[0]
    p_prev = 1.0
    log_likelihood = 0.0
    for t in range(n):
        # predição
        x_pred = x_prev
        p_pred = p_prev + q
        # inovação
        s = p_pred + rr
        innovation = z[t] - x_pred
        log_likelihood += -0.5 * (np.log(2.0 * np.pi * s) + innovation**2 / s)
        # atualização
        k = p_pred / s
        x[t] = x_pred + k * innovation
        p = (1.0 - k) * p_pred
        x_prev, p_prev = x[t], p
    return x, float(log_likelihood)


def fit_kalman(z_train: np.ndarray, grid: list[float] | None = None) -> tuple[float, float]:
    """Seleciona (q, rr) de maior verossimilhança numa grade log-espaçada."""
    if grid is None:
        grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    best = None
    variance = float(np.var(np.diff(np.asarray(z_train, dtype=float)))) + 1e-9
    for q in grid:
        for rr in grid:
            _, ll = kalman_filter_level(z_train, q * variance, rr * variance)
            if best is None or ll > best[0]:
                best = (ll, q * variance, rr * variance)
    assert best is not None
    return best[1], best[2]


def kalman_forecast(
    series: np.ndarray,
    origin_indices: np.ndarray,
    horizon: int,
    q: float,
    rr: float,
) -> np.ndarray:
    """Previsão h passos à frente: nível filtrado até cada origem (inclusive).

    Para um passeio aleatório, a melhor previsão em qualquer horizonte é o nível
    atual. Usa só observações até a origem, sem olhar o futuro.
    """
    series = np.asarray(series, dtype=float)
    origins = np.asarray(origin_indices, dtype=int)
    forecasts = np.empty(len(origins), dtype=float)
    # Filtra uma vez a série inteira; o estado em t depende só do passado.
    filtered, _ = kalman_filter_level(series, q, rr)
    for position, origin in enumerate(origins):
        forecasts[position] = filtered[origin]
    return forecasts
