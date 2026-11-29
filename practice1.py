# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 23:15:45 2026

@author: Семья
"""

import numpy as np


def pendulum_rhs(t: float, state: np.ndarray, gamma: float = 0.25) -> list[float]:
    x1, x2 = state
    return [x2, -np.sin(x1) - gamma * x2]


def init_neural_ode_params(
    seed: int = 42, hidden_dim: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 1.2, size=(hidden_dim, 2))
    b1 = rng.normal(0.0, 0.5, size=(hidden_dim,))
    W2 = rng.normal(0.0, 0.8, size=(2, hidden_dim))
    return W1, b1, W2


def neural_ode_rhs(
    t: float,
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
) -> np.ndarray:
    return W2 @ np.tanh(W1 @ x + b1)


def blowup_rhs(t: float, x: np.ndarray) -> np.ndarray:
    return x**2


def blowup_exact(t: np.ndarray, x0: float = 1.0) -> np.ndarray:
    return 1.0 / (1.0 / x0 - t)


def nonunique_rhs(t: float, x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.abs(x))


def nonunique_exact_family(t: np.ndarray, T_delay: float = 0.0) -> np.ndarray:
    return 0.25 * np.maximum(0.0, t - T_delay) ** 2


def logistic_exact(t: np.ndarray | float, x0: float, r: float = 1.5, K: float = 10.0):
    return K / (1.0 + ((K - x0) / x0) * np.exp(-r * t))


def logistic_exact_sensitivity(
    t: np.ndarray | float, x0: float, r: float = 1.5, K: float = 10.0
):
    exp_term = np.exp(-r * t)
    denom = x0 + (K - x0) * exp_term
    return (K**2 * exp_term) / (denom**2)


def logistic_with_variations_rhs(
    t: float, state: np.ndarray, r: float = 1.5, K: float = 10.0
) -> list[float]:
    x, J = state
    dx_dt = r * x * (1.0 - x / K)
    dJ_dt = r * (1.0 - 2.0 * x / K) * J
    return [dx_dt, dJ_dt]
