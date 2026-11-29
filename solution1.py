# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 23:29:29 2026

@author: Семья
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from practice1 import (
    pendulum_rhs,
    init_neural_ode_params,
    neural_ode_rhs,
    blowup_rhs,
    blowup_exact,
    nonunique_rhs,
    nonunique_exact_family,
    logistic_exact,
    logistic_exact_sensitivity,
    logistic_with_variations_rhs,
)


def run_task_4_1() -> None:
    gamma = 0.25
    x1_vals = np.linspace(-2.0 * np.pi, 2.0 * np.pi, 28)
    x2_vals = np.linspace(-3.0, 3.0, 22)
    X1, X2 = np.meshgrid(x1_vals, x2_vals)
    U = X2
    V = -np.sin(X1) - gamma * X2
    norms = np.hypot(U, V)
    norms[norms == 0.0] = 1.0
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.quiver(
        X1,
        X2,
        U / norms,
        V / norms,
        color="steelblue",
        alpha=0.55,
        label="Векторное поле",
    )
    ax.streamplot(X1, X2, U, V, color="lightgray", density=1.2, linewidth=0.8)
    t_eval = np.linspace(0.0, 20.0, 600)
    trajectories = [
        ([0.5, 0.0], "crimson", "Колебания: [0.5, 0.0]"),
        ([-5.5, 2.7], "teal", "Проворот через барьер: [-5.5, 2.7]"),
    ]
    for y0, color, label in trajectories:
        sol = solve_ivp(
            pendulum_rhs,
            t_span=(0.0, 20.0),
            y0=y0,
            args=(gamma,),
            t_eval=t_eval,
        )
        ax.plot(sol.y[0], sol.y[1], color=color, linewidth=2.2, label=label)
        ax.scatter([y0[0]], [y0[1]], color=color, s=45, zorder=5)
    ax.set_title(
        f"Задание 4.1: Фазовый портрет нелинейного маятника ($\\gamma = {gamma}$)"
    )
    ax.set_xlabel("$x_1 = \\theta$")
    ax.set_ylabel("$x_2 = \\dot{\\theta}$")
    ax.set_xlim(-2.0 * np.pi, 2.0 * np.pi)
    ax.set_ylim(-3.0, 3.0)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_task_4_2() -> None:
    W1, b1, W2 = init_neural_ode_params(seed=42, hidden_dim=8)
    num_points = 80
    angles = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    circle_init = np.column_stack([np.cos(angles), np.sin(angles)])
    eval_times = [0.0, 1.0, 2.0, 3.0]
    snapshots = {t: np.zeros_like(circle_init) for t in eval_times}
    for idx, x0 in enumerate(circle_init):
        sol = solve_ivp(
            neural_ode_rhs,
            t_span=(0.0, 3.0),
            y0=x0,
            args=(W1, b1, W2),
            t_eval=eval_times,
        )
        for t_idx, t_val in enumerate(eval_times):
            snapshots[t_val][idx] = sol.y[:, t_idx]
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ["black", "royalblue", "darkorange", "crimson"]
    for t_val, color in zip(eval_times, colors):
        pts = snapshots[t_val]
        closed_pts = np.vstack([pts, pts[0]])
        ax.plot(
            closed_pts[:, 0],
            closed_pts[:, 1],
            color=color,
            linewidth=2.0,
            label=f"$t = {t_val:.0f}$",
        )
    ax.set_title("Задание 4.2: Деформация контура потоком Neural ODE")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.axis("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_task_5_1() -> None:
    sol = solve_ivp(blowup_rhs, t_span=(0.0, 2.0), y0=[1.0])
    print("=== Задание 5.1: Взрыв dx/dt = x^2 ===")
    print(f"sol.status : {sol.status}")
    print(f"sol.message: {sol.message}")
    print(f"sol.t[-1]  : {sol.t[-1]:.12f}")
    print(f"sol.y[0,-1]: {sol.y[0, -1]:.4e}")
    print(f"sol.nfev   : {sol.nfev}\n")
    t_valid = sol.t[:-1]
    x_exact = blowup_exact(t_valid, x0=1.0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_valid, x_exact, "k--", linewidth=2.0, label="Точное решение $1/(1-t)$")
    ax.plot(sol.t, sol.y[0], "ro-", markersize=3, linewidth=1.2, label="Солвер RK45")
    ax.axvline(1.0, color="gray", linestyle=":", label="Асимптота $t = 1$")
    ax.set_ylim(0.0, 120.0)
    ax.set_title("Задание 5.1: Взрыв решения и аварийная остановка solve_ivp")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x(t)$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_task_5_2() -> None:
    t_eval = np.linspace(0.0, 2.5, 300)
    sol_zero = solve_ivp(nonunique_rhs, t_span=(0.0, 2.5), y0=[0.0], t_eval=t_eval)
    sol_pert = solve_ivp(nonunique_rhs, t_span=(0.0, 2.5), y0=[1e-14], t_eval=t_eval)
    fig, ax = plt.subplots(figsize=(8, 4))
    for T_delay in [0.0, 0.5, 1.0, 1.5]:
        ax.plot(
            t_eval,
            nonunique_exact_family(t_eval, T_delay=T_delay),
            linestyle="--",
            alpha=0.65,
            label=f"Точное $x_{{T={T_delay}}}(t)$",
        )
    ax.plot(
        sol_zero.t, sol_zero.y[0], color="black", linewidth=2.2, label="RK45: $x_0 = 0$"
    )
    ax.plot(
        sol_pert.t,
        sol_pert.y[0],
        color="crimson",
        linestyle=":",
        linewidth=2.5,
        label="RK45: $x_0 = 10^{-14}$",
    )
    ax.set_title("Задание 5.2: Нарушение единственности $\\dot{x} = \\sqrt{|x|}$")
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x(t)$")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_task_5_3() -> None:
    r = 1.5
    K = 10.0
    x0 = 1.0
    T = 3.0
    eps = 1e-7
    sol_var = solve_ivp(
        logistic_with_variations_rhs,
        t_span=(0.0, T),
        y0=[x0, 1.0],
        args=(r, K),
        rtol=1e-11,
        atol=1e-13,
    )
    x_num = sol_var.y[0, -1]
    J_num = sol_var.y[1, -1]
    x_true = logistic_exact(T, x0=x0, r=r, K=K)
    J_true = logistic_exact_sensitivity(T, x0=x0, r=r, K=K)
    x_plus = logistic_exact(T, x0=x0 + eps, r=r, K=K)
    J_fd = (x_plus - x_true) / eps
    print("=== Задание 5.3: Уравнение в вариациях ===")
    print(f"x(T) численное           : {x_num:.10f}")
    print(f"x(T) точное              : {x_true:.10f}")
    print(f"J(T) уравнение вариаций  : {J_num:.10f}")
    print(f"J(T) точная производная  : {J_true:.10f}")
    print(f"J(T) конечная разность   : {J_fd:.10f}")
    print(f"Абсолютная ошибка J(T)   : {abs(J_num - J_true):.2e}\n")
