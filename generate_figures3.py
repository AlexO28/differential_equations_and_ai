import os
import numpy as np
import matplotlib.pyplot as plt

OUT_DIR = "figures3"
os.makedirs(OUT_DIR, exist_ok=True)

ITMO_BLUE = "#1946BA"
ITMO_DARK = "#141E37"
ACCENT_RED = "#E63946"
ACCENT_TEAL = "#2A9D8F"
ACCENT_AMBER = "#E9A825"
GRID_COLOR = "#DCE2EE"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": ITMO_DARK,
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)


def damped_pendulum_rhs(y):
    return np.array([y[1], -np.sin(y[0]) - 0.35 * y[1]])


def rk4_step_autonomous(rhs, y, dt):
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * dt * k1)
    k3 = rhs(y + 0.5 * dt * k2)
    k4 = rhs(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def linear_nonautonomous_rhs(t, x):
    return -x + np.sin(t)


def linear_nonautonomous_exact(t):
    return 1.5 * np.exp(-t) + 0.5 * (np.sin(t) - np.cos(t))


def harmonic_oscillator_rhs(y):
    return np.array([y[1], -y[0]])


def make_fig1_title():
    fig, ax = plt.subplots(figsize=(9, 2.7), dpi=300)

    x1 = np.linspace(-2.4, 2.4, 26)
    x2 = np.linspace(-1.6, 1.6, 16)
    X1, X2 = np.meshgrid(x1, x2)
    U = X2
    V = -np.sin(X1) - 0.35 * X2
    norm = np.hypot(U, V) + 1e-9
    ax.quiver(
        X1, X2, U / norm, V / norm, color="#B8C4DC", alpha=0.75, scale=32, width=0.0025
    )

    y = np.array([-2.1, 1.15])
    dt_fine = 0.01
    traj_exact = [y.copy()]
    for _ in range(950):
        y = rk4_step_autonomous(damped_pendulum_rhs, y, dt_fine)
        traj_exact.append(y.copy())
    traj_exact = np.array(traj_exact)

    y_eu = np.array([-2.1, 1.15])
    dt_coarse = 0.42
    traj_eu = [y_eu.copy()]
    for _ in range(22):
        y_eu = y_eu + dt_coarse * damped_pendulum_rhs(y_eu)
        traj_eu.append(y_eu.copy())
    traj_eu = np.array(traj_eu)

    y_rk = np.array([-2.1, 1.15])
    traj_rk = [y_rk.copy()]
    for _ in range(22):
        y_rk = rk4_step_autonomous(damped_pendulum_rhs, y_rk, dt_coarse)
        traj_rk.append(y_rk.copy())
    traj_rk = np.array(traj_rk)

    ax.plot(
        traj_exact[:, 0],
        traj_exact[:, 1],
        color=ITMO_DARK,
        lw=2.2,
        label="Точный поток $\\Phi_t$",
    )
    ax.plot(
        traj_eu[:, 0],
        traj_eu[:, 1],
        "--o",
        color=ACCENT_RED,
        lw=1.6,
        ms=4.5,
        label="Явный Эйлер ($h=0.42$)",
    )
    ax.plot(
        traj_rk[:, 0],
        traj_rk[:, 1],
        "s",
        color=ACCENT_TEAL,
        ms=5.5,
        label="RK4 ($h=0.42$)",
    )

    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.55, 1.55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9
    )
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT_DIR, "fig1_title.png"), dpi=300)
    plt.close(fig)


def make_fig2_euler_geometry():
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=300)

    lam = 0.85
    t_fine = np.linspace(0, 2.1, 300)
    x_exact = np.exp(lam * t_fine)

    h = 0.65
    t_nodes = np.array([0.0, h, 2 * h, 3 * h])
    x_euler = [1.0]
    for _ in range(3):
        x_euler.append(x_euler[-1] + h * lam * x_euler[-1])
    x_euler = np.array(x_euler)

    ax.plot(t_fine, x_exact, color=ITMO_DARK, lw=2.5, label="Точное решение $x(t)$")
    ax.plot(
        t_nodes,
        x_euler,
        "-o",
        color=ACCENT_RED,
        lw=2.2,
        ms=7,
        label="Ломаная Эйлера ($x_{k+1} = x_k + h f_k$)",
    )

    for k in range(3):
        t_seg = np.linspace(t_nodes[k], t_nodes[k] + 0.82 * h, 20)
        slope = lam * x_euler[k]
        ax.plot(
            t_seg,
            x_euler[k] + slope * (t_seg - t_nodes[k]),
            ":",
            color=ITMO_BLUE,
            lw=1.4,
        )

    t_end = t_nodes[-1]
    x_end_exact = np.exp(lam * t_end)
    ax.vlines(
        t_end, x_euler[-1], x_end_exact, color=ACCENT_TEAL, lw=2.2, linestyles="-"
    )
    ax.annotate(
        "Глобальная ошибка\n$E_N = |x(t_N) - x_N|$",
        xy=(t_end, 0.5 * (x_euler[-1] + x_end_exact)),
        xytext=(t_end - 0.82, x_end_exact - 0.55),
        arrowprops=dict(arrowstyle="->", color=ACCENT_TEAL, lw=1.5),
        fontsize=9.5,
        color=ITMO_DARK,
        fontweight="bold",
    )

    for k, (tk, xk) in enumerate(zip(t_nodes, x_euler)):
        ax.annotate(
            f"$x_{k}$",
            (tk, xk),
            xytext=(4, -14),
            textcoords="offset points",
            fontsize=10,
            color=ACCENT_RED,
            fontweight="bold",
        )

    ax.set_xlabel("Время $t$")
    ax.set_ylabel("Состояние $x(t)$")
    ax.set_title(
        "Геометрия явного метода Эйлера (шаг по касательной)",
        fontsize=11,
        fontweight="bold",
        color=ITMO_DARK,
    )
    ax.set_xlim(-0.08, 2.15)
    ax.set_ylim(0.7, 6.2)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_euler_geometry.png"), dpi=300)
    plt.close(fig)


def make_fig3_convergence_loglog():
    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=300)

    T = 2.0
    x_true = linear_nonautonomous_exact(T)
    Ns = np.unique(np.logspace(1, 5.2, 32).astype(int))
    hs = T / Ns

    err_euler, err_heun, err_rk4 = [], [], []
    for N in Ns:
        h = T / N
        t = 0.0
        xe = xh = xr = 1.0
        for _ in range(N):
            xe = xe + h * linear_nonautonomous_rhs(t, xe)

            k1 = linear_nonautonomous_rhs(t, xh)
            k2 = linear_nonautonomous_rhs(t + h, xh + h * k1)
            xh = xh + 0.5 * h * (k1 + k2)

            r1 = linear_nonautonomous_rhs(t, xr)
            r2 = linear_nonautonomous_rhs(t + 0.5 * h, xr + 0.5 * h * r1)
            r3 = linear_nonautonomous_rhs(t + 0.5 * h, xr + 0.5 * h * r2)
            r4 = linear_nonautonomous_rhs(t + h, xr + h * r3)
            xr = xr + (h / 6.0) * (r1 + 2.0 * r2 + 2.0 * r3 + r4)
            t += h

        err_euler.append(abs(xe - x_true))
        err_heun.append(abs(xh - x_true))
        err_rk4.append(abs(xr - x_true))

    ax.loglog(
        hs,
        err_euler,
        "o-",
        color=ACCENT_RED,
        lw=2.0,
        ms=4.5,
        label="Явный Эйлер ($p = 1$, наклон $1$)",
    )
    ax.loglog(
        hs,
        err_heun,
        "s-",
        color=ITMO_BLUE,
        lw=2.0,
        ms=4.5,
        label="Метод Хойна ($p = 2$, наклон $2$)",
    )
    ax.loglog(
        hs,
        err_rk4,
        "^-",
        color=ACCENT_TEAL,
        lw=2.0,
        ms=5.0,
        label="Классический RK4 ($p = 4$, наклон $4$)",
    )

    ax.axvspan(1e-5, 1.5e-4, color=ACCENT_AMBER, alpha=0.18)
    ax.annotate(
        "Ошибки округления\nfloat64 ($\\sim \\varepsilon_{mach}/h$)",
        xy=(3e-5, 2e-14),
        xytext=(2.2e-4, 1.5e-15),
        arrowprops=dict(arrowstyle="->", color=ITMO_DARK, lw=1.3),
        fontsize=8.8,
        color=ITMO_DARK,
        fontweight="bold",
    )

    ax.set_xlabel("Шаг сетки $h$ (лог. шкала)")
    ax.set_ylabel("Глобальная ошибка $E_N = |x(T) - x_N|$")
    ax.set_title(
        "Экспериментальный порядок точности солверов",
        fontsize=11,
        fontweight="bold",
        color=ITMO_DARK,
    )
    ax.set_ylim(1e-16, 1e0)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_convergence_loglog.png"), dpi=300)
    plt.close(fig)


def make_fig4_stability_regions():
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=300)

    x = np.linspace(-4.2, 2.6, 500)
    y = np.linspace(-3.4, 3.4, 500)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y

    R_euler = np.abs(1 + Z)
    R_rk2 = np.abs(1 + Z + 0.5 * Z**2)
    R_rk4 = np.abs(1 + Z + 0.5 * Z**2 + (Z**3) / 6.0 + (Z**4) / 24.0)
    R_imp = np.abs(1.0 / (1.0 - Z))

    ax.contourf(X, Y, R_imp, levels=[0, 1.0], colors=["#D8F3EE"], alpha=0.55)
    ax.contourf(X, Y, R_rk4, levels=[0, 1.0], colors=[ITMO_BLUE], alpha=0.20)
    ax.contourf(X, Y, R_rk2, levels=[0, 1.0], colors=[ACCENT_AMBER], alpha=0.28)
    ax.contourf(X, Y, R_euler, levels=[0, 1.0], colors=[ACCENT_RED], alpha=0.32)

    ax.contour(
        X, Y, R_imp, levels=[1.0], colors=[ACCENT_TEAL], linewidths=2.0, linestyles="--"
    )
    ax.contour(X, Y, R_rk4, levels=[1.0], colors=[ITMO_BLUE], linewidths=2.2)
    ax.contour(X, Y, R_rk2, levels=[1.0], colors=[ACCENT_AMBER], linewidths=2.0)
    ax.contour(X, Y, R_euler, levels=[1.0], colors=[ACCENT_RED], linewidths=2.2)

    ax.axhline(0, color=ITMO_DARK, lw=1.0)
    ax.axvline(0, color=ITMO_DARK, lw=1.2)

    proxies = [
        plt.Line2D(
            [0], [0], color=ACCENT_RED, lw=2.2, label="Явный Эйлер ($|1+z| \\leq 1$)"
        ),
        plt.Line2D([0], [0], color=ACCENT_AMBER, lw=2.0, label="RK2 / Метод Хойна"),
        plt.Line2D([0], [0], color=ITMO_BLUE, lw=2.2, label="Классический RK4"),
        plt.Line2D(
            [0],
            [0],
            color=ACCENT_TEAL,
            lw=2.0,
            ls="--",
            label="Неявный Эйлер (A-устойчив)",
        ),
    ]
    ax.legend(
        handles=proxies, loc="upper left", frameon=True, facecolor="white", fontsize=8.5
    )
    ax.set_xlabel("$\\operatorname{Re}(z) = \\operatorname{Re}(\\lambda) h$")
    ax.set_ylabel("$\\operatorname{Im}(z) = \\operatorname{Im}(\\lambda) h$")
    ax.set_title(
        "Области абсолютной устойчивости $|R(z)| \\leq 1$",
        fontsize=11,
        fontweight="bold",
        color=ITMO_DARK,
    )
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_stability_regions.png"), dpi=300)
    plt.close(fig)


def make_fig5_energy_drift():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)

    h = 0.14
    steps = 160
    t = np.arange(steps + 1) * h

    q_ex = np.cos(t)
    p_ex = -np.sin(t)
    E_ex = 0.5 * (q_ex**2 + p_ex**2)

    q_eu = np.zeros(steps + 1)
    p_eu = np.zeros(steps + 1)
    q_eu[0], p_eu[0] = 1.0, 0.0
    for k in range(steps):
        q_eu[k + 1] = q_eu[k] + h * p_eu[k]
        p_eu[k + 1] = p_eu[k] - h * q_eu[k]
    E_eu = 0.5 * (q_eu**2 + p_eu**2)

    q_im = np.zeros(steps + 1)
    p_im = np.zeros(steps + 1)
    q_im[0], p_im[0] = 1.0, 0.0
    denom = 1.0 + h**2
    for k in range(steps):
        q_im[k + 1] = (q_im[k] + h * p_im[k]) / denom
        p_im[k + 1] = (-h * q_im[k] + p_im[k]) / denom
    E_im = 0.5 * (q_im**2 + p_im**2)

    y_rk = np.zeros((steps + 1, 2))
    y_rk[0] = [1.0, 0.0]
    for k in range(steps):
        y_rk[k + 1] = rk4_step_autonomous(harmonic_oscillator_rhs, y_rk[k], h)
    E_rk = 0.5 * (y_rk[:, 0] ** 2 + y_rk[:, 1] ** 2)

    ax1.plot(q_ex, p_ex, color=ITMO_DARK, lw=2.2, label="Точная орбита ($E = 0.5$)")
    ax1.plot(
        q_eu, p_eu, color=ACCENT_RED, lw=1.4, label="Явный Эйлер (накачка энергии)"
    )
    ax1.plot(q_im, p_im, color=ITMO_BLUE, lw=1.4, label="Неявный Эйлер (затухание)")
    ax1.plot(
        y_rk[:, 0],
        y_rk[:, 1],
        "--",
        color=ACCENT_TEAL,
        lw=1.8,
        label="Классический RK4",
    )
    ax1.set_xlabel("Координата $q$")
    ax1.set_ylabel("Импульс $p$")
    ax1.set_title(
        "Фазовый портрет ($h = 0.14$)", fontsize=11, fontweight="bold", color=ITMO_DARK
    )
    ax1.set_aspect("equal")
    ax1.set_xlim(-2.4, 2.4)
    ax1.set_ylim(-2.4, 2.4)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.2)

    ax2.plot(t, E_ex, color=ITMO_DARK, lw=2.2, label="Точная энергия $E_0 = 0.5$")
    ax2.plot(
        t, E_eu, color=ACCENT_RED, lw=2.0, label="Явный Эйлер: $E_k = (1+h^2)^k E_0$"
    )
    ax2.plot(
        t,
        E_im,
        color=ITMO_BLUE,
        lw=2.0,
        label="Неявный Эйлер: $E_k = (1+h^2)^{-k} E_0$",
    )
    ax2.plot(t, E_rk, "--", color=ACCENT_TEAL, lw=2.0, label="Классический RK4")
    ax2.set_xlabel("Время $t$")
    ax2.set_ylabel("Полная энергия $E(t) = \\frac{1}{2}(p^2 + q^2)$")
    ax2.set_title(
        "Дрейф энергии во времени", fontsize=11, fontweight="bold", color=ITMO_DARK
    )
    ax2.set_ylim(-0.05, 2.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_energy_drift.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_title()
    make_fig2_euler_geometry()
    make_fig3_convergence_loglog()
    make_fig4_stability_regions()
    make_fig5_energy_drift()
    print(f"Все 5 иллюстраций успешно сохранены в каталог '{OUT_DIR}/'.")
