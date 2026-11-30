import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

ITMO_BLUE = "#1946BA"
ITMO_DARK = "#141E37"
ACCENT_RED = "#E63946"
ACCENT_TEAL = "#2A9D8F"
LIGHT_BG = "#F4F6FA"
GRAY_STREAM = "#8D99AE"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": ITMO_DARK,
        "axes.linewidth": 0.8,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    }
)


def make_title_figure(out_dir: str) -> None:
    A = np.array(
        [
            [-0.18, -1.6, 0.0],
            [1.6, -0.18, 0.0],
            [0.0, 0.0, -0.35],
        ]
    )
    t_vals = np.linspace(0, 14, 500)

    fig = plt.figure(figsize=(6.5, 4.2), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")

    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    colors = [ITMO_BLUE, ACCENT_TEAL, ACCENT_RED, "#3A86FF", "#F4A261", "#6A4C93"]

    for angle, col in zip(angles, colors):
        x0 = np.array([1.2 * np.cos(angle), 1.2 * np.sin(angle), 1.5])
        traj = np.array([expm(A * t) @ x0 for t in t_vals])
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=col, linewidth=1.8, alpha=0.9)
        ax.scatter([x0[0]], [x0[1]], [x0[2]], color=col, s=22)

    ax.scatter(
        [0], [0], [0], color=ITMO_DARK, s=55, zorder=10, label="Равновесие $x^* = 0$"
    )

    ax.set_xlabel("$x_1$", fontsize=10, labelpad=2)
    ax.set_ylabel("$x_2$", fontsize=10, labelpad=2)
    ax.set_zlabel("$x_3$", fontsize=10, labelpad=2)
    ax.set_title(
        r"Линейный поток $x(t) = e^{At}x_0$ в $\mathbb{R}^3$",
        fontsize=11,
        color=ITMO_DARK,
        pad=6,
    )
    ax.tick_params(labelsize=8)
    ax.view_init(elev=24, azim=38)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_title.png"), bbox_inches="tight")
    plt.close(fig)


def make_phase_portraits(out_dir: str) -> None:
    cases = [
        (
            "Устойчивый узел\n$\\lambda_1 = -2,\\; \\lambda_2 = -0.7$",
            np.array([[-2.0, 0.0], [0.0, -0.7]]),
            ACCENT_TEAL,
        ),
        (
            "Неустойчивый узел\n$\\lambda_1 = 0.7,\\; \\lambda_2 = 2.0$",
            np.array([[0.7, 0.0], [0.0, 2.0]]),
            ACCENT_RED,
        ),
        (
            "Седло\n$\\lambda_1 = -1.5,\\; \\lambda_2 = 1.2$",
            np.array([[-1.5, 0.0], [0.0, 1.2]]),
            "#E76F51",
        ),
        (
            "Устойчивый фокус\n$\\lambda_{1,2} = -0.35 \\pm 2i$",
            np.array([[-0.35, -2.0], [2.0, -0.35]]),
            ITMO_BLUE,
        ),
        (
            "Неустойчивый фокус\n$\\lambda_{1,2} = 0.30 \\pm 2i$",
            np.array([[0.30, -2.0], [2.0, 0.30]]),
            ACCENT_RED,
        ),
        (
            "Центр\n$\\lambda_{1,2} = \\pm 1.5i$",
            np.array([[0.0, -1.5], [1.5, 0.0]]),
            ITMO_DARK,
        ),
    ]

    grid = np.linspace(-2.0, 2.0, 24)
    X, Y = np.meshgrid(grid, grid)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), facecolor="white")
    axes = axes.ravel()

    for ax, (title, A, color) in zip(axes, cases):
        ax.set_facecolor(LIGHT_BG)
        U = A[0, 0] * X + A[0, 1] * Y
        V = A[1, 0] * X + A[1, 1] * Y

        ax.streamplot(
            X,
            Y,
            U,
            V,
            color=color,
            linewidth=1.15,
            density=1.05,
            arrowsize=1.0,
        )
        ax.axhline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.6)
        ax.axvline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.6)
        ax.scatter([0], [0], color=ITMO_DARK, s=30, zorder=5)

        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, fontweight="bold", color=ITMO_DARK, pad=6)
        ax.tick_params(labelsize=8)

    plt.tight_layout(pad=1.2)
    plt.savefig(os.path.join(out_dir, "fig1_phase_portraits.png"), bbox_inches="tight")
    plt.close(fig)


def make_transient_growth(out_dir: str) -> None:
    A = np.array(
        [
            [-0.15, 8.0],
            [0.0, -0.25],
        ]
    )
    x0 = np.array([0.0, 1.0])
    t_vals = np.linspace(0, 35, 600)

    traj = np.array([expm(A * t) @ x0 for t in t_vals])
    norms = np.linalg.norm(traj, axis=1)

    A_norm = np.diag([-0.15, -0.25])
    norms_normal = np.array([np.linalg.norm(expm(A_norm * t) @ x0) for t in t_vals])

    fig, ax = plt.subplots(figsize=(6.2, 4.2), facecolor="white")
    ax.set_facecolor(LIGHT_BG)

    ax.plot(
        t_vals,
        norms,
        color=ACCENT_RED,
        linewidth=2.4,
        label=r"Ненормальная $A$: $\|e^{At}x_0\|_2$ (пик $\approx 13.8$)",
    )
    ax.plot(
        t_vals,
        norms_normal,
        color=ACCENT_TEAL,
        linewidth=2.0,
        linestyle="--",
        label=r"Нормальная $\operatorname{diag}(-0.15, -0.25)$",
    )
    ax.axhline(
        1.0,
        color=ITMO_DARK,
        linewidth=0.9,
        linestyle=":",
        label=r"Начальная норма $\|x_0\|_2 = 1$",
    )

    peak_idx = int(np.argmax(norms))
    ax.scatter([t_vals[peak_idx]], [norms[peak_idx]], color=ACCENT_RED, s=45, zorder=6)
    ax.annotate(
        f"Максимум при $t \\approx {t_vals[peak_idx]:.1f}$\n(хотя $\\lambda_1, \\lambda_2 < 0$!)",
        xy=(t_vals[peak_idx], norms[peak_idx]),
        xytext=(t_vals[peak_idx] + 5.0, norms[peak_idx] - 1.5),
        arrowprops=dict(arrowstyle="->", color=ITMO_DARK, lw=1.0),
        fontsize=9,
        color=ITMO_DARK,
    )

    ax.set_xlabel("Время $t$", fontsize=10)
    ax.set_ylabel(r"Евклидова норма состояния $\|x(t)\|_2$", fontsize=10)
    ax.set_title(
        "Транзиентный рост при $\\operatorname{Re}(\\lambda_i) < 0$",
        fontsize=11,
        fontweight="bold",
        color=ITMO_DARK,
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.95)
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_transient_growth.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    output_folder = "figures2"
    os.makedirs(output_folder, exist_ok=True)
    make_title_figure(output_folder)
    make_phase_portraits(output_folder)
    make_transient_growth(output_folder)
    print(f"Все иллюстрации успешно сохранены в папку '{output_folder}/'.")
