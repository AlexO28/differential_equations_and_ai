import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "lines.linewidth": 2.2,
        "figure.dpi": 300,
    }
)


# 1. Титульный слайд: Затухающий нелинейный маятник (streamplot)
def plot_title_pendulum():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x1 = np.linspace(-4, 4, 200)
    x2 = np.linspace(-3, 3, 200)
    X1, X2 = np.meshgrid(x1, x2)
    U = X2
    V = -np.sin(X1) - 0.35 * X2
    speed = np.hypot(U, V)

    ax.streamplot(
        X1,
        X2,
        U,
        V,
        color=speed,
        cmap="viridis",
        density=1.4,
        linewidth=1.6,
        arrowsize=1.2,
    )
    ax.scatter([0], [0], color="#e63946", s=60, zorder=5, label="Устойчивый фокус")
    ax.scatter(
        [-np.pi, np.pi], [0, 0], color="#f4a261", s=60, zorder=5, label="Седловые точки"
    )
    ax.set_xlabel(r"Угол $\theta$")
    ax.set_ylabel(r"Угловая скорость $\dot{\theta}$")
    ax.set_title(
        r"Фазовый портрет затухающего маятника: $\ddot{\theta} + 0.35\dot{\theta} + \sin\theta = 0$"
    )
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/fig1_title.png")
    plt.close()


# 2. Слайд 5: Векторное поле (quiver)
def plot_quiver_field():
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    x = np.linspace(-2.5, 2.5, 14)
    y = np.linspace(-2.5, 2.5, 14)
    X, Y = np.meshgrid(x, y)
    U = -Y - 0.3 * X
    V = X - 0.3 * Y

    ax.quiver(X, Y, U, V, color="#1d3557", pivot="mid", scale=28, width=0.006)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(r"Векторное поле $f(x)$ в каждой точке $\mathbb{R}^2$")
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig("figures/fig2_quiver.png")
    plt.close()


# 3. Слайд 6: Интегральные кривые поверх векторного поля
def plot_integral_curves():
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    x_q = np.linspace(-2.5, 2.5, 12)
    y_q = np.linspace(-2.5, 2.5, 12)
    Xq, Yq = np.meshgrid(x_q, y_q)
    Uq = -Yq - 0.3 * Xq
    Vq = Xq - 0.3 * Yq
    ax.quiver(Xq, Yq, Uq, Vq, color="#a8dadc", pivot="mid", scale=28, width=0.005)

    x_s = np.linspace(-2.5, 2.5, 100)
    y_s = np.linspace(-2.5, 2.5, 100)
    Xs, Ys = np.meshgrid(x_s, y_s)
    Us = -Ys - 0.3 * Xs
    Vs = Xs - 0.3 * Ys
    ax.streamplot(
        Xs, Ys, Us, Vs, color="#e63946", density=0.9, linewidth=1.8, arrowsize=1.3
    )

    ax.scatter([2.0], [0.5], color="#1d3557", s=70, zorder=5, label=r"Старт $x_0$")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(r"Интегральные кривые $\dot{x}(t) = f(x(t))$")
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("figures/fig3_stream.png")
    plt.close()


# 4. Слайд 9: Логистическая модель и фазовая прямая
def plot_logistic_phase():
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6, 4.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    r, K = 1.0, 10.0
    x = np.linspace(-1.5, 13.0, 300)
    f = r * x * (1 - x / K)

    ax1.plot(x, f, color="#1d3557", label=r"$f(x) = rx(1 - x/K)$")
    ax1.axhline(0, color="black", lw=1)
    ax1.scatter([0, K], [0, 0], color=["#e63946", "#2a9d8f"], s=70, zorder=5)
    ax1.annotate(
        r"Неустойчивое $x=0$",
        xy=(0, 0),
        xytext=(0.6, 1.2),
        arrowprops=dict(arrowstyle="->", color="#e63946"),
    )
    ax1.annotate(
        r"Устойчивое $x=K$",
        xy=(K, 0),
        xytext=(6.2, 1.5),
        arrowprops=dict(arrowstyle="->", color="#2a9d8f"),
    )
    ax1.set_ylabel(r"Скорость $\dot{x}$")
    ax1.set_title("Качественный анализ без решения интеграла")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.axhline(0, color="black", lw=1.5)
    ax2.scatter(
        [0], [0], facecolors="white", edgecolors="#e63946", s=90, lw=2, zorder=5
    )
    ax2.scatter([K], [0], color="#2a9d8f", s=90, zorder=5)

    arrows_x = [-1.0, 2.5, 5.0, 7.5, 11.8]
    dirs = [-1, 1, 1, 1, -1]
    for pos, d in zip(arrows_x, dirs):
        ax2.annotate(
            "",
            xy=(pos + 0.6 * d, 0),
            xytext=(pos - 0.6 * d, 0),
            arrowprops=dict(arrowstyle="->", lw=2.2, color="#457b9d"),
        )
    ax2.set_yticks([])
    ax2.set_xlabel(r"Состояние популяции $x$")
    ax2.set_title("Фазовая прямая", fontsize=11)
    plt.tight_layout()
    plt.savefig("figures/fig4_logistic.png")
    plt.close()


# 5. Слайд 12: Взрыв за конечное время (Blow-up)
def plot_blowup():
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    t = np.linspace(0, 0.92, 300)
    x = 1.0 / (1.0 - t)

    ax.plot(t, x, color="#e63946", label=r"$x(t) = \frac{1}{1 - t}$")
    ax.axvline(1.0, color="#1d3557", linestyle="--", lw=1.8, label=r"Асимптота $t = 1$")
    ax.scatter([0], [1], color="#2a9d8f", s=60, zorder=5, label=r"$x(0) = 1$")
    ax.set_xlim(-0.05, 1.35)
    ax.set_ylim(0, 14)
    ax.set_xlabel(r"Время $t$")
    ax.set_ylabel(r"Состояние $x(t)$")
    ax.set_title(r"Взрыв решения: $\dot{x} = x^2,\; x(0) = 1$")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("figures/fig5_blowup.png")
    plt.close()


# 6. Слайд 13: Нарушение единственности (sqrt(|x|))
def plot_non_uniqueness():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.8))

    x = np.linspace(-1.5, 1.5, 400)
    ax1.plot(x, np.sqrt(np.abs(x)), color="#1d3557")
    ax1.axvline(0, color="#e63946", linestyle="--", lw=1.3, label=r"$f'(0) = \infty$")
    ax1.set_title(r"Правая часть $f(x) = \sqrt{|x|}$")
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$f(x)$")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend()

    t = np.linspace(0, 3.0, 300)
    ax2.plot(t, np.zeros_like(t), color="#2a9d8f", label=r"$x_1(t) \equiv 0$")
    for T, style in zip([0.0, 0.8, 1.6], ["-", "--", "-."]):
        xt = np.where(t <= T, 0.0, 0.25 * (t - T) ** 2)
        ax2.plot(
            t,
            xt,
            linestyle=style,
            color="#e63946",
            label=rf"$T = {T}$" if T > 0 else r"$x_2(t) = \frac{1}{4}t^2$",
        )
    ax2.set_title(r"Ветвление решений из $x(0) = 0$")
    ax2.set_xlabel(r"Время $t$")
    ax2.set_ylabel(r"$x(t)$")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("figures/fig6_nonunique.png")
    plt.close()


if __name__ == "__main__":
    plot_title_pendulum()
    plot_quiver_field()
    plot_integral_curves()
    plot_logistic_phase()
    plot_blowup()
    plot_non_uniqueness()
    print("Все иллюстрации успешно сохранены в папку figures/")
