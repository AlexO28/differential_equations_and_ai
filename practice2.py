import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm


def block_2_1_expm_and_portraits():
    A_rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    t = np.pi / 3

    mat_exp = expm(A_rot * t)
    elem_exp = np.exp(A_rot * t)

    print(f"det(expm(A*t))   = {np.linalg.det(mat_exp):.6f} (ожидаем 1.0)")
    print(f"det(np.exp(A*t)) = {np.linalg.det(elem_exp):.6f} (поэлементная ошибка)")

    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0, 0.0], [1.0, 0.0]])
    commutator = A @ B - B @ A
    diff = np.linalg.norm(expm(A + B) - expm(A) @ expm(B))
    print(f"Норма коммутатора [A, B]: {np.linalg.norm(commutator):.4f}")
    print(f"||expm(A+B) - expm(A)@expm(B)||: {diff:.6f}")

    systems = [
        ("Устойчивый узел", np.array([[-2.0, 0.5], [0.0, -1.0]])),
        ("Седло", np.array([[1.5, 0.5], [0.5, -1.5]])),
        ("Центр (консервативный)", np.array([[0.0, 2.0], [-2.0, 0.0]])),
        ("Устойчивый фокус (Задача 1)", np.array([[-1.0, 2.0], [-2.0, -1.0]])),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    grid = np.linspace(-3, 3, 20)
    X, Y = np.meshgrid(grid, grid)

    for ax, (title, M) in zip(axes.flat, systems):
        eigs = np.linalg.eigvals(M)
        U = M[0, 0] * X + M[0, 1] * Y
        V = M[1, 0] * X + M[1, 1] * Y
        ax.streamplot(X, Y, U, V, density=1.1, linewidth=1.0, arrowsize=1.1)
        ax.set_title(f"{title}$\lambda = {eigs[0]:.2f}, {eigs[1]:.2f}$", fontsize=10)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "Блок 2.1: Фазовые портреты линейных систем $\dot{x} = Ax$", fontsize=12
    )
    plt.tight_layout()
    plt.show()


def block_2_2_transient_growth():
    A = np.array([[-0.15, 12.0], [0.0, -0.25]])
    eigvals, eigvecs = np.linalg.eig(A)
    v1, v2 = eigvecs[:, 0], eigvecs[:, 1]
    cos_angle = np.abs(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    print(f"Собственные значения: {eigvals} (оба Re(lambda) < 0)")
    print(
        f"Угол между собственными векторами: {angle_deg:.2f} град. (почти коллинеарны!)"
    )
    x0 = np.array([0.0, 1.0])
    ts = np.linspace(0, 45, 500)
    traj = np.array([expm(A * t) @ x0 for t in ts])
    norms = np.linalg.norm(traj, axis=1)
    peak_idx = np.argmax(norms)
    print(f"Начальная норма ||x(0)|| = {norms[0]:.2f}")
    print(f"Пиковая норма   ||x({ts[peak_idx]:.2f})|| = {norms[peak_idx]:.2f}")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(ts, norms, color="crimson", lw=2)
    ax1.axhline(1.0, color="gray", linestyle="--", label="Начальная норма")
    ax1.set_title("Эволюция нормы $\|x(t)\|_2$ во времени")
    ax1.set_xlabel("Время $t$")
    ax1.set_ylabel("$\|x(t)\|_2$")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(traj[:, 0], traj[:, 1], color="navy", lw=2)
    ax2.scatter([x0[0]], [x0[1]], color="green", zorder=5, label="Старт $x(0)$")
    ax2.scatter([0], [0], color="black", zorder=5, label="Равновесие $(0,0)$")
    ax2.set_title("Вытянутая траектория на фазовой плоскости")
    ax2.set_xlabel("$x_1$")
    ax2.set_ylabel("$x_2$")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle(
        "Блок 2.2: Асимптотически устойчивая система с 24-кратным всплеском",
        fontsize=12,
    )
    plt.tight_layout()
    plt.show()


def block_2_3_mini_s4():
    rng = np.random.default_rng(42)
    N = 16
    L = 4096
    dt = 0.02
    M = rng.standard_normal((N, N))
    S = 0.5 * (M - M.T)
    A = -0.5 * np.eye(N) + S
    B = rng.standard_normal((N, 1))
    C = rng.standard_normal((1, N))

    A_bar, B_bar = discretize_zoh(A, B, dt)

    t = np.linspace(0, 10, L)
    x = np.sin(2 * np.pi * 1.5 * t) + 0.3 * rng.standard_normal(L)

    t0 = time.perf_counter()
    y_rnn = run_ssm_recurrence(A_bar, B_bar, C, x)
    t_rnn = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    y_fft = run_ssm_fft(A_bar, B_bar, C, x)
    t_fft = (time.perf_counter() - t0) * 1000

    max_err = np.max(np.abs(y_rnn - y_fft))
    print(f"Длина последовательности L = {L}, размер состояния N = {N}")
    print(f"Время RNN (последовательно): {t_rnn:.2f} мс")
    print(f"Время FFT (свёртка):        {t_fft:.2f} мс")
    print(f"Максимальное расхождение:   {max_err:.2e}")
    print(f"Совпадение np.allclose:     {np.allclose(y_rnn, y_fft)}")


def discretize_zoh(A: np.ndarray, B: np.ndarray, dt: float):
    n = A.shape[0]
    A_bar = expm(A * dt)
    B_bar = np.linalg.solve(A, (A_bar - np.eye(n)) @ B)
    return A_bar, B_bar


def run_ssm_recurrence(
    A_bar: np.ndarray, B_bar: np.ndarray, C: np.ndarray, x: np.ndarray
):
    n = A_bar.shape[0]
    L = len(x)
    h = np.zeros((n, 1))
    y = np.zeros(L)
    for k in range(L):
        h = A_bar @ h + B_bar * x[k]
        y[k] = (C @ h).item()
    return y


def run_ssm_fft(A_bar: np.ndarray, B_bar: np.ndarray, C: np.ndarray, x: np.ndarray):
    L = len(x)
    K = np.zeros(L)
    curr = B_bar.copy()
    for k in range(L):
        K[k] = (C @ curr).item()
        curr = A_bar @ curr

    n_fft = 2 * L
    X_f = np.fft.rfft(x, n=n_fft)
    K_f = np.fft.rfft(K, n=n_fft)
    y = np.fft.irfft(X_f * K_f, n=n_fft)[:L]
    return y


def reserve_2_spectral_distortion():
    re = np.linspace(-4.0, 0.0, 15)
    im = np.linspace(-4.0, 4.0, 25)
    RE, IM = np.meshgrid(re, im)
    lam = RE + 1j * IM
    dt = 0.6
    mu_euler = 1.0 + lam * dt
    mu_zoh = np.exp(lam * dt)

    theta = np.linspace(0, 2 * np.pi, 300)
    unit_circle_x = np.cos(theta)
    unit_circle_y = np.sin(theta)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    ax1.scatter(mu_euler.real, mu_euler.imag, s=18, color="tab:red", alpha=0.8)
    ax1.plot(
        unit_circle_x,
        unit_circle_y,
        "k--",
        lw=1.5,
        label="Граница устойчивости $|\mu|=1$",
    )
    ax1.set_title(
        f"Явный метод Эйлера ($\Delta t = {dt}$) Часть точек вылетает за $|\mu|=1$"
    )
    ax1.set_xlabel("Re($\mu$)")
    ax1.set_ylabel("Im($\mu$)")
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    ax2.scatter(mu_zoh.real, mu_zoh.imag, s=18, color="tab:blue", alpha=0.8)
    ax2.plot(
        unit_circle_x,
        unit_circle_y,
        "k--",
        lw=1.5,
        label="Граница устойчивости $|\mu|=1$",
    )
    ax2.set_title(
        f"Точная ZOH экспонента ($\Delta t = {dt}$) Вся левая полуплоскость строго внутри $|\mu| \leq 1$"
    )
    ax2.set_xlabel("Re($\mu$)")
    ax2.set_ylabel("Im($\mu$)")
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.5, 1.5)
    ax2.set_ylim(-1.5, 1.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Резерв 2: Почему в S4/Mamba используют expm вместо шага Эйлера", fontsize=12
    )
    plt.tight_layout()
    plt.show()
