import numpy as np
import matplotlib.pyplot as plt

TC, TN = 300.0, 280.0
ap, bp = 5e-4, 5e-8
am, bm = 30.0, 300.0
k = -1e-3
D = bp * bm - k**2
Tm = (am * TN - k * ap * TC / bp) / (am - k * ap / bp)


def coeff(T):
    return ap * (T - TC), am * (T - TN)


def energy(T, x, y):
    a, b = coeff(T)
    return a*x/2 + bp*x*x/4 + b*y/2 + bm*y*y/4 + k*x*y/2


def hessian(T, x, y):
    a, b = coeff(T)
    return a + 3*bp*x + k*y, b + 3*bm*y + k*x, 2*k*np.sqrt(x*y)


def state(T):
    a, b = coeff(T)
    # Кандидаты (Pz², Mz²) для ПФ, СЭ, МФ и МФФ.
    cases = [(0, 0), (-a/bp, 0), (0, -b/bm),
             ((k*b-bm*a)/D, (k*a-bp*b)/D)]
    stable = []
    tol = 1e-9
    for x, y in cases:
        if min(x, y) < -tol:
            continue
        x, y = max(x, 0), max(y, 0)
        A, B, C = hessian(T, x, y)
        if min(A, B, A*B-C*C) >= -tol:
            stable.append((energy(T, x, y), x, y))
    if not stable:
        raise ValueError('Устойчивая фаза не найдена.')
    _, x, y = min(stable)
    return np.sqrt(x), np.sqrt(y)


def suscept(T, P, M):
    a, b = coeff(T)
    if abs(T - TC) < 1e-8:
        return np.inf, 1/b
    if abs(T - Tm) < 1e-8:
        return np.nan, np.inf
    if P == 0 and M == 0:
        return 1/a, 1/b
    if M == 0:
        return 1/(2*bp*P*P), 1/(b+k*P*P)
    if P == 0:
        return 1/(a+k*M*M), 1/(2*bm*M*M)
    return bm/(2*D*P*P), bp/(2*D*M*M)


def calc(dt=0.1):
    if D <= 0:
        raise ValueError('Нужно условие слабой связи D > 0.')
    T = np.arange(0, 350 + dt/2, dt)
    rows = []
    for t in T:
        p, m = state(t)
        ce, cm = suscept(t, p, m)
        rows.append((p, m, ce, cm))
    P, M, ce, cm = np.array(rows).T
    return T, P, M, ce, cm


def plot_pair(T, left, right, labels, units, log=False):
    _, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    bx = ax.twinx()
    for axis, values, label, unit, color in zip(
            (ax, bx), (left, right), labels, units, ('tab:blue', 'tab:red')):
        axis.plot(T, values, color=color, label=label)
        axis.set_ylabel(f'{label}, {unit}')
        if log:
            axis.set_yscale('log')
        else:
            axis.set_ylim(bottom=0)
    for temp, name, color, style in [(TN, 'T_N', 'gray', ':'),
            (Tm, r'\widetilde T_N', 'green', '--'), (TC, 'T_C', 'black', '--')]:
        label = rf'${name}={temp:g}$ К'
        ax.axvline(temp, color=color, linestyle=style, label=label)
    ax.set(xlabel='T, К', xlim=(0, 350))
    ax.legend(loc='upper left' if log else 'upper right', fontsize=9)
    bx.legend(loc='upper center', fontsize=9)
    ax.grid()


def main():
    T, P, M, ce, cm = calc()
    plot_pair(T, P/3000, M, ('$P_z$', '$M_z$'), ('мкКл/см²', 'Гс'))
    plot_pair(T, ce, cm, (r'$\chi_e$', r'$\chi_m$'), ('СГС', 'СГС'), log=True)
    plt.show()


if __name__ == '__main__':
    main()
