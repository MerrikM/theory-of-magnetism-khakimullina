import matplotlib.pyplot as plt
import numpy as np

m0, a, k = 20, 2e-7, 2.5e4
alpha, gamma = 0.05, 1.76e7
hw = 2 * np.pi * alpha * m0
omega = 4 * np.pi * gamma * m0
c = gamma * hw / (1 + alpha**2)
ns = 1e-9  # наносекунда в секундах
dt = 0.1 * ns  # шаг по времени


def material(k):
    d0 = np.sqrt(a / k)
    quality = k / (2 * np.pi * m0**2)
    vw = omega * d0 / (2 * np.sqrt(1 + 1 / (2 * quality)))
    return d0, quality, vw


def solve(h, d0, quality, stop=300 * ns, step=dt):
    n = int(np.ceil(stop / step))
    t = np.linspace(0, stop, n + 1)
    step = t[1] - t[0]
    phi, q = np.zeros(n + 1), np.zeros(n + 1)

    def rhs(angle):
        s = np.sin(2 * angle)
        dphi = c * (h - s)
        width = d0 / np.sqrt(1 + np.sin(angle)**2 / quality)
        v = width * (omega * s / 2 + alpha * dphi)
        return dphi, v

    for i in range(n):
        a1, v1 = rhs(phi[i])
        a2, v2 = rhs(phi[i] + step * a1 / 2)
        a3, v3 = rhs(phi[i] + step * a2 / 2)
        a4, v4 = rhs(phi[i] + step * a3)
        phi[i+1] = phi[i] + step * (a1 + 2*a2 + 2*a3 + a4) / 6
        q[i+1] = q[i] + step * (v1 + 2*v2 + 2*v3 + v4) / 6

    _, v = rhs(phi)
    return t, phi, q, v


def mean_speed(h, d0, quality):
    t, _, q, _ = solve(h, d0, quality)
    return (q[-1] - np.interp(100 * ns, t, q)) / (200 * ns)


def stationary_speed(h, d0, quality):
    phi = np.arcsin(h) / 2
    width = d0 / np.sqrt(1 + np.sin(phi)**2 / quality)
    return omega * h * width / 2


def average_formula(h, d0):
    return omega * d0 / (2 * (1 + alpha**2)) * (
        alpha**2 * h + 1 / (h + np.sqrt(h*h - 1))
    )


def main():
    d0, quality, vw = material(k)
    print(f'δ₀ = {d0:.6g} см, Q = {quality:.6f}, H_W = {hw:.6f} Э')
    print(f'μ_D = {gamma*d0/alpha:.3f} см/(с·Э), V_W = {vw:.3f} см/с')

    _, sub = plt.subplots(2, 1, sharex=True, figsize=(7.3, 5.2), layout='constrained')
    for h in (0.2, 0.6, 0.95):
        t, phi, _, v = solve(h, d0, quality)
        sub[0].plot(t/ns, v/100, label=f'{h:g}')
        line, = sub[1].plot(t/ns, phi)
        sub[1].axhline(np.arcsin(h)/2, color=line.get_color(), ls=':')
    sub[0].set_ylabel('V, м/с')
    sub[0].legend(title='$H/H_W$')
    sub[1].set(xlabel='t, нс', ylabel='φ, рад')

    _, over = plt.subplots(3, 1, sharex=True, figsize=(7.3, 6.4), layout='constrained')
    for h in (1.5, 3.0):
        t, phi, q, v = solve(h, d0, quality)
        over[0].plot(t/ns, v/100, label=f'{h:g}')
        over[1].plot(t/ns, q*1e4)
        over[2].plot(t/ns, phi)
    over[0].axhline(0, color='0.35', lw=0.7)
    over[0].legend(title='$H/H_W$')
    over[0].set_ylabel('V, м/с')
    over[1].set_ylabel('q, мкм')
    over[2].set(xlabel='t, нс', ylabel='φ, рад')

    _, avg = plt.subplots(figsize=(7.3, 4), layout='constrained')
    fields = np.linspace(0, 5, 30)
    speeds = np.array([mean_speed(h, d0, quality) for h in fields])
    below = np.linspace(0, 1, 2000)
    above = np.linspace(1, 5, 900)
    avg.plot(below, stationary_speed(below, d0, quality)/vw, color='0.30',
             label='Стационарная скорость')
    avg.plot(above, average_formula(above, d0)/vw, '--', color='tab:orange',
             label='Средняя скорость по формуле')
    avg.plot(fields, speeds/vw, 'o', ms=4.5, label='Расчёт')
    avg.axvline(1, color='0.5', ls=':')
    avg.set(xlabel='$H/H_W$', ylabel=r'$\langle V\rangle/V_W$')
    avg.legend()

    d0, quality, vw = material(2e3)
    fields = np.linspace(0, 1, 101)
    speeds = [mean_speed(h, d0, quality) for h in fields]
    i = np.argmax(speeds)
    print(f'Q = {quality:.4f}, H_m/H_W ≈ {fields[i]:.3f}, V_m/V_W ≈ {speeds[i]/vw:.4f}')

    curve = stationary_speed(below, d0, quality) / vw
    _, small = plt.subplots(figsize=(7.3, 3.1), layout='constrained')
    _, zoom = plt.subplots(figsize=(7.3, 3.1), layout='constrained')
    for ax in (small, zoom):
        ax.plot(below, curve, label='Стационарная скорость')
        ax.axhline(1, color='0.5', ls=':')
        ax.set(xlabel='$H/H_W$', ylabel='$V/V_W$')
        ax.legend()
    small.set_xlim(0, 1)
    zoom.set(xlim=(0.92, 1), ylim=(0.995, 1.025))

    for ax in (*sub, *over, avg, small, zoom):
        ax.grid(alpha=0.27)
    plt.show()


if __name__ == '__main__':
    main()
