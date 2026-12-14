import matplotlib.pyplot as plt
import numpy as np


def calc_chi(h, w, gamma, m0, alpha):
    w0 = gamma * h + 1j * alpha * w
    d = w0**2 - w**2
    chi = gamma * m0 * w0 / d
    chi_a = gamma * m0 * w / d
    return chi, chi_a


def main():
    nu = 9.4e9  # частота, Гц
    gamma = 1.761e7  # гиромагнитное отношение, рад/(с·Э)
    m0 = 160  # намагниченность насыщения в СГС
    w = 2 * np.pi * nu
    alpha = 3e9 / w
    h_res = w / gamma
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')

    left = np.linspace(0, h_res - 0.1, 2500)
    right = np.linspace(h_res + 0.1, 6000, 2500)
    h = np.concatenate((left, right))
    chi, chi_a = calc_chi(h, w, gamma, m0, 0)
    # np.nan разрывает линии между двумя ветвями.
    x = np.insert(h / 1000, left.size, np.nan)
    ax1.plot(x, np.insert(chi.real, left.size, np.nan), label=r'$\chi$')
    ax1.plot(x, np.insert(chi_a.real, left.size, np.nan), '--', label=r'$\chi_a$')
    ax1.set(title='Без потерь', ylim=(-0.75, 0.75))

    h = np.linspace(0, 6000, 3501)
    chi, chi_a = calc_chi(h, w, gamma, m0, alpha)
    x = h / 1000
    # В принятой записи χ = χ′ − iχ″, поэтому χ″ = −Im(χ).
    ax2.plot(x, chi.real, 'C0', label=r"$\chi'$")
    ax2.plot(x, -chi.imag, 'C1', label=r"$\chi''$")
    ax2.plot(x, chi_a.real, '--C0', label=r"$\chi_a'$")
    ax2.plot(x, -chi_a.imag, '--C1', label=r"$\chi_a''$")
    ax2.set_title('С потерями')

    for ax in (ax1, ax2):
        ax.axvline(h_res / 1000, color='gray', linestyle=':', label=r'$H_\mathrm{рез}$')
        ax.set(xlim=(0, 6), xlabel=r'$H_0$, кЭ', ylabel='Восприимчивость')
        ax.legend(loc='upper left')
        ax.grid(alpha=0.25)

    plt.show()


if __name__ == '__main__':
    main()
