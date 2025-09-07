import numpy as np
import matplotlib.pyplot as plt

# Настройка стиля графиков для научных публикаций
plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'lines.linewidth': 1.5,
    'figure.figsize': (10, 5)
})

print("Модель Максвелла")
fluids_maxwell = {
    "0.1% ПАА": 0.1,
    "1% ПАА": 10,
}

G = 1.0  # Модуль упругости (Па)
frequency = 1.0  # Частота 1 Гц
omega = 2 * np.pi * frequency  # Угловая частота
period = 2 * np.pi / omega  # Период

for fluid, eta in fluids_maxwell.items():
    tau = eta / G

    # Индивидуальный временной интервал
    if "0.1%" in fluid:
        t_max = 10.0
        subscript = "1"  # Нижний индекс для 0.1% ПАА
    else:  # 1% ПАА
        t_max = 20.0
        subscript = "2"  # Нижний индекс для 1% ПАА

    t = np.linspace(0, t_max, 10000)
    gamma_dot_t = np.sin(omega * t)

    # Полное решение для sigma_m
    coeff1 = eta / (1 + (omega * tau)**2)
    coeff2 = eta * omega * tau / (1 + (omega * tau)**2)
    viscous_part = coeff1 * np.sin(omega * t)
    elastic_part = coeff2 * np.cos(omega * t)
    transient_part = -coeff2 * np.exp(-t / tau)
    sigma_m = viscous_part + elastic_part + transient_part

    # Стационарное решение
    sigma_m_steady = coeff1 * np.sin(omega * t) + coeff2 * np.cos(omega * t)

    # Огибающая переходного процесса
    envelope = coeff2 * np.exp(-t / tau)

    # Границы для напряжения
    sigma_min, sigma_max = np.min(sigma_m), np.max(sigma_m)
    sigma_range = sigma_max - sigma_min
    sigma_padding = 0.2 * sigma_range if sigma_range != 0 else 0.2
    ylim_min = sigma_min - sigma_padding
    ylim_max = sigma_max + sigma_padding

    # Данные для эллипса (один период)
    t_hysteresis = np.linspace(0, period, 1000)
    gamma_dot_hysteresis = np.sin(omega * t_hysteresis)
    sigma_m_hysteresis = (eta / (1 + (omega * tau)**2)) * np.sin(omega * t_hysteresis) + \
                         (eta * omega * tau / (1 + (omega * tau)**2)) * np.cos(omega * t_hysteresis)

    # Границы для эллипса
    sigma_hysteresis_min, sigma_hysteresis_max = np.min(sigma_m_hysteresis), np.max(sigma_m_hysteresis)
    sigma_hysteresis_range = sigma_hysteresis_max - sigma_hysteresis_min
    sigma_hysteresis_padding = 0.2 * sigma_hysteresis_range if sigma_hysteresis_range != 0 else 0.2
    ylim_hysteresis_min = sigma_hysteresis_min - sigma_hysteresis_padding
    ylim_hysteresis_max = sigma_hysteresis_max + sigma_hysteresis_padding
    gamma_dot_min, gamma_dot_max = np.min(gamma_dot_hysteresis), np.max(gamma_dot_hysteresis)
    gamma_dot_padding = 0.1 * (gamma_dot_max - gamma_dot_min)
    gamma_dot_xlim_min = gamma_dot_min - gamma_dot_padding
    gamma_dot_xlim_max = gamma_dot_max + gamma_dot_padding



    # Настройка окна
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(10,10))
    # График напряжения от времени
    ax1.plot(t, sigma_m, color='blue')
    ax1.plot(t, sigma_m_steady, '--', label="Стационарный режим", color='orange')
    ax1.plot(t, envelope, '--', label="Огибающая", alpha=0.5, color='gray')
    ax1.plot(t, -envelope, '--', alpha=0.5, color='gray')
    ax1.set_xlabel("Время, t (с)")
    ax1.set_ylabel(f"Напряжение, $\sigma_{{M_{subscript}}}(t)$ (Па)")
    ax1.set_xlim(0, t_max)
    ax1.set_ylim(ylim_min, ylim_max)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # График эллипса
    ax2.plot(gamma_dot_hysteresis, sigma_m_hysteresis, color='blue')
    ax2.set_xlabel(f"Скорость деформации, $\dot\gamma_{{M_{subscript}}}$ (1/с)")
    ax2.set_ylabel(f"Напряжение, $\sigma_{{M_{subscript}}}(t)$ (Па)")
    ax2.set_xlim(gamma_dot_xlim_min, gamma_dot_xlim_max)
    ax2.set_ylim(ylim_hysteresis_min, ylim_hysteresis_max)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"maxwell_combined_{fluid.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
    plt.show()
