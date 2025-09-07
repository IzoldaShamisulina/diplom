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

print("Модель Джеффриса с экспоненциальной скоростью деформации")
fluids_jeffreys = {
    "0.1% ПАА + Вода": {"eta_1": 0.1, "eta_2": 0.1},
    "1% ПАА + Этанол": {"eta_1": 10.0, "eta_2": 0.5},
}

G = 1.0  # Модуль упругости (Па)
gamma_dot0 = 1.0  # Начальная скорость деформации (1/с)
tau0 = 1.0  # Характерное время затухания (с)

for fluid, viscosities in fluids_jeffreys.items():
    eta_1 = viscosities["eta_1"]
    eta_2 = viscosities["eta_2"]
    tau = eta_1 / G

    # Индивидуальный временной интервал
    if "0.1%" in fluid:
        t_max = 20.0
        subscript = "1"  # Нижний индекс для 0.1% ПАА
    elif "1%" in fluid:
        t_max = 50.0
        subscript = "2"  # Нижний индекс для 1% ПАА

    t = np.linspace(0, t_max, 10000)
    gamma_dot_t = gamma_dot0 * np.exp(-t / tau0)

    # Полное решение для sigma_m (элемент Максвелла) с проверкой на tau0 == tau
    if tau0 != tau:
        coeff = tau0 / (tau0 - tau)
        sigma_m = eta_1 * gamma_dot0 * coeff * (np.exp(-t / tau0) - np.exp(-t / tau))
    else:

        sigma_m = eta_1 * gamma_dot0 * (t / tau) * np.exp(-t / tau)

    # Полное напряжение для модели Джеффриса
    sigma_j = eta_2 * gamma_dot_t + sigma_m

    # Стационарное решение
    sigma_j_steady = np.zeros_like(t)

    # Огибающая переходного процесса
    if tau0 != tau:
        coeff_env = eta_1 * gamma_dot0 * tau0 / (tau0 - tau)
        if tau < tau0:
            envelope = np.abs(coeff_env) * np.exp(-t / tau)
        else:
            envelope = np.abs(coeff_env) * np.exp(-t / tau0)
    else:
        envelope = eta_1 * gamma_dot0 * (t / tau) * np.exp(-t / tau)

    # Границы для напряжения
    sigma_min, sigma_max = np.min(sigma_j), np.max(sigma_j)
    sigma_range = sigma_max - sigma_min
    sigma_padding = 0.2 * sigma_range if sigma_range != 0 else 0.2
    ylim_min = sigma_min - sigma_padding
    ylim_max = sigma_max + sigma_padding

    # Данные для эллипса
    gamma_dot_hysteresis = gamma_dot_t
    sigma_j_hysteresis = sigma_j

    # Границы для графика зависимости напряжения от скорости деформации
    sigma_hysteresis_min, sigma_hysteresis_max = np.min(sigma_j_hysteresis), np.max(sigma_j_hysteresis)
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
    ax1.plot(t,sigma_j, color='blue')
    ax1.plot(t, sigma_j_steady, '--', label="Стационарный режим", color='orange')
    ax1.plot(t, envelope, '--', label="Огибающая", alpha=0.5, color='gray')
    ax1.plot(t, envelope, '--', alpha=0.5, color='gray')
    ax1.set_xlabel("Время, t (с)")
    ax1.set_ylabel(f"Напряжение, $\sigma_{{D{subscript}}}(t)$ (Па)")
    ax1.set_xlim(0, t_max)
    ax1.set_ylim(ylim_min, ylim_max)
    ax1.grid(True, alpha=0.3)
    ax1.legend()



    # График напряжения от скорости деформации
    ax2.plot(gamma_dot_hysteresis, sigma_j_hysteresis, color='blue')
    ax2.set_xlabel(f"Скорость деформации, $\dot\gamma_{{D{subscript}}}(1/с)$")
    ax2.set_ylabel(f"Напряжение, $\sigma_{{D{subscript}}}(t)$ (Па)")
    ax2.set_xlim(gamma_dot_xlim_min, gamma_dot_xlim_max)
    ax2.set_ylim(ylim_hysteresis_min, ylim_hysteresis_max)
    ax2.grid(True, alpha=0.3)


    plt.tight_layout()
    plt.savefig(f"jeffreys_combined_{fluid.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
    plt.show()
