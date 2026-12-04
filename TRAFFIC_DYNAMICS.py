import numpy as np
import matplotlib.pyplot as plt


N = 30
L = 300.0
dt = 0.02
steps = 3000  # T = 60 s

# Paramètres du modèle (OVM + FTL)
alpha, lam = 1.0, 15.0
vmax, hc = 25.0, 10.0


def V_opt(dx):
    return (vmax / 2.0) * (np.tanh(0.2 * (dx - hc)) + np.tanh(0.2 * hc))


def deriv(x, v):
    # Distances et vitesses relatives (bouclage périodique)
    dx = (np.roll(x, -1) - x) % L
    dv = np.roll(v, -1) - v
    acc = alpha * (V_opt(dx) - v) + lam * (dv / (dx**2 + 1e-6))
    return v, acc


def rk4_step(x, v, dt):
    k1x, k1v = deriv(x, v)
    k2x, k2v = deriv(x + 0.5 * dt * k1x, np.clip(v + 0.5 * dt * k1v, 0, vmax))
    k3x, k3v = deriv(x + 0.5 * dt * k2x, np.clip(v + 0.5 * dt * k2v, 0, vmax))
    k4x, k4v = deriv(x + dt * k3x, np.clip(v + dt * k3v, 0, vmax))

    x_next = (x + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)) % L
    v_next = np.clip(v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v), 0, vmax)
    return x_next, v_next


# Initialisation uniforme + légère perturbation sur la voiture 0
x = np.linspace(0, L, N, endpoint=False)
x[0] += 1.5
v = np.full(N, V_opt(L / N))

historique_x = np.zeros((steps, N))
historique_v = np.zeros((steps, N))
temps = np.arange(steps) * dt

for t in range(steps):
    x, v = rk4_step(x, v, dt)
    dx = (np.roll(x, -1) - x) % L
    if np.any(dx > L / 2):
        raise RuntimeError(f"Collision / dépassement détecté au pas {t} (t={t * dt:.2f} s)")
    historique_x[t] = x
    historique_v[t] = v

# Masquer les sauts périodiques (x : L -> 0) pour un tracé propre des trajectoires
x_plot = historique_x.copy()
jumps = np.abs(np.diff(x_plot, axis=0, prepend=x_plot[:1])) > L / 2
x_plot[jumps] = np.nan

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# 1. Carte des vitesses (les zones sombres sont les vagues stop-and-go)
im = ax1.imshow(
    historique_v,
    aspect='auto',
    cmap='inferno',
    origin='lower',
    extent=[0, N - 1, 0, steps * dt],
    vmin=0,
    vmax=vmax,
)
fig.colorbar(im, ax=ax1, label='Vitesse (m/s)')
ax1.set_xlabel('Index du véhicule')
ax1.set_ylabel('Temps (s)')
ax1.set_title('Vitesses : ondes stop-and-go')

# 2. Trajectoires spatio-temporelles (t, x_i(t))
ax2.plot(temps, x_plot, color='tab:blue', linewidth=0.8, alpha=0.8)
ax2.plot(temps, x_plot[:, 0], color='tab:red', linewidth=1.4, label='Véhicule 0 (perturbé)')
ax2.set_xlabel('Temps (s)')
ax2.set_ylabel('Position sur l\'anneau (m)')
ax2.set_ylim(0, L)
ax2.set_title('Trajectoires des véhicules (t, x_i(t))')
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()