import numpy as np
import matplotlib.pyplot as plt


N = 30          
L = 300.0       
dt = 0.05      
steps = 1200   

# Paramètres du modèle (OVM + FTL)
alpha, lam = 1.0, 0.5
vmax, hc = 25.0, 10.0

def V_opt(dx):
    return (vmax / 2.0) * (np.tanh(0.2 * (dx - hc)) + np.tanh(0.2 * hc))

# Initialisation uniforme + légère perturbation sur la voiture 0
x = np.linspace(0, L, N, endpoint=False)
x[0] += 1.5
v = np.full(N, V_opt(L / N))

historique_v = np.zeros((steps, N))

for t in range(steps):
    # Distances et vitesses relatives (avec bouclage périodique)
    dx = (np.roll(x, -1) - x) % L
    dv = np.roll(v, -1) - v
    
    # Accélération FTL + OVM
    acc = alpha * (V_opt(dx) - v) + lam * (dv / (dx**2 + 1e-6))
    
    # Mise à jour (Euler explicite)
    v = np.clip(v + acc * dt, 0, vmax)
    x = (x + v * dt) % L
    historique_v[t] = v

# Visualisation des vitesses (les zones sombres sont les vagues stop-and-go)
plt.imshow(historique_v, aspect='auto', cmap='inferno', origin='lower')
plt.colorbar(label='Vitesse (m/s)')
plt.xlabel('Index du véhicule')
plt.ylabel('Pas de temps')
plt.title('Simulation 1 voie : apparition des ondes stop-and-go')
plt.show()