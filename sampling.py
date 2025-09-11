import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc  # for Sobol and Halton sequences

# Number of points
N = 200

# Monte Carlo (random uniform sampling in [0,1]^2)
mc_points = np.random.rand(N, 2)

# Sobol sequence (low-discrepancy)
sobol_engine = qmc.Sobol(d=2, scramble=False)
sobol_points = sobol_engine.random(N)

# Halton sequence (another low-discrepancy sequence)
halton_engine = qmc.Halton(d=2, scramble=False)
halton_points = halton_engine.random(N)

# Plot
fig, axs = plt.subplots(1, 3, figsize=(12, 4))

axs[0].scatter(mc_points[:, 0], mc_points[:, 1], c="blue")
axs[0].set_title("Monte Carlo (Random)")
axs[0].set_xlim([0,1]); axs[0].set_ylim([0,1])

axs[1].scatter(sobol_points[:, 0], sobol_points[:, 1], c="green")
axs[1].set_title("Sobol Sequence")
axs[1].set_xlim([0,1]); axs[1].set_ylim([0,1])

axs[2].scatter(halton_points[:, 0], halton_points[:, 1], c="orange")
axs[2].set_title("Halton Sequence")
axs[2].set_xlim([0,1]); axs[2].set_ylim([0,1])

plt.tight_layout()
plt.show()
