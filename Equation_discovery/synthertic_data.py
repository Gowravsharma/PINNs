import numpy as np

def burger_data(M = 3000, nx = 250, nt = 400, T = 0.5, L = 1.0, nu = 0.01 , noisy = True):
  x = np.linspace(0,L, nx)
  t = np.linspace(0, T, nt+1)

  dx = x[1] - x[0]
  dt = T/nt

  u = -np.sin(2*np.pi*x)
  us = [u.copy()]
  for k in range(nt):
    u_new = u.copy()
    # periodic indices
    for i in range(nx):
      im = (i - 1) % nx
      ip = (i + 1) % nx
      u_x = (u[ip] - u[im]) / (2*dx)
      u_xx = (u[ip] - 2*u[i] + u[im]) / (dx*dx)
      u_new[i] = u[i] - dt * u[i] * u_x + dt * nu * u_xx
    u = u_new
    us.append(u.copy())
  us = np.array(us)  # (nt+1, nx)
  t = np.linspace(0, T, nt+1)
  
  idx_t = np.random.randint(0, len(t), size=M)
  idx_x = np.random.randint(0, len(x), size=M)
  u_vals = [us[it, ix] for it, ix in zip(idx_t, idx_x)]
  data = np.stack([x[idx_x], t[idx_t], u_vals], axis=1)

  sigma = 0.01*(us.max() - us.min())
  data_noisy = data.copy()
  data_noisy[:,2] += np.random.normal(0, sigma, size = M)
  return data_noisy if noisy else data

def get_colloc_points(NC = 8000, L = 1.0, T = 0.5):
  colloc_x = np.random.uniform(0, L, size = NC)
  colloc_t = np.random.uniform(0,T, size = NC)
  colloc = np.stack([colloc_x, colloc_t], axis = 1)

  return colloc
