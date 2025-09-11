import numpy as np
def burger_data(M=3000, nx=250, nt=None, T=0.5, L=1.0, nu=0.01, noisy=True, clip_vals=None):
    """Stable Burgers data generator.

    Returns
    -------
    data : np.ndarray, shape (M,3)
        Columns are [x, t, u]

    Parameters
    ----------
    M : int
        Number of random sample points to draw from the space-time solution.
    nx : int
        Number of grid points in space.
    nt : int | None
        Number of time steps for the explicit solver. If None, it's chosen from
        a stability heuristic using CFL and diffusion limits.
    T, L : float
        Final time and domain length.
    nu : float
        Viscosity.
    noisy : bool
        Add Gaussian noise to sampled u values.
    clip_vals : tuple | None
        If set, clip u_new each timestep to this (min, max) range.
    """
    x = np.linspace(0, L, nx, endpoint=False, dtype=np.float64)
    dx = x[1] - x[0]

    # initial condition (bounded)
    u0 = -np.sin(2 * np.pi * x).astype(np.float64)
    max_u0 = np.max(np.abs(u0))

    # stability-based nt selection
    if nt is None:
        cfl_conv = 0.2
        cfl_diff = 0.25
        max_u0 = max(max_u0, 1e-12)
        dt_conv = cfl_conv * dx / max_u0
        dt_diff = cfl_diff * dx * dx / max(1e-12, nu)
        dt = min(dt_conv, dt_diff)
        nt = max(1, int(np.ceil(T / dt)))
    else:
        dt = T / nt

    # Recompute dt so the final time matches exactly
    dt = float(T) / float(nt)

    # quick warning if dt seems large relative to stability limits
    dt_conv_limit = dx / max(1e-12, np.max(np.abs(u0)))
    dt_diff_limit = dx * dx / (2.0 * max(1e-12, nu))
    if dt > 1.1 * min(dt_conv_limit, dt_diff_limit):
        print(f"[warning] chosen dt={dt:.3e} may be unstable. conv_limit={dt_conv_limit:.3e}, diff_limit={dt_diff_limit:.3e}")

    u = u0.copy()
    us = [u.copy()]

    for k in range(nt):
        u_ip = np.roll(u, -1)
        u_im = np.roll(u, 1)

        u_x = (u_ip - u_im) / (2.0 * dx)
        u_xx = (u_ip - 2.0 * u + u_im) / (dx * dx)

        u_new = u - dt * (u * u_x) + dt * nu * u_xx

        if clip_vals is not None:
            u_new = np.clip(u_new, clip_vals[0], clip_vals[1])

        if not np.all(np.isfinite(u_new)):
            print(f"Non-finite encountered at step {k}. Aborting. Try reducing dt or increasing nu.")
            print("u stats before step: min, max, mean=", np.nanmin(u), np.nanmax(u), np.nanmean(u))
            raise RuntimeError("Non-finite values in Burgers solver.")

        u = u_new
        us.append(u.copy())

    us = np.array(us)  # shape: (nt+1, nx)
    times = np.linspace(0, T, nt + 1, endpoint=True, dtype=np.float64)

    # sample M random space-time points uniformly
    idx_t = np.random.randint(0, len(times), size=M)
    idx_x = np.random.randint(0, len(x), size=M)
    u_vals = us[idx_t, idx_x]

    data = np.stack([x[idx_x].astype(np.float32), times[idx_t].astype(np.float32), u_vals.astype(np.float32)], axis=1)

    if noisy:
        sigma = 0.01 * (us.max() - us.min())
        data[:, 2] += np.random.normal(0.0, sigma, size=M).astype(np.float32)

    return data


def get_colloc_points(NC=8000, L=1.0, T=0.5):
    """Uniform random collocation points in space-time for residual computation."""
    colloc_x = np.random.uniform(0.0, L, size=NC).astype(np.float32)
    colloc_t = np.random.uniform(0.0, T, size=NC).astype(np.float32)
    colloc = np.stack([colloc_x, colloc_t], axis=1)
    if not np.all(np.isfinite(colloc)):
        raise RuntimeError("Collocation points contain non-finite values")
    return colloc
