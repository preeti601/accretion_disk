import numpy as np

def simulate_accretion_disk(
    r_min=1,
    r_max=100,
    n_points=200,
    time_steps=200,
    dt=0.01,
    viscosity=0.1
):
    r = np.linspace(r_min, r_max, n_points)
    dr = r[1] - r[0]

    sigma = np.exp(-((r - 30) ** 2) / 50)

    results = []

    for t in range(time_steps):
        sigma_new = sigma.copy()

        for i in range(1, n_points - 1):
            d2sigma = (sigma[i+1] - 2*sigma[i] + sigma[i-1]) / dr**2
            sigma_new[i] = sigma[i] + viscosity * dt * d2sigma

        sigma = sigma_new

        mdot = np.mean(sigma)
        luminosity = mdot * 1e38

        results.append({
            "time": t * dt,
            "luminosity": float(luminosity),
            "avg_density": float(np.mean(sigma))
        })

    return {
        "radius": r.tolist(),
        "final_density": sigma.tolist(),
        "time_series": results
    }