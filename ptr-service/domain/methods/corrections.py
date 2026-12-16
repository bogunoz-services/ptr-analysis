import numpy as np


# Czyszczenie danych: sortowanie, zawinięcie fazy, iteracyjne usuwanie punktów odstających.
# Zwraca (frequency, amplitude, phase_deg, removed), gdzie removed to lista (f, z-score).
def clean_measurement(frequency, amplitude, phase_deg, z_threshold=5.0, max_removed_fraction=0.2):
    f = np.asarray(frequency, float)
    a = np.asarray(amplitude, float)
    p = np.asarray(phase_deg, float)

    # 1. Odrzucenie punktów niefizycznych i sortowanie po częstotliwości
    valid = np.isfinite(f) & np.isfinite(a) & np.isfinite(p) & (f > 0) & (a > 0)
    order = np.flatnonzero(valid)[np.argsort(f[valid])]
    f, a, p = f[order], a[order], p[order]

    # 2. Faza do (-180, 180]
    p = np.rad2deg(np.angle(np.exp(1j * np.deg2rad(p))))

    # 3. Iteracyjne usuwanie najgorszego punktu (log amplitudy i faza w funkcji log10 f)
    x, log_amplitude = np.log10(f), np.log(a)
    keep = np.ones(len(f), bool)
    removed = []
    # Limit usuwania: bez niego, na zaszumionych danych, filtr zjada kolejne punkty od brzegu
    while len(removed) < max_removed_fraction * len(f):
        z = np.maximum(_robust_z(x[keep], log_amplitude[keep], noise_floor=0.005),  # 0.5% amplitudy
                       _robust_z(x[keep], p[keep], noise_floor=0.3))                # 0.3 stopnia
        worst = int(np.argmax(z))
        if z[worst] <= z_threshold:
            break
        index = np.flatnonzero(keep)[worst]
        removed.append((float(f[index]), float(z[worst])))
        keep[index] = False

    return f[keep], a[keep], p[keep], removed


# Odchylenie każdego punktu od wielomianu 2. stopnia dopasowanego do sąsiadów (bez niego),
# w jednostkach odpornego sigma (MAD) z dolnym progiem szumu.
def _robust_z(x, y, noise_floor, half=3):
    n = len(y)
    residual = np.zeros(n)
    for i in range(n):
        idx = [j for j in range(max(0, i - half), min(n, i + half + 1)) if j != i]
        coefficients = np.polyfit(x[idx] - x[i], y[idx], 2)
        residual[i] = y[i] - coefficients[-1]
    sigma = max(1.4826 * np.median(np.abs(residual)), noise_floor)
    return np.abs(residual) / sigma