import numpy as np


# Impedancja cieplna na górnej powierzchni pojedynczej warstwy.
def thermal_impedance_layer(z_load: float, sigma: float, k: float, thickness: float):
    t = np.tanh(sigma * thickness)
    y = k * sigma
    return (z_load + t / y) / (1.0 + y * t * z_load)
