from dataclasses import dataclass
import numpy as np

@dataclass
class PtrResult:
    # Residual
    k2: float
    k_parallel: float
    alfa2: float
    r32: float
    residual_norm: float
    amplitude: np.ndarray
    phase: np.ndarray
    r2_amp: float
    r2_phase: float



    # Config
    k3: float
    anisotropy: float
    experiment_amplitude: np.ndarray
    experiment_phase: np.ndarray
    frequency: np.ndarray