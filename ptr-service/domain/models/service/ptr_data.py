from dataclasses import dataclass
import numpy as np

@dataclass
class PtrData:
    frequency: np.ndarray   # w kHz
    experiment_amplitude: np.ndarray
    experiment_phase: np.ndarray