from dataclasses import dataclass
import numpy as np

@dataclass
class PtrData:
    frequency: np.ndarray   # w kHz
    amplitude: np.ndarray
    phase_deg: np.ndarray