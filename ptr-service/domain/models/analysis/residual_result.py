from dataclasses import dataclass

import numpy as np


@dataclass
class ResidualResult:
    calculated_amplitude: np.ndarray
    calculated_phase: np.ndarray

    k2: float
    alfa2: float
    r32: float
    a: float
