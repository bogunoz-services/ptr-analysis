from dataclasses import dataclass

import numpy as np


@dataclass
class SimulationParameters:
    omega: np.ndarray
    k2: float
    alfa2: float
    r32: float
