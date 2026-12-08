from dataclasses import dataclass
import numpy as np

@dataclass
class ResidualPoints:
    log_k2: float
    log_alfa2: float
    log_r32: float
    logA: float
