from typing import Protocol, Callable

import numpy as np

# Funkcja kosztu: (M, 3) punktów [log_k2, log_alfa2, log_r32] -> (M,) kosztów
CostFn = Callable[[np.ndarray], np.ndarray]

class StartPointsFinder(Protocol):
    def find(self, cost_fn: CostFn, lower: np.ndarray, upper: np.ndarray, n_best: int) -> np.ndarray:
        ...
