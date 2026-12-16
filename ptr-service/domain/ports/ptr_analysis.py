from typing import Protocol

import numpy as np

from domain.models.analysis.residual_points import ResidualPoints
from domain.models.analysis.residual_result import ResidualResult
from domain.models.analysis.simulation_parameters import SimulationParameters
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.models.service.ptr_result import PtrResult


class PtrAnalysis(Protocol):
    def ptr_analysis(
        self,
        frequency: np.ndarray,
        experiment_amplitude: np.ndarray,
        experiment_phase: np.ndarray, # Deg
        n_starts: int = 20
    ) -> PtrResult: ...