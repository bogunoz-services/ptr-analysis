from typing import Protocol

import numpy as np

from domain.models.analysis.residual_points import ResidualPoints
from domain.models.analysis.residual_result import ResidualResult
from domain.models.analysis.simulation_parameters import SimulationParameters
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.models.service.ptr_result import PtrResult


class PtrAnalysis(Protocol):
    # def ptr_residual(
    #     self,
    #     starting_points: ResidualPoints,
    #     frequency: np.ndarray,   # w kHz
    #     experiment_phases: np.ndarray,  # Deg
    #     experiment_amplitude: np.ndarray,
    #     ptr_configuration: PtrConfiguration
    # ) -> ResidualResult: ...
    #
    # def simulate_single_frequency(
    #     self,
    #     parameters: SimulationParameters,
    #     ptr_configuration: PtrConfiguration
    # ) -> complex: ...

    def ptr_analysis(
        self,
        frequency: np.ndarray,
        experiment_amplitude: np.ndarray,
        experiment_phase: np.ndarray, # Deg
        ptr_configuration: PtrConfiguration,
        n_starts: int = 20
    ) -> PtrResult: ...