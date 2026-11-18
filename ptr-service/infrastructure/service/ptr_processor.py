import numpy as np

from domain.models.ptr_data import PtrData
from domain.models.ptr_parameters import PtrStartingParameters
from domain.models.ptr_result import PtrResult
from domain.methods.mulitilayer.corrections import correct_ptr_data
from domain.methods.mulitilayer.fitting import fit_ptr_3d


class PtrProcessor:
    def __init__(self):
        # Data
        self._data: PtrData = None
        self._config: PtrStartingParameters = None
        self._phase_units: str = "rad"

        # Methods
        self._phase_correction: float = 0.0
        self._starting_points_count: int = 1


    def process(self) -> PtrResult:
        self.apply_phase_correction()
        return self.build_and_fit()

    def load_data(self, data: PtrData) -> 'PtrProcessor':
        self._data = data
        return self

    def set_config(self, config: PtrStartingParameters) -> 'PtrProcessor':
        self._config = config
        return self

    def apply_phase_correction(self):
        return self

    def build_and_fit(self) -> PtrResult:
        """Build corrected data and run multi-start fitting."""

        freq_hz, amp, phase_deg = correct_ptr_data(
            self._data.frequency,
            self._data.amplitude,
            self._data.phase_deg
        )

        p0_expected = np.array([np.log10(8.0), np.log10(3.5e-6), np.log10(6.1e-8), 0.0, 0.0])
        return fit_ptr_3d(
            freq_hz=freq_hz,
            exp_amp=amp,
            exp_phase_deg=phase_deg,
            n_starts=self._starting_points_count,
            config=self._config,
            p0_expected=p0_expected
        )