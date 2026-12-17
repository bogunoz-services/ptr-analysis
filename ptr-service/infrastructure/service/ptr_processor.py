import numpy as np

from domain.methods.corrections import clean_measurement
from domain.models.service.ptr_data import PtrData
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.models.service.ptr_result import PtrResult
from domain.ports.ptr_analysis import PtrAnalysis


class PtrProcessor:

    def __init__(self):
        self._data: PtrData | None = None
        self._ptr_configuration: PtrConfiguration | None = None
        self._n_starts: int = 3
        self._ptr_analysis: PtrAnalysis | None = None
        # Próg z-score usuwania punktów odstających; None wyłącza usuwanie.
        # Uwaga: filtr porównuje punkt z wielomianem z sąsiadów, więc na brzegu pasma (100-600 kHz),
        # gdzie faza szybko się zagina, potrafi usunąć prawdziwy sygnał warstwy
        self._outlier_threshold: float | None = 5.0

        # Punkty usunięte przy ostatnim process(): lista (częstotliwość, z-score)
        self.removed_points: list[tuple[float, float]] = []

    def load_data(self, data: PtrData) -> 'PtrProcessor':
        self._data = data
        return self

    def set_ptr_configuration(self, config: PtrConfiguration) -> 'PtrProcessor':
        self._ptr_configuration = config
        return self

    # Analiza dostaje finder w konstruktorze, więc to ona jest tu wstrzykiwana
    # (wcześniej _ptr_analysis nigdy nie był ustawiany, a _start_finder nigdzie nie trafiał)
    def set_ptr_analysis(self, ptr_analysis: PtrAnalysis) -> 'PtrProcessor':
        self._ptr_analysis = ptr_analysis
        return self

    def set_outlier_threshold(self, threshold: float | None) -> 'PtrProcessor':
        self._outlier_threshold = threshold
        return self

    def set_n_starts(self, n_starts: int) -> 'PtrProcessor':
        self._n_starts = n_starts
        return self

    def process(self) -> PtrResult:
        if self._data is None or self._ptr_configuration is None or self._ptr_analysis is None:
            raise ValueError("Przed process() ustaw dane, konfigurację i analizę")

        frequency, experiment_amplitude, experiment_phase, self.removed_points = clean_measurement(
            self._data.frequency,
            self._data.experiment_amplitude,
            self._data.experiment_phase,
            z_threshold=self._outlier_threshold if self._outlier_threshold is not None else np.inf,
        )

        return self._ptr_analysis.ptr_analysis(
            frequency=frequency,
            experiment_amplitude=experiment_amplitude,
            experiment_phase=experiment_phase,
            n_starts=self._n_starts,
        )