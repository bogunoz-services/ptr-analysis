from pathlib import Path
from typing import BinaryIO

from domain.methods.ptr_data_reader import read_ptr_dat, parse_ptr_dat, normalize_by_reference
from domain.models.service.ptr_data import PtrData
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.ports.start_points import StartPointsFinder
from infrastructure.ptr.bayesian_start_point_finder import BayesianStartPointFinder
from infrastructure.ptr.multilayer_ptr_analysis import MultilayerPtrAnalysis
from infrastructure.service.ptr_processor import PtrProcessor


class PtrProcessorBuilder:
    def __init__(self):
        self._processor = PtrProcessor()
        self._start_finder: StartPointsFinder = BayesianStartPointFinder()
        self._normalized_by_reference = False
        self._ptr_config = PtrConfiguration()

    def build(self) -> PtrProcessor:
        # Analiza składana na końcu, bo potrzebuje startu finder'a ustawionego wcześniej
        self._processor.set_ptr_analysis(MultilayerPtrAnalysis(
            self._start_finder, normalized_by_reference=self._normalized_by_reference, ptr_configuration=self._ptr_config))
        return self._processor

    # file_path: plik próbki. reference_path: plik próbki referencyjnej (jeśli podany,
    # dane są dzielone przez referencję, a model dostaje czynnik sqrt(f))
    # max_frequency [Hz]: punkty powyżej są odrzucane (powyżej ~600 kHz sygnał próbki jest zaszumiony)
    def load_data_from_file(self, file_path: str, reference_path: str | None = None, already_normalized: bool = False,
                            frequency_unit: str = "kHz", max_frequency: float | None = None) -> 'PtrProcessorBuilder':
        reference = read_ptr_dat(Path(reference_path), frequency_unit) if reference_path is not None else None
        return self._load_measurement(read_ptr_dat(Path(file_path), frequency_unit), reference,
                                      already_normalized, max_frequency)

    # Jak load_data_from_file, ale dla zawartości pliku, a nie ścieżki (np. pliku przesłanego w requeście API).
    # file_source / reference_source: bajty, tekst albo obiekt z metodą read() (np. UploadFile.file)
    def load_dat_data(self, file_source: bytes | str | BinaryIO, reference_source: bytes | str | BinaryIO | None = None,
                      already_normalized: bool = False, frequency_unit: str = "kHz",
                      max_frequency: float | None = None, file_name: str = "przesłany plik") -> 'PtrProcessorBuilder':
        sample = parse_ptr_dat(_read_content(file_source), frequency_unit, source_name=file_name)
        reference = (parse_ptr_dat(_read_content(reference_source), frequency_unit, source_name="plik referencyjny")
                     if reference_source is not None else None)
        return self._load_measurement(sample, reference, already_normalized, max_frequency)

    # Wspólna część obu metod wczytywania: normalizacja referencją, przycięcie pasma, przekazanie do procesora
    def _load_measurement(self, sample, reference, already_normalized: bool,
                          max_frequency: float | None) -> 'PtrProcessorBuilder':
        frequency, amplitude, phase_deg = sample

        self._normalized_by_reference = already_normalized or reference is not None
        if reference is not None:
            frequency, amplitude, phase_deg = normalize_by_reference((frequency, amplitude, phase_deg), reference)

        if max_frequency is not None:
            keep = frequency <= max_frequency
            frequency, amplitude, phase_deg = frequency[keep], amplitude[keep], phase_deg[keep]

        self._processor.load_data(PtrData(
            frequency=frequency,
            experiment_amplitude=amplitude,
            experiment_phase=phase_deg,
        ))
        return self

    def configure_start_finder(self, finder: StartPointsFinder | None = None) -> 'PtrProcessorBuilder':
        self._start_finder = finder or BayesianStartPointFinder()
        return self

    # None wyłącza usuwanie punktów odstających
    def set_outlier_threshold(self, threshold: float | None) -> 'PtrProcessorBuilder':
        self._processor.set_outlier_threshold(threshold)
        return self

    def set_number_of_starts(self, n: int) -> 'PtrProcessorBuilder':
        self._processor.set_n_starts(n)
        return self

    def load_ptr_starting_configuration(self, ptr_configuration: PtrConfiguration) -> 'PtrProcessorBuilder':
        self._ptr_config = ptr_configuration
        self._processor.set_ptr_configuration(ptr_configuration)
        return self

# Zawartość źródła danych: bajty/tekst bez zmian, a z obiektu plikowego czytamy od początku
def _read_content(source: bytes | str | BinaryIO) -> bytes | str:
    if isinstance(source, (bytes, str)):
        return source
    if hasattr(source, "seek"):
        source.seek(0)
    return source.read()
