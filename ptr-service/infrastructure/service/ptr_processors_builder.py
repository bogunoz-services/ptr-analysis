from pathlib import Path

import numpy as np

from domain.models.service.ptr_data import PtrData
from domain.models.service.ptr_parameters import PtrConfiguration
from infrastructure.service.ptr_processor import PtrProcessor


class PtrProcessorBuilder:
    def __init__(self):
        self._processor = PtrProcessor()

    def build(self) -> PtrProcessor:
        return self._processor

    def load_dat_file(self, file_path: str, sample_name: str = "test") -> 'PtrProcessorBuilder':
        file_path = Path(file_path)

        # wczytaj tekst i zamień przecinki dziesiętne na kropki
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().replace(',', '.')

        from io import StringIO

        data = np.loadtxt(
            StringIO(content),
            skiprows=0,
            comments='#',
            usecols=(0, 1, 2)
        )

        frequency = data[:, 0]
        amplitude = data[:, 1]
        phase_deg = data[:, 2]

        data = PtrData(
            frequency=frequency,
            amplitude=amplitude,
            phase_deg=phase_deg,
        )

        self._processor.load_data(data)
        return self

    def load_dat_data(
            self,
            file_source,
    ) -> 'PtrProcessorBuilder':

        try:
            source = file_source.file if hasattr(file_source, "file") else file_source

            data = np.loadtxt(
                source,
                skiprows=0,
                delimiter=None,
                comments='#',
                usecols=(0, 1, 2)
            )

        except Exception as e:
            raise ValueError(f"File error: {e}")

        ptr_data = PtrData(
            frequency=data[:, 0],
            amplitude=data[:, 1],
            phase_deg=data[:, 2],
        )

        self._processor.load_data(ptr_data)

        return self

    def set_starting_point_count(self, count: int) -> 'PtrProcessorBuilder':
        self._processor._starting_points_count = count
        return self

    def load_config(self, config: PtrConfiguration) -> 'PtrProcessorBuilder':
        self._processor.set_config(config)
        return self

    def apply_phase_correction(self, delta_deg: float) -> 'PtrProcessorBuilder':
        self._processor._phase_correction = delta_deg
        return self

