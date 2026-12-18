from dataclasses import dataclass
from datetime import datetime

Points = list[list[float]]   # [[x, y], ...]


@dataclass
class Fitting:
    id: int | None
    hash: str                 # sha256 wejścia liczony przez ptr-service, publiczny identyfikator wyniku
    sample_name: str
    created_at: datetime | None

    # Autor wyniku (z tokenu Firebase przekazanego przez ptr-service)
    user_uid: str
    user_name: str
    user_avatar_url: str | None

    # Wyniki dopasowania
    anisotropy: float
    k3: float
    k2: float
    alfa2: float
    r32: float
    k_parallel: float
    r2_amp: float
    r2_phase: float
    res_norm: float

    # Krzywe do wykresów (oś x: częstotliwość w Hz)
    amplitude_experiment: Points
    amplitude_fit: Points
    phase_experiment: Points
    phase_fit: Points
