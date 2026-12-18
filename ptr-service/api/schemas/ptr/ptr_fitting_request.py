from typing import Literal

from pydantic import BaseModel
from fastapi import UploadFile

class PtrFittingRequest(BaseModel):
    l1: float
    k1: float
    alfa1: float
    l2: float
    rhoc2: float
    alfa3: float
    k3: float
    r21: float
    d_pump: float
    Q: float
    anisotropy: float
    weight: float

    sample_name: str
    file: UploadFile
    n_start: int

    already_normalized: bool = True
    frequency_unit: Literal["Hz", "kHz", "MHz"] = "kHz"
    max_frequency: float | None = 600e3  # [Hz], powyżej ~600 kHz sygnał jest zaszumiony
    outlier_threshold: float | None = None  # None: bez usuwania punktów (filtr wycinał pasmo warstwy)