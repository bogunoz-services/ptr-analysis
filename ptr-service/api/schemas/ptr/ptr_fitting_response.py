from typing import List, Tuple
from pydantic import BaseModel

class PtrFittingResponse(BaseModel):
    norm_amplitude_data: List[List[Tuple[float, float]]]
    phase_data: List[List[Tuple[float, float]]]
    results: dict