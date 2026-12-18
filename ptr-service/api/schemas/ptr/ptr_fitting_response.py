from typing import List, Tuple
from pydantic import BaseModel

class PtrFittingResults(BaseModel):
    anisotropy: float
    k3: float
    k2: float
    alfa2: float
    r32: float
    kParallel: float
    r2Amp: float
    r2Phase: float
    res_norm: float


class PtrFittingResponse(BaseModel):
    hash: str
    results: PtrFittingResults