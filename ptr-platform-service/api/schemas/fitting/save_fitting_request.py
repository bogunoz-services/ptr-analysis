from pydantic import BaseModel, Field

Points = list[list[float]]   # [[x, y], ...]


class CurvePair(BaseModel):
    experiment: Points
    fit: Points


# Nazwy pól jak w PtrFittingResults z ptr-service
class FittingResults(BaseModel):
    anisotropy: float
    k3: float
    k2: float
    alfa2: float
    r32: float
    kParallel: float
    r2Amp: float
    r2Phase: float
    res_norm: float


# Kształt jak PlatformFittingPayload z ptr-service
class SaveFittingRequest(BaseModel):
    hash: str = Field(min_length=64, max_length=64)
    sample_name: str = Field(min_length=1)
    results: FittingResults
    amplitude: CurvePair
    phase: CurvePair
