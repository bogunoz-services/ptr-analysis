from pydantic import BaseModel

Points = list[list[float]]   # [[x, y], ...]


class CurvePair(BaseModel):
    experiment: Points
    fit: Points


class PlatformFittingPayload(BaseModel):
    hash: str
    sample_name: str
    results: dict[str, float]
    amplitude: CurvePair
    phase: CurvePair