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