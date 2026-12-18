from datetime import datetime

from pydantic import BaseModel

from api.schemas.fitting.save_fitting_request import CurvePair, FittingResults


class FittingUser(BaseModel):
    uid: str
    display_name: str
    avatar_url: str | None


class FittingResponse(BaseModel):
    hash: str
    sample_name: str
    created_at: datetime
    user: FittingUser
    results: FittingResults
    amplitude: CurvePair
    phase: CurvePair
