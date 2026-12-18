from datetime import datetime

from pydantic import BaseModel

from api.schemas.fitting.fitting_response import FittingUser
from api.schemas.fitting.save_fitting_request import FittingResults


# Wiersz tabeli: wyniki bez krzywych (krzywe pobiera GET /{fitting_hash} po wybraniu wiersza)
class FittingListItem(BaseModel):
    hash: str
    sample_name: str
    created_at: datetime
    user: FittingUser
    results: FittingResults


class ListFittingsResponse(BaseModel):
    items: list[FittingListItem]
    total: int
    page_index: int
    page_size: int
