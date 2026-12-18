from pydantic import BaseModel, Field, field_validator

# Filtry jak w list-measurements z data-platform-service: [{"id": ..., "value": ...}]
#  time: {"from": ISO, "to": ISO}, sample: tekst (fragment nazwy), user: uid,
#  k2 / r32 / r2Amp / r2Phase / resNorm: {"min": liczba, "max": liczba}
ALLOWED_FILTERS = {"time", "sample", "user", "k2", "r32", "r2Amp", "r2Phase", "resNorm"}


class ListFittingsRequest(BaseModel):
    filters: list[dict] = Field(default_factory=list)
    page_index: int = Field(default=0, ge=0)
    page_size: int = Field(default=10, gt=0, le=50)

    @field_validator("filters")
    @classmethod
    def validate_filters(cls, filters: list[dict]):
        for f in filters:
            filter_id = f.get("id")
            if filter_id not in ALLOWED_FILTERS:
                raise ValueError(f"Unsupported filter: {filter_id}")
        return filters
