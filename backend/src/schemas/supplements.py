from pydantic import BaseModel, ConfigDict, Field


class SupplementEntry(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=64)
    break_force_n: float = Field(gt=0, le=5000)


class SupplementCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    entries: list[SupplementEntry] = Field(min_length=1, max_length=5000)


class SupplementInfo(BaseModel):
    run_id: int
    supplemented: list[str]
    release: dict
