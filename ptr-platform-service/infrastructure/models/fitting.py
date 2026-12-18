from datetime import datetime, timezone

from sqlalchemy import JSON, String
from sqlalchemy.orm import Mapped, mapped_column

from infrastructure.models.base import Base
from infrastructure.models.types import UTCDateTime


class FittingORM(Base):
    __tablename__ = "fittings"

    id: Mapped[int] = mapped_column(primary_key=True)
    hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    sample_name: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=lambda: datetime.now(timezone.utc), index=True)

    user_uid: Mapped[str] = mapped_column(String(128), index=True)
    user_name: Mapped[str]
    user_avatar_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    anisotropy: Mapped[float]
    k3: Mapped[float]
    k2: Mapped[float]
    alfa2: Mapped[float]
    r32: Mapped[float]
    k_parallel: Mapped[float]
    r2_amp: Mapped[float]
    r2_phase: Mapped[float]
    res_norm: Mapped[float]

    # Krzywe jako JSON: [[f, wartość], ...]. Nie filtrujemy po nich, więc osobna tabela punktów nie jest potrzebna
    amplitude_experiment: Mapped[list] = mapped_column(JSON)
    amplitude_fit: Mapped[list] = mapped_column(JSON)
    phase_experiment: Mapped[list] = mapped_column(JSON)
    phase_fit: Mapped[list] = mapped_column(JSON)
