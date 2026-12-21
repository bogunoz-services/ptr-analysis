from datetime import datetime

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from domain.models.fitting import Fitting
from domain.ports.fitting_repository import FittingRepository
from infrastructure.models.fitting import FittingORM


# id filtra -> kolumna dla filtrów zakresowych {"min", "max"}
RANGE_COLUMNS = {
    "k2": FittingORM.k2,
    "r32": FittingORM.r32,
    "r2Amp": FittingORM.r2_amp,
    "r2Phase": FittingORM.r2_phase,
    "resNorm": FittingORM.res_norm,
}


# id sortowania -> kolumna; lower, bo SQLite (tryb lokalny) stawia wielkie litery przed małymi, a MySQL nie
SORT_COLUMNS = {
    **RANGE_COLUMNS,
    "time": FittingORM.created_at,
    "sampleName": func.lower(FittingORM.sample_name),
    "user": func.lower(FittingORM.user_name),
    "anisotropyRatio": FittingORM.anisotropy,
    "k3": FittingORM.k3,
    "kParallel": FittingORM.k_parallel,
}


# id na końcu daje stałą kolejność przy równych wartościach, inaczej wiersze powtarzałyby się na stronach
def _build_order(sorting: list[dict]) -> list:
    order = [
        SORT_COLUMNS[s["id"]].desc() if s["desc"] else SORT_COLUMNS[s["id"]].asc()
        for s in sorting
    ]
    return [*order, FittingORM.created_at.desc(), FittingORM.id.desc()]


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_conditions(filters: list[dict]) -> list:
    conditions = []
    for f in filters:
        field_id = f.get("id")
        value = f.get("value")

        if field_id == "time" and value:
            # datetime, a nie tekst: UTCDateTime przelicza strefę tylko dla obiektów datetime
            if value.get("from"):
                conditions.append(FittingORM.created_at >= datetime.fromisoformat(value["from"]))
            if value.get("to"):
                conditions.append(FittingORM.created_at <= datetime.fromisoformat(value["to"]))

        elif field_id == "sample" and isinstance(value, str) and value.strip():
            conditions.append(FittingORM.sample_name.ilike(f"%{_escape_like(value.strip())}%", escape="\\"))

        elif field_id == "user" and isinstance(value, str) and value:
            conditions.append(FittingORM.user_uid == value)

        elif field_id in RANGE_COLUMNS and value:
            column = RANGE_COLUMNS[field_id]
            if value.get("min") is not None:
                conditions.append(column >= value["min"])
            if value.get("max") is not None:
                conditions.append(column <= value["max"])

    return conditions


def _to_domain(orm: FittingORM) -> Fitting:
    return Fitting(
        id=orm.id,
        hash=orm.hash,
        sample_name=orm.sample_name,
        created_at=orm.created_at,
        user_uid=orm.user_uid,
        user_name=orm.user_name,
        user_avatar_url=orm.user_avatar_url,
        anisotropy=orm.anisotropy,
        k3=orm.k3,
        k2=orm.k2,
        alfa2=orm.alfa2,
        r32=orm.r32,
        k_parallel=orm.k_parallel,
        r2_amp=orm.r2_amp,
        r2_phase=orm.r2_phase,
        res_norm=orm.res_norm,
        amplitude_experiment=orm.amplitude_experiment,
        amplitude_fit=orm.amplitude_fit,
        phase_experiment=orm.phase_experiment,
        phase_fit=orm.phase_fit,
    )


def _to_orm(model: Fitting) -> FittingORM:
    return FittingORM(
        id=model.id,
        hash=model.hash,
        sample_name=model.sample_name,
        user_uid=model.user_uid,
        user_name=model.user_name,
        user_avatar_url=model.user_avatar_url,
        anisotropy=model.anisotropy,
        k3=model.k3,
        k2=model.k2,
        alfa2=model.alfa2,
        r32=model.r32,
        k_parallel=model.k_parallel,
        r2_amp=model.r2_amp,
        r2_phase=model.r2_phase,
        res_norm=model.res_norm,
        amplitude_experiment=model.amplitude_experiment,
        amplitude_fit=model.amplitude_fit,
        phase_experiment=model.phase_experiment,
        phase_fit=model.phase_fit,
    )


class SqlAlchemyFittingRepository(FittingRepository):
    def __init__(self, session: Session):
        self._session = session

    def get_by_hash(self, fitting_hash: str) -> Fitting | None:
        orm = self._session.scalar(select(FittingORM).where(FittingORM.hash == fitting_hash))
        if not orm:
            return None
        return _to_domain(orm)

    # Bez sortowania najnowsze na górze, jak lista pomiarów w data-platform-service
    def get_all(self, filters: list[dict], sorting: list[dict], page_index: int, page_size: int) -> tuple[list[Fitting], int]:
        # Najpierw same id: sortowanie całych wierszy z krzywymi (JSON) może przekroczyć bufor sortowania MySQL
        stmt = select(FittingORM.id)
        count_stmt = select(func.count()).select_from(FittingORM)

        conditions = _build_conditions(filters)
        if conditions:
            stmt = stmt.where(and_(*conditions))
            count_stmt = count_stmt.where(and_(*conditions))

        total = self._session.scalar(count_stmt) or 0

        ids = self._session.scalars(
            stmt
            .order_by(*_build_order(sorting))
            .offset(page_index * page_size)
            .limit(page_size)
        ).all()

        rows = {
            row.id: row
            for row in self._session.scalars(select(FittingORM).where(FittingORM.id.in_(ids)))
        }
        return [_to_domain(rows[id_]) for id_ in ids], total

    # Autorzy wyników do listy wyboru w filtrze (jeden wpis na użytkownika, z najnowszą nazwą)
    def get_users(self) -> list[tuple[str, str, str | None]]:
        latest = (
            select(FittingORM.user_uid, func.max(FittingORM.id).label("id"))
            .group_by(FittingORM.user_uid)
            .subquery()
        )
        rows = self._session.execute(
            select(FittingORM.user_uid, FittingORM.user_name, FittingORM.user_avatar_url)
            .join(latest, FittingORM.id == latest.c.id)
            .order_by(FittingORM.user_name)
        ).all()
        return [(row.user_uid, row.user_name, row.user_avatar_url) for row in rows]

    def create(self, fitting: Fitting) -> None:
        self._session.add(_to_orm(fitting))
