from domain.models.fitting import Fitting
from domain.ports.fitting_repository import FittingRepository
from domain.services.fitting_service import FittingService


class SqlAlchemyFittingService(FittingService):
    def __init__(self, fittings: FittingRepository):
        self._fittings = fittings

    # Hash to sha256 wejścia (plik + parametry), więc ten sam hash oznacza ten sam wynik.
    # Ponowny zapis jest pomijany, żeby powtórzone żądanie z ptr-service nie kończyło się błędem unikalności
    def save_fitting(self, fitting: Fitting) -> None:
        if self._fittings.get_by_hash(fitting.hash) is not None:
            return
        self._fittings.create(fitting)

    def get_fitting(self, fitting_hash: str) -> Fitting | None:
        return self._fittings.get_by_hash(fitting_hash)

    def list_fittings(self, filters: list[dict], sorting: list[dict], page_index: int, page_size: int) -> tuple[list[Fitting], int]:
        page_index = max(0, page_index)
        page_size = min(max(1, page_size), 50)
        return self._fittings.get_all(filters, sorting, page_index, page_size)

    def list_users(self) -> list[tuple[str, str, str | None]]:
        return self._fittings.get_users()
