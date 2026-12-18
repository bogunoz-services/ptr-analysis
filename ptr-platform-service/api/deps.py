from fastapi import Depends
from sqlalchemy.orm import Session

from domain.ports.fitting_repository import FittingRepository
from domain.services.fitting_service import FittingService
from infrastructure.database.connection import get_session
from infrastructure.repositories.sql_alchemy_fitting_repository import SqlAlchemyFittingRepository
from infrastructure.services.sql_alchemy_fitting_service import SqlAlchemyFittingService
from utils.token_reader import TokenReader


def get_token_reader() -> TokenReader:
    return TokenReader()


def get_fitting_repository(
    session: Session = Depends(get_session),
) -> FittingRepository:
    return SqlAlchemyFittingRepository(session)


def get_fitting_service(
    fittings: FittingRepository = Depends(get_fitting_repository),
) -> FittingService:
    return SqlAlchemyFittingService(fittings=fittings)
