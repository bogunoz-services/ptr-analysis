import time

from sqlalchemy.exc import DBAPIError

from infrastructure.database.connection import engine
from infrastructure.models.base import Base

# Import rejestruje tabelę w Base.metadata, bez niego create_all jej nie utworzy
from infrastructure.models.fitting import FittingORM  # noqa: F401


def init_database(retries: int = 15, delay: float = 2.0) -> None:
    print("1. INIT DATABASE", flush=True)

    for attempt in range(1, retries + 1):
        try:
            Base.metadata.create_all(engine)
            print("2. TABLES CREATED", flush=True)
            return
        except DBAPIError:
            if attempt == retries:
                raise
            time.sleep(delay)
