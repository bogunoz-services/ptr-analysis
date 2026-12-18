import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import sessionmaker, Session

env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(env_path)


def _database_url() -> URL:
    # DATABASE_URL ma pierwszeństwo, np. sqlite:////Users/x/Library/Application Support/app/data.db
    # (tryb lokalny w aplikacji desktopowej). Bez niej: MySQL ze zmiennych DB_* (serwer, Docker).
    if os.environ.get("DATABASE_URL"):
        return make_url(os.environ["DATABASE_URL"])

    return URL.create(
        "mysql+mysqlconnector",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ.get("DB_PORT", "3306")),
        database=os.environ["DB_NAME"],
    )


def _create_engine(url: URL):
    if url.get_backend_name() != "sqlite":
        return create_engine(url, pool_pre_ping=True)

    if url.database and url.database != ":memory:":
        Path(url.database).parent.mkdir(parents=True, exist_ok=True)

    # FastAPI wykonuje endpointy synchroniczne w wątkach puli
    sqlite_engine = create_engine(url, connect_args={"check_same_thread": False})

    @event.listens_for(sqlite_engine, "connect")
    def _sqlite_pragmas(dbapi_connection, _):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")    # SQLite domyślnie ignoruje klucze obce
        cursor.execute("PRAGMA journal_mode=WAL")   # odczyty nie blokują zapisów pomiarów
        cursor.close()

    return sqlite_engine


DATABASE_URL = _database_url()
engine = _create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_session():
    session: Session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
