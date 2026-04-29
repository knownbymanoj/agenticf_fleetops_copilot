# Using SQLAlchemy async (recommended for FastAPI)
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL").replace(
    "postgresql://", "postgresql+asyncpg://"
)

engine = create_async_engine(
    DATABASE_URL, 
    echo=False,
    # asyncpg connection-level settings
    connect_args={
        "statement_cache_size": 0,      # required for PgBouncer transaction mode
        "command_timeout": 15,          # asyncpg: fail any single query after 15s
        "server_settings": {
            "statement_timeout": "14000",   # Postgres: kill server-side after 14s
        },
    },
    # SQLAlchemy pool settings
    pool_size=5,
    max_overflow=10,
    pool_timeout=20,        # max wait for a connection from the pool
    pool_pre_ping=True,     # discard stale connections
    pool_recycle=300,       # recycle connections every 5 min
)
async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

async def get_db():
    async with async_session() as session:
        yield session