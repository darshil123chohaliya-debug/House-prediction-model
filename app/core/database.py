import sqlite3
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import DB_PATH

logger = logging.getLogger(__name__)


class DatabaseError(Exception):
    """Raised when a database operation fails safely."""


def _resolve_db_path(db_path: Optional[Path] = None) -> Path:
    path = Path(db_path) if db_path is not None else Path(DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection(db_path: Optional[Path] = None):
    resolved = _resolve_db_path(db_path)
    conn = None
    try:
        conn = sqlite3.connect(str(resolved), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        logger.exception("SQLite error: %s", exc)
        raise DatabaseError("A database error occurred. Please try again.") from exc
    finally:
        if conn is not None:
            conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create users and Indian real estate predictions tables automatically."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                property_label TEXT DEFAULT '',
                state TEXT NOT NULL,
                city TEXT NOT NULL,
                locality TEXT NOT NULL,
                bhk_no INTEGER NOT NULL,
                bhk_or_rk TEXT NOT NULL,
                square_ft REAL NOT NULL,
                posted_by TEXT NOT NULL,
                rera INTEGER NOT NULL,
                ready_to_move INTEGER NOT NULL,
                resale INTEGER NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                predicted_price_lacs REAL NOT NULL,
                predicted_price_inr REAL NOT NULL,
                price_per_sqft REAL NOT NULL,
                model_name TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_predictions_user_created
            ON predictions (user_id, created_at DESC);
            """
        )


def create_user(
    full_name: str,
    email: str,
    password_hash: str,
    db_path: Optional[Path] = None,
) -> Optional[int]:
    created_at = datetime.now(timezone.utc).isoformat()
    normalized_email = email.strip().lower()
    try:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (full_name.strip(), normalized_email, password_hash, created_at),
            )
            return int(cursor.lastrowid)
    except DatabaseError as exc:
        if isinstance(exc.__cause__, sqlite3.IntegrityError):
            return None
        raise


def get_user_by_email(email: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    normalized_email = email.strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, password_hash, created_at FROM users WHERE LOWER(email) = ?;",
            (normalized_email,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, full_name, email, created_at FROM users WHERE id = ?;",
            (int(user_id),),
        ).fetchone()
    return dict(row) if row else None


def save_prediction(
    user_id: int,
    inputs: Dict[str, Any],
    predicted_price_lacs: float,
    predicted_price_inr: float,
    price_per_sqft: float,
    property_label: str = "",
    model_name: str = "",
    db_path: Optional[Path] = None,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                user_id, property_label, state, city, locality,
                bhk_no, bhk_or_rk, square_ft, posted_by,
                rera, ready_to_move, resale, latitude, longitude,
                predicted_price_lacs, predicted_price_inr, price_per_sqft,
                model_name, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                int(user_id),
                (property_label or "").strip()[:120],
                str(inputs["state"]),
                str(inputs["city"]),
                str(inputs["locality"]),
                int(inputs["bhk_no"]),
                str(inputs["bhk_or_rk"]),
                float(inputs["square_ft"]),
                str(inputs["posted_by"]),
                int(inputs["rera"]),
                int(inputs["ready_to_move"]),
                int(inputs["resale"]),
                float(inputs["latitude"]),
                float(inputs["longitude"]),
                float(predicted_price_lacs),
                float(predicted_price_inr),
                float(price_per_sqft),
                str(model_name)[:80],
                created_at,
            ),
        )
        return int(cursor.lastrowid)


def get_user_predictions(
    user_id: int,
    limit: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    query = """
        SELECT id, user_id, property_label, state, city, locality,
               bhk_no, bhk_or_rk, square_ft, posted_by,
               rera, ready_to_move, resale, latitude, longitude,
               predicted_price_lacs, predicted_price_inr, price_per_sqft,
               model_name, created_at
        FROM predictions
        WHERE user_id = ?
        ORDER BY created_at DESC, id DESC
    """
    params: List[Any] = [int(user_id)]
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]


def get_user_prediction_by_id(
    prediction_id: int,
    user_id: int,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ? AND user_id = ?;",
            (int(prediction_id), int(user_id)),
        ).fetchone()
    return dict(row) if row else None


def delete_user_prediction(
    prediction_id: int,
    user_id: int,
    db_path: Optional[Path] = None,
) -> bool:
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?;",
            (int(prediction_id), int(user_id)),
        )
        return cursor.rowcount > 0


def get_user_stats(user_id: int, db_path: Optional[Path] = None) -> Dict[str, Any]:
    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT COUNT(*) AS total_count,
                   AVG(predicted_price_inr) AS avg_inr,
                   MAX(predicted_price_inr) AS max_inr,
                   MIN(predicted_price_inr) AS min_inr,
                   AVG(price_per_sqft) AS avg_ppsqft
            FROM predictions
            WHERE user_id = ?;
            """,
            (int(user_id),),
        ).fetchone()
        latest = conn.execute(
            """
            SELECT id, predicted_price_inr, predicted_price_lacs, price_per_sqft,
                   city, locality, bhk_no, bhk_or_rk, property_label, created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1;
            """,
            (int(user_id),),
        ).fetchone()

    return {
        "total_count": int(agg["total_count"] or 0),
        "avg_inr": float(agg["avg_inr"]) if agg["avg_inr"] is not None else 0.0,
        "max_inr": float(agg["max_inr"]) if agg["max_inr"] is not None else 0.0,
        "min_inr": float(agg["min_inr"]) if agg["min_inr"] is not None else 0.0,
        "avg_ppsqft": float(agg["avg_ppsqft"]) if agg["avg_ppsqft"] is not None else 0.0,
        "latest": dict(latest) if latest else None,
    }
