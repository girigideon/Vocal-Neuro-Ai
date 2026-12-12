"""
VocalNeuro AI - Database Layer
SQLite database operations with parameterization, safe migrations,
user credential hashing, and screening history management.
"""

import os
import sqlite3
import json
import uuid
import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "vocalneuro.db"

def get_db_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

def init_db():
    """Initializes tables and indexes if they do not exist."""
    conn = get_db_connection()
    with conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """)

        conn.execute("""
        CREATE TABLE IF NOT EXISTS screenings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            reference_code TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            original_filename TEXT NOT NULL,
            category_id INTEGER NOT NULL,
            category_title TEXT NOT NULL,
            category_badge TEXT NOT NULL,
            model_class TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            parkinsons_probability REAL NOT NULL,
            healthy_probability REAL NOT NULL,
            instability_score REAL NOT NULL,
            duration_seconds REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            summary_statement TEXT NOT NULL,
            features_json TEXT NOT NULL,
            top_biomarkers_json TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """)

        conn.execute("CREATE INDEX IF NOT EXISTS idx_screenings_user ON screenings(user_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_screenings_ref ON screenings(reference_code);")
    conn.close()

# User Management
def create_user(full_name: str, email: str, password: str) -> Optional[int]:
    """Hashes password and inserts user. Returns user_id or None if duplicate email."""
    email = email.strip().lower()
    full_name = full_name.strip()
    pwd_hash = generate_password_hash(password)

    conn = get_db_connection()
    try:
        with conn:
            cursor = conn.execute(
                "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)",
                (full_name, email, pwd_hash)
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()

def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    conn.close()
    return dict(user) if user else None

def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    user = conn.execute("SELECT id, full_name, email, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(user) if user else None

def verify_user_login(email: str, password: str) -> Optional[Dict[str, Any]]:
    user = get_user_by_email(email)
    if not user:
        return None
    if check_password_hash(user["password_hash"], password):
        return {
            "id": user["id"],
            "full_name": user["full_name"],
            "email": user["email"],
            "created_at": user["created_at"]
        }
    return None

# Screening History Management
def save_screening(user_id: int, original_filename: str, screening_res: Dict[str, Any]) -> str:
    """Saves screening result to database and returns unique reference code."""
    ref_code = f"VN-{datetime.date.today().strftime('%Y%m')}-{uuid.uuid4().hex[:6].upper()}"

    mp = screening_res.get("model_prediction", {})
    stab = screening_res.get("acoustic_stability", {})
    aq = screening_res.get("audio_quality", {})

    conn = get_db_connection()
    with conn:
        conn.execute("""
            INSERT INTO screenings (
                user_id, reference_code, original_filename,
                category_id, category_title, category_badge,
                model_class, confidence_score, parkinsons_probability, healthy_probability,
                instability_score, duration_seconds, sample_rate,
                summary_statement, features_json, top_biomarkers_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            ref_code,
            original_filename,
            screening_res.get("category_id", 1),
            screening_res.get("category_title", "Screening Result"),
            screening_res.get("category_badge", "stable"),
            mp.get("raw_class", "Unknown"),
            mp.get("confidence_score", 0.0),
            mp.get("parkinsons_probability", 0.0),
            mp.get("healthy_probability", 0.0),
            stab.get("instability_score", 0.0),
            aq.get("duration_seconds", 0.0),
            aq.get("sample_rate_hz", 8000),
            screening_res.get("summary_statement", ""),
            json.dumps(screening_res.get("all_features", {})),
            json.dumps(screening_res.get("top_biomarkers", []))
        ))
    conn.close()
    return ref_code

def get_user_screenings(user_id: int) -> List[Dict[str, Any]]:
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT * FROM screenings WHERE user_id = ? ORDER BY created_at DESC",
        (user_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_screening_by_reference(ref_code: str, user_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    if user_id is not None:
        row = conn.execute(
            "SELECT * FROM screenings WHERE reference_code = ? AND user_id = ?",
            (ref_code, user_id)
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM screenings WHERE reference_code = ?",
            (ref_code,)
        ).fetchone()
    conn.close()

    if not row:
        return None

    data = dict(row)
    data["all_features"] = json.loads(data.get("features_json", "{}"))
    data["top_biomarkers"] = json.loads(data.get("top_biomarkers_json", "[]"))
    return data

def delete_user_screening(screening_id: int, user_id: int) -> bool:
    conn = get_db_connection()
    with conn:
        cursor = conn.execute(
            "DELETE FROM screenings WHERE id = ? AND user_id = ?",
            (screening_id, user_id)
        )
        deleted = cursor.rowcount > 0
    conn.close()
    return deleted

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at:", DB_PATH)
