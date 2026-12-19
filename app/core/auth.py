import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import bcrypt

from config.settings import SESSION_TIMEOUT_MINUTES
from core.database import DatabaseError, create_user, get_user_by_email, get_user_by_id
from core.utils import is_valid_email, validate_password_strength


def hash_password(password: str) -> str:
    """Hash a plaintext password securely with bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Constant-time bcrypt password verification."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def register_user(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Validate and register a new user, blocking duplicate emails."""
    clean_name = (full_name or "").strip()
    clean_email = (email or "").strip().lower()

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters).", None
    if len(clean_name) > 80:
        return False, "Full name must be 80 characters or fewer.", None
    if not is_valid_email(clean_email):
        return False, "Please enter a valid email address.", None

    ok, pwd_msg = validate_password_strength(password)
    if not ok:
        return False, pwd_msg, None
    if password != confirm_password:
        return False, "Passwords do not match.", None

    try:
        existing = get_user_by_email(clean_email, db_path=db_path)
        if existing is not None:
            return False, "An account with this email address already exists.", None

        pw_hash = hash_password(password)
        user_id = create_user(clean_name, clean_email, pw_hash, db_path=db_path)
        if user_id is None:
            return False, "An account with this email address already exists.", None

        user = get_user_by_id(user_id, db_path=db_path)
        return True, "Account created successfully! You can now sign in.", user
    except DatabaseError as exc:
        return False, str(exc), None


def authenticate_user(
    email: str,
    password: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify credentials and return sanitized user dict (without password_hash)."""
    clean_email = (email or "").strip().lower()
    if not is_valid_email(clean_email):
        return False, "Please enter a valid email address.", None
    if not password:
        return False, "Please enter your password.", None

    try:
        record = get_user_by_email(clean_email, db_path=db_path)
        if record is None or not verify_password(password, record["password_hash"]):
            return False, "Invalid email address or password.", None

        safe_user = {
            "id": record["id"],
            "full_name": record["full_name"],
            "email": record["email"],
            "created_at": record["created_at"],
        }
        return True, "Welcome back!", safe_user
    except DatabaseError as exc:
        return False, str(exc), None


def init_session_state(state: Any) -> None:
    """Ensure authentication and navigation keys exist in Streamlit session state."""
    defaults = {
        "authenticated": False,
        "user": None,
        "last_activity": None,
        "auth_mode": "login",
        "current_page": "Dashboard",
        "last_prediction": None,
        "pending_delete_id": None,
    }
    for key, val in defaults.items():
        if key not in state:
            state[key] = val


def is_session_active(state: Any) -> bool:
    """Check whether the user session is valid and has not timed out."""
    if not state.get("authenticated") or not state.get("user"):
        return False
    last_activity = state.get("last_activity")
    if last_activity is not None:
        elapsed_minutes = (time.time() - float(last_activity)) / 60.0
        if elapsed_minutes > SESSION_TIMEOUT_MINUTES:
            logout_session(state)
            return False
    state["last_activity"] = time.time()
    return True


def login_session(state: Any, user: Dict[str, Any]) -> None:
    """Establish an authenticated session for the given user."""
    state["authenticated"] = True
    state["user"] = {
        "id": user["id"],
        "full_name": user["full_name"],
        "email": user["email"],
        "created_at": user.get("created_at", ""),
    }
    state["last_activity"] = time.time()
    state["current_page"] = "Dashboard"
    state["last_prediction"] = None
    state["pending_delete_id"] = None


def logout_session(state: Any) -> None:
    """Clear all sensitive user and prediction data from session state."""
    state["authenticated"] = False
    state["user"] = None
    state["last_activity"] = None
    state["current_page"] = "Dashboard"
    state["last_prediction"] = None
    state["pending_delete_id"] = None
    state["auth_mode"] = "login"
