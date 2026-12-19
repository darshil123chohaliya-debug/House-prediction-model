import html
import re
from datetime import datetime
from typing import Any, Dict, List, Tuple
import pandas as pd


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format an amount in Indian Rupees using Indian grouping (e.g., ₹25,00,000, ₹1,25,00,000)."""
    if amount is None:
        return "₹0"
    negative = amount < 0
    value = abs(float(amount))
    if decimals > 0:
        formatted = f"{value:.{decimals}f}"
        integer_part, decimal_part = formatted.split(".")
    else:
        integer_part = f"{round(value):.0f}"
        decimal_part = ""

    if len(integer_part) > 3:
        last_three = integer_part[-3:]
        rest = integer_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        groups.reverse()
        grouped = ",".join(groups) + "," + last_three
    else:
        grouped = integer_part

    sign = "-" if negative else ""
    if decimal_part:
        return f"{sign}₹{grouped}.{decimal_part}"
    return f"{sign}₹{grouped}"


def format_inr_compact(amount: float) -> str:
    """Format INR amount in Lakhs / Crores (e.g., ₹45.50 Lakhs, ₹1.25 Cr)."""
    if amount is None:
        return "₹0"
    negative = amount < 0
    value = abs(float(amount))
    sign = "-" if negative else ""
    if value >= 1e7:
        return f"{sign}₹{value / 1e7:.2f} Cr"
    if value >= 1e5:
        return f"{sign}₹{value / 1e5:.2f} Lakhs"
    if value >= 1e3:
        return f"{sign}₹{value / 1e3:.1f}K"
    return f"{sign}₹{value:,.0f}"


def format_lacs(lacs: float) -> str:
    """Format a price given in Lakhs directly into INR compact form."""
    return format_inr_compact(float(lacs) * 1e5)


def format_timestamp(iso_str: str) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        return str(iso_str)


def format_date_short(iso_str: str) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y")
    except ValueError:
        return str(iso_str)


def escape_html(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def is_valid_email(email: str) -> bool:
    if not email or not isinstance(email, str):
        return False
    pattern = r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$"
    return bool(re.match(pattern, email.strip()))


def validate_password_strength(password: str) -> Tuple[bool, str]:
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Z]", password):
        return False, "Password must include at least one uppercase letter."
    if not re.search(r"[a-z]", password):
        return False, "Password must include at least one lowercase letter."
    if not re.search(r"[0-9]", password):
        return False, "Password must include at least one digit."
    return True, ""


def password_strength_score(password: str) -> Tuple[int, str, str]:
    if not password:
        return 0, "", "#E2E8F0"
    score = 0
    if len(password) >= 8:
        score += 1
    if re.search(r"[A-Z]", password) and re.search(r"[a-z]", password):
        score += 1
    if re.search(r"[0-9]", password):
        score += 1
    if re.search(r"[^A-Za-z0-9]", password) or len(password) >= 12:
        score += 1
    labels = {
        1: ("Weak", "#DC2626"),
        2: ("Fair", "#D97706"),
        3: ("Good", "#0D9488"),
        4: ("Strong", "#059669"),
    }
    label, color = labels.get(score, ("Too short", "#DC2626"))
    return score, label, color


def validate_indian_property_inputs(inputs: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate Indian real estate property inputs against supported dataset ranges."""
    errors: List[str] = []

    city = str(inputs.get("city", "")).strip()
    locality = str(inputs.get("locality", "")).strip()
    if not city:
        errors.append("Please select an Indian city.")
    if not locality:
        errors.append("Please select or enter a locality.")

    try:
        sqft = float(inputs.get("square_ft", 0))
        bhk = int(inputs.get("bhk_no", 0))
    except (TypeError, ValueError):
        return False, ["Built-up Area and BHK must be valid numbers."]

    if not (150 <= sqft <= 15000):
        errors.append("Built-up Area must be between 150 and 15,000 Sq. Ft.")
    if not (1 <= bhk <= 8):
        errors.append("BHK must be between 1 and 8.")
    if inputs.get("bhk_or_rk") not in ("BHK", "RK"):
        errors.append("Configuration type must be BHK or RK.")
    if inputs.get("posted_by") not in ("Dealer", "Owner", "Builder"):
        errors.append("Please select who posted the property (Dealer, Owner, or Builder).")
    if inputs.get("ready_to_move") not in (0, 1):
        errors.append("Please select a valid possession status.")
    if inputs.get("rera") not in (0, 1):
        errors.append("Please select whether the project is RERA approved.")
    if inputs.get("resale") not in (0, 1):
        errors.append("Please select a valid transaction type (Resale or New).")

    return (len(errors) == 0), errors


def predictions_to_csv_bytes(records: List[Dict[str, Any]]) -> bytes:
    """Export Indian property prediction history to UTF-8 CSV bytes."""
    rows = []
    for r in records:
        rows.append({
            "Prediction ID": r.get("id"),
            "Date & Time": format_timestamp(r.get("created_at", "")),
            "Property Label": r.get("property_label") or "",
            "State": r.get("state") or "",
            "City": r.get("city") or "",
            "Locality": r.get("locality") or "",
            "Configuration": f"{int(r.get('bhk_no', 0))} {r.get('bhk_or_rk', 'BHK')}",
            "Built-up Area (Sq. Ft.)": round(float(r.get("square_ft", 0)), 0),
            "Predicted Price (INR)": round(float(r.get("predicted_price_inr", 0)), 0),
            "Predicted Price (Lakhs)": round(float(r.get("predicted_price_lacs", 0)), 2),
            "Predicted Price (Formatted)": format_inr_compact(r.get("predicted_price_inr", 0)),
            "Rate per Sq. Ft. (INR)": round(float(r.get("price_per_sqft", 0)), 0),
            "Possession Status": "Ready to Move" if int(r.get("ready_to_move", 1)) == 1 else "Under Construction",
            "RERA Approved": "Yes" if int(r.get("rera", 0)) == 1 else "No",
            "Transaction Type": "Resale" if int(r.get("resale", 1)) == 1 else "New Booking",
            "Listed By": r.get("posted_by") or "",
        })
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
