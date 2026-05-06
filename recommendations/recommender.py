"""
Recommendation engine — looks up the treatment database and formats output.
"""

from recommendations.treatment_db import TREATMENT_DB

SEVERITY_COLOR = {
    "none":   "green",
    "low":    "yellow",
    "medium": "orange",
    "high":   "red",
}


def get_recommendation(class_name: str) -> dict:
    """
    Returns the full treatment recommendation dict for a given class label.
    Falls back gracefully if the class is not in the DB.
    """
    entry = TREATMENT_DB.get(class_name)
    if entry is None:
        # Try fuzzy match — strip extra whitespace / underscores
        normalized = class_name.strip()
        for key in TREATMENT_DB:
            if key.lower() == normalized.lower():
                entry = TREATMENT_DB[key]
                break

    if entry is None:
        return {
            "description": "Disease information not found in database.",
            "severity":    "unknown",
            "cause":       "Unknown",
            "symptoms":    "Please consult an agricultural expert.",
            "organic":     [],
            "chemical":    [],
            "prevention":  [],
            "urgency":     "Consult a local agricultural extension officer.",
            "severity_color": "gray",
        }

    return {**entry, "severity_color": SEVERITY_COLOR.get(entry["severity"], "gray")}


def format_recommendation_text(class_name: str, confidence: float) -> str:
    """Human-readable plain-text recommendation suitable for CLI output."""
    rec   = get_recommendation(class_name)
    crop  = class_name.split("___")[0].replace("_", " ")
    disease = class_name.split("___")[-1].replace("_", " ")
    is_healthy = "healthy" in class_name.lower()

    lines = [
        "=" * 60,
        f"CROP HEALTH REPORT",
        "=" * 60,
        f"Crop      : {crop}",
        f"Condition : {disease}",
        f"Confidence: {confidence:.1f}%",
        f"Severity  : {rec['severity'].upper()}",
        f"Cause     : {rec['cause']}",
        "",
        f"Description:",
        f"  {rec['description']}",
        "",
        f"Symptoms:",
        f"  {rec['symptoms']}",
    ]

    if not is_healthy:
        if rec["organic"]:
            lines += ["", "Organic / Low-Impact Treatments:"]
            lines += [f"  • {t}" for t in rec["organic"]]

        if rec["chemical"]:
            lines += ["", "Chemical Treatments:"]
            lines += [f"  • {t}" for t in rec["chemical"]]

    if rec["prevention"]:
        lines += ["", "Prevention:"]
        lines += [f"  • {p}" for p in rec["prevention"]]

    lines += ["", f"Urgency: {rec['urgency']}", "=" * 60]
    return "\n".join(lines)
