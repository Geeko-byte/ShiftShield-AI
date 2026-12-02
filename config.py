"""Central configuration settings for ShiftShield AI."""

import os
import secrets


class Config:
    """Application settings and validation constants loaded from environment."""

    APP_NAME = "ShiftShield AI"
    # Safe-by-default: debug mode is disabled unless explicitly enabled via env
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
    PORT = int(os.environ.get("FLASK_PORT", "5000"))
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    MAX_CONTENT_LENGTH = int(
        os.environ.get("MAX_CONTENT_LENGTH_BYTES", str(1024 * 1024))
    )
    DEFAULT_SITE = os.environ.get("DEFAULT_SITE", "phoenix")

    # External Weather API configuration (Open-Meteo requires no API key)
    OPEN_METEO_GEOCODE_URL = os.environ.get(
        "OPEN_METEO_GEOCODE_URL",
        "https://geocoding-api.open-meteo.com/v1/search",
    )
    OPEN_METEO_FORECAST_URL = os.environ.get(
        "OPEN_METEO_FORECAST_URL",
        "https://api.open-meteo.com/v1/forecast",
    )
    WEATHER_API_TIMEOUT_SEC = int(os.environ.get("WEATHER_API_TIMEOUT_SEC", "8"))
    WEATHER_API_USER_AGENT = os.environ.get(
        "WEATHER_API_USER_AGENT", "ShiftShieldAI/1.0"
    )

    # Background scheduler configuration
    SCHEDULER_INTERVAL_SECONDS = int(
        os.environ.get("SCHEDULER_INTERVAL_SECONDS", "60")
    )

    # Risk score thresholds (0 - 100)
    RISK_THRESHOLDS = {
        "moderate": 35,
        "high": 60,
        "extreme": 80,
    }

    # Allowed domain values for input validation
    VALID_ACCLIMATION = ("Acclimated", "Partial", "Unacclimated")
    VALID_TIERS = ("Standard", "Elevated")
    VALID_WORKER_STATUSES = ("On Field", "Shade Break")
    VALID_INTENSITIES = ("Light", "Moderate", "Heavy")
    VALID_EXPOSURES = ("Direct Sun", "Partial Shade", "Shaded / Indoor")
    VALID_HOURS = tuple(f"{h:02d}:00" for h in range(6, 18))
    VALID_SCHEDULE_MODES = ("ai", "original")
