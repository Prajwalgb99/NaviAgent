"""Configuration settings for NaviAgent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Runtime configuration loaded from environment variables or CLI flags."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    provider: str = os.getenv("NAVIAGENT_PROVIDER", "auto").lower()
    model: str = os.getenv("NAVIAGENT_MODEL", "gemini-2.5-flash")
    groq_model: str = os.getenv("NAVIAGENT_GROQ_MODEL", "openai/gpt-oss-120b")
    headless: bool = os.getenv("NAVIAGENT_HEADLESS", "true").lower() in ("1", "true", "yes")
    vision_enabled: bool = os.getenv("NAVIAGENT_VISION", "true").lower() in ("1", "true", "yes")
    max_steps: int = int(os.getenv("NAVIAGENT_MAX_STEPS", "15"))
    action_timeout_ms: int = int(os.getenv("NAVIAGENT_TIMEOUT_MS", "10000"))
    allowed_domains: tuple[str, ...] = tuple(
        d.strip().lower() for d in os.getenv("NAVIAGENT_ALLOWED_DOMAINS", "").split(",") if d.strip()
    )
    logs_dir: Path = Path(os.getenv("NAVIAGENT_LOGS_DIR", "logs"))
    screenshots_dir: Path = Path(os.getenv("NAVIAGENT_SCREENSHOTS_DIR", "screenshots"))
    memory_path: Path = Path(os.getenv("NAVIAGENT_MEMORY_PATH", "memory/failures.json"))
    practice_site_dir: Path = Path(__file__).resolve().parents[2] / "practice_site"
