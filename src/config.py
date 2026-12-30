from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
DB_PATH = DATA_DIR / "audit.db"


@dataclass
class AuditConfig:
    target_url: str = os.getenv("TARGET_URL", "")
    cdp_url: str = os.getenv("CDP_URL", "http://127.0.0.1:9222")
    detector: str = os.getenv("DETECTOR", "gptzero").lower()
    detector_api_key: str = os.getenv("DETECTOR_API_KEY", "")
    max_posts: int = int(os.getenv("MAX_POSTS", "100"))
    max_comments_per_post: int = int(os.getenv("MAX_COMMENTS_PER_POST", "10"))
    concurrency: int = int(os.getenv("CONCURRENCY", "4"))
    min_words: int = int(os.getenv("MIN_WORDS", "45"))
    ai_threshold: float = float(os.getenv("AI_THRESHOLD", "0.50"))
    burst_window_seconds: int = int(os.getenv("BURST_WINDOW_SECONDS", "300"))
    burst_min_comments: int = int(os.getenv("BURST_MIN_COMMENTS", "3"))
    action_jitter_min: float = float(os.getenv("ACTION_JITTER_MIN", "1.2"))
    action_jitter_max: float = float(os.getenv("ACTION_JITTER_MAX", "3.2"))
    db_path: Path = DB_PATH
    output_dir: Path = OUTPUT_DIR

    def ensure_dirs(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
