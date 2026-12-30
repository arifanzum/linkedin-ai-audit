from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

_REL_PATTERN = re.compile(
    r"^\s*(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks|mo|mos|month|months|y|yr|yrs|year|years)\b",
    re.IGNORECASE,
)

# LinkedIn Snowflake/activity IDs encode milliseconds since Unix epoch in upper bits (>> 22).
_MIN_EPOCH_MS = 1262304000000  # 2010-01-01
_MAX_EPOCH_MS = 2524608000000  # 2050-01-01


def decode_linkedin_urn_timestamp(urn: str) -> Optional[str]:
    """Decode exact UTC ISO timestamp from a LinkedIn activity/comment URN if possible."""
    if not urn:
        return None
    nums = re.findall(r"\d{16,20}", urn)
    for num_str in reversed(nums):
        try:
            val = int(num_str)
            ts_ms = val >> 22
            if _MIN_EPOCH_MS <= ts_ms <= _MAX_EPOCH_MS:
                dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
                return dt.isoformat()
        except (ValueError, OverflowError, OSError):
            continue
    return None


def parse_relative_timestamp(raw: str, scraped_at: datetime) -> tuple[Optional[str], str]:
    """Parse relative strings like '2h', '3d', '1w' into an approximate UTC ISO timestamp."""
    if not raw:
        return None, "missing"
    cleaned = raw.strip().lower().replace("•", "").replace("edited", "").strip()
    if cleaned in ("now", "just now"):
        return scraped_at.isoformat(), "relative_minute"
    m = _REL_PATTERN.match(cleaned)
    if not m:
        return None, "unparsed"
    amount = int(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("s"):
        delta = timedelta(seconds=amount)
        precision = "relative_second"
    elif unit.startswith("mo"):
        delta = timedelta(days=amount * 30)
        precision = "relative_month"
    elif unit.startswith("m"):
        delta = timedelta(minutes=amount)
        precision = "relative_minute"
    elif unit.startswith("h"):
        delta = timedelta(hours=amount)
        precision = "relative_hour"
    elif unit.startswith("d"):
        delta = timedelta(days=amount)
        precision = "relative_day"
    elif unit.startswith("w"):
        delta = timedelta(weeks=amount)
        precision = "relative_week"
    elif unit.startswith("y"):
        delta = timedelta(days=amount * 365)
        precision = "relative_year"
    else:
        return None, "unparsed"
    return (scraped_at - delta).isoformat(), precision


def resolve_timestamp(
    urn: str,
    dom_datetime: str | None,
    raw_text: str | None,
    scraped_at: datetime,
) -> tuple[Optional[str], str, str, str]:
    """
    3-tier timestamp resolver.
    Returns: (timestamp_utc, timestamp_raw, timestamp_source, timestamp_precision)
    """
    raw = (raw_text or "").strip()

    # Tier 1: Snowflake URN decoding
    urn_ts = decode_linkedin_urn_timestamp(urn)
    if urn_ts:
        return urn_ts, raw, "urn_snowflake", "millisecond"

    # Tier 2: DOM datetime attribute
    if dom_datetime:
        try:
            dt = datetime.fromisoformat(dom_datetime.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).isoformat(), raw or dom_datetime, "dom_datetime", "exact_dom"
        except ValueError:
            pass

    # Tier 3: Relative string fallback
    rel_ts, precision = parse_relative_timestamp(raw, scraped_at)
    if rel_ts:
        return rel_ts, raw, "relative_parsed", precision

    return None, raw, "missing", "missing"


def compute_latency_seconds(post_ts_utc: str | None, comment_ts_utc: str | None) -> Optional[float]:
    if not post_ts_utc or not comment_ts_utc:
        return None
    try:
        p = datetime.fromisoformat(post_ts_utc.replace("Z", "+00:00"))
        c = datetime.fromisoformat(comment_ts_utc.replace("Z", "+00:00"))
        return round((c - p).total_seconds(), 2)
    except ValueError:
        return None


def is_high_precision(precision: str | None) -> bool:
    return precision in ("millisecond", "exact_dom", "relative_second", "relative_minute")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
