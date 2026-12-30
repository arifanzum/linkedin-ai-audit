from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import AuditConfig
from .db import AuditDB
from .timestamps import is_high_precision


def _score_summary(probs: list[float]) -> dict[str, Any]:
    if not probs:
        return {"count": 0, "mean": None, "median": None, "std": None, "p25": None, "p75": None}
    arr = np.array(probs, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
    }


def _classification_breakdown(items: list[dict[str, Any]]) -> dict[str, Any]:
    ai = sum(1 for x in items if x.get("classification") == "ai")
    human = sum(1 for x in items if x.get("classification") == "human")
    short = sum(1 for x in items if x.get("classification") == "too_short_to_classify")
    errors = sum(1 for x in items if x.get("status") == "error")
    classified = ai + human
    return {
        "total": len(items),
        "classified": classified,
        "ai_count": ai,
        "human_count": human,
        "too_short_count": short,
        "error_count": errors,
        "ai_pct_of_classified": round((ai / classified) * 100.0, 2) if classified else 0.0,
        "human_pct_of_classified": round((human / classified) * 100.0, 2) if classified else 0.0,
    }


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generate_reports(cfg: AuditConfig, db: AuditDB) -> dict[str, Any]:
    cfg.ensure_dirs()
    posts = db.fetch_all_posts()
    comments = db.fetch_all_comments()
    run_meta = db.fetch_latest_run() or {}

    post_class_by_urn = {p["post_urn"]: p.get("classification") for p in posts}

    post_probs = [float(p["ai_probability"]) for p in posts if p.get("ai_probability") is not None]
    comment_probs = [float(c["ai_probability"]) for c in comments if c.get("ai_probability") is not None]

    # 2x2 Bot-to-Bot Interaction Matrix
    matrix = {
        "ai_comment_on_ai_post": 0,
        "ai_comment_on_human_post": 0,
        "human_comment_on_ai_post": 0,
        "human_comment_on_human_post": 0,
    }
    for c in comments:
        cc = c.get("classification")
        pc = post_class_by_urn.get(c.get("post_urn"))
        if cc in ("ai", "human") and pc in ("ai", "human"):
            matrix[f"{cc}_comment_on_{pc}_post"] += 1

    matrix_total = sum(matrix.values())
    matrix_pct = {
        k: round((v / matrix_total) * 100.0, 2) if matrix_total else 0.0
        for k, v in matrix.items()
    }

    # Reply latency (high-precision timestamps only, non-negative)
    ai_latencies: list[float] = []
    human_latencies: list[float] = []
    by_author: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_post_ts: dict[str, list[float]] = defaultdict(list)
    post_ts_map = {p["post_urn"]: _parse_iso(p.get("timestamp_utc")) for p in posts}

    for c in comments:
        author = c.get("author_handle") or c.get("author_name") or "unknown"
        by_author[author].append(c)

        lat = c.get("reply_latency_seconds")
        if lat is not None and lat >= 0 and is_high_precision(c.get("timestamp_precision")):
            if c.get("classification") == "ai":
                ai_latencies.append(float(lat))
            elif c.get("classification") == "human":
                human_latencies.append(float(lat))

        cts = _parse_iso(c.get("timestamp_utc"))
        if cts is not None and is_high_precision(c.get("timestamp_precision")):
            by_post_ts[c["post_urn"]].append(cts)

    def _lat_stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "median_sec": None, "mean_sec": None, "p10_sec": None}
        arr = np.array(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "median_sec": round(float(np.median(arr)), 2),
            "mean_sec": round(float(np.mean(arr)), 2),
            "p10_sec": round(float(np.percentile(arr, 10)), 2),
        }

    # Repeat commenters & inter-reply cadence
    leaderboard: list[dict[str, Any]] = []
    inter_reply_intervals: list[float] = []

    for author, items in by_author.items():
        if len(items) < 1:
            continue
        scores = [float(x["ai_probability"]) for x in items if x.get("ai_probability") is not None]
        lats = [
            float(x["reply_latency_seconds"])
            for x in items
            if x.get("reply_latency_seconds") is not None
            and x["reply_latency_seconds"] >= 0
            and is_high_precision(x.get("timestamp_precision"))
        ]
        ts_sorted = sorted(
            t for t in (_parse_iso(x.get("timestamp_utc")) for x in items) if t is not None
        )
        if len(ts_sorted) >= 2:
            diffs = np.diff(np.array(ts_sorted, dtype=np.float64))
            inter_reply_intervals.extend(float(d) for d in diffs if d >= 0)
            median_gap = round(float(np.median(diffs)), 2)
        else:
            median_gap = None

        leaderboard.append(
            {
                "author_handle": author,
                "reply_count": len(items),
                "classified_count": len(scores),
                "avg_ai_score": round(float(np.mean(scores)), 4) if scores else None,
                "median_latency_sec": round(float(np.median(lats)), 2) if lats else None,
                "median_inter_reply_sec": median_gap,
            }
        )

    leaderboard.sort(key=lambda r: (-r["reply_count"], -(r["avg_ai_score"] or 0.0)))

    # Burst density: posts where >= burst_min_comments land within burst_window_seconds of publish
    burst_posts: list[dict[str, Any]] = []
    for post_urn, c_times in by_post_ts.items():
        pts = post_ts_map.get(post_urn)
        if pts is None:
            continue
        in_window = [t for t in c_times if 0 <= (t - pts) <= cfg.burst_window_seconds]
        if len(in_window) >= cfg.burst_min_comments:
            burst_posts.append(
                {
                    "post_urn": post_urn,
                    "comments_in_window": len(in_window),
                    "window_seconds": cfg.burst_window_seconds,
                }
            )

    inter_stats = (
        {
            "sample_count": len(inter_reply_intervals),
            "min_sec": round(float(np.min(inter_reply_intervals)), 2),
            "median_sec": round(float(np.median(inter_reply_intervals)), 2),
            "std_sec": round(float(np.std(inter_reply_intervals)), 2),
        }
        if inter_reply_intervals
        else {"sample_count": 0, "min_sec": None, "median_sec": None, "std_sec": None}
    )

    report = {
        "run_metadata": run_meta,
        "posts": {
            "breakdown": _classification_breakdown(posts),
            "ai_probability_stats": _score_summary(post_probs),
        },
        "comments": {
            "breakdown": _classification_breakdown(comments),
            "ai_probability_stats": _score_summary(comment_probs),
        },
        "bot_to_bot_matrix": {
            "counts": matrix,
            "percentages": matrix_pct,
            "total_paired": matrix_total,
        },
        "temporal_behavior": {
            "reply_latency_ai": _lat_stats(ai_latencies),
            "reply_latency_human": _lat_stats(human_latencies),
            "inter_reply_cadence": inter_stats,
            "suspected_burst_count": len(burst_posts),
            "suspected_burst_posts": burst_posts,
            "top_repeat_commenters": leaderboard[:15],
        },
    }

    # Export files
    _write_csv(cfg.output_dir / "audit_posts.csv", posts)
    _write_csv(cfg.output_dir / "audit_comments.csv", comments)
    (cfg.output_dir / "audit_full.json").write_text(
        json.dumps({"metadata": run_meta, "posts": posts, "comments": comments}, indent=2),
        encoding="utf-8",
    )
    (cfg.output_dir / "report_stats.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    (cfg.output_dir / "report_summary.md").write_text(
        _format_markdown(report, cfg),
        encoding="utf-8",
    )
    return report


def _format_markdown(r: dict[str, Any], cfg: AuditConfig) -> str:
    pb = r["posts"]["breakdown"]
    ps = r["posts"]["ai_probability_stats"]
    cb = r["comments"]["breakdown"]
    cs = r["comments"]["ai_probability_stats"]
    mc = r["bot_to_bot_matrix"]["counts"]
    mp = r["bot_to_bot_matrix"]["percentages"]
    tb = r["temporal_behavior"]

    lines = [
        "# LinkedIn AI Audit — Statistical Report",
        "",
        f"- **Target URL:** `{cfg.target_url or 'N/A'}`",
        f"- **Detector:** `{cfg.detector}`",
        f"- **Short-text threshold:** `{cfg.min_words}` words (excluded from AI % denominators)",
        f"- **AI classification threshold:** `{cfg.ai_threshold}`",
        "",
        "## 1. Posts Breakdown",
        f"- Total scraped: **{pb['total']}** | Classified: **{pb['classified']}** | Too short: **{pb['too_short_count']}** | Errors: **{pb['error_count']}**",
        f"- AI-generated: **{pb['ai_count']} ({pb['ai_pct_of_classified']}%)**",
        f"- Human-written: **{pb['human_count']} ({pb['human_pct_of_classified']}%)**",
        f"- AI score stats: mean `{ps['mean']}`, median `{ps['median']}`, std `{ps['std']}`, p25 `{ps['p25']}`, p75 `{ps['p75']}`",
        "",
        "## 2. Comments Breakdown",
        f"- Total scraped: **{cb['total']}** | Classified: **{cb['classified']}** | Too short: **{cb['too_short_count']}** | Errors: **{cb['error_count']}**",
        f"- AI-generated: **{cb['ai_count']} ({cb['ai_pct_of_classified']}%)**",
        f"- Human-written: **{cb['human_count']} ({cb['human_pct_of_classified']}%)**",
        f"- AI score stats: mean `{cs['mean']}`, median `{cs['median']}`, std `{cs['std']}`, p25 `{cs['p25']}`, p75 `{cs['p75']}`",
        "",
        "## 3. Bot-to-Bot Interaction Matrix",
        "| Interaction | Count | % of Paired |",
        "|---|---:|---:|",
        f"| AI comment on AI post | {mc['ai_comment_on_ai_post']} | {mp['ai_comment_on_ai_post']}% |",
        f"| AI comment on Human post | {mc['ai_comment_on_human_post']} | {mp['ai_comment_on_human_post']}% |",
        f"| Human comment on AI post | {mc['human_comment_on_ai_post']} | {mp['human_comment_on_ai_post']}% |",
        f"| Human comment on Human post | {mc['human_comment_on_human_post']} | {mp['human_comment_on_human_post']}% |",
        "",
        "## 4. Reply Frequency & Temporal Bot Behavior",
        f"- **Reply Latency (AI comments):** median `{tb['reply_latency_ai']['median_sec']}s`, mean `{tb['reply_latency_ai']['mean_sec']}s`, p10 `{tb['reply_latency_ai']['p10_sec']}s` (n={tb['reply_latency_ai']['count']})",
        f"- **Reply Latency (Human comments):** median `{tb['reply_latency_human']['median_sec']}s`, mean `{tb['reply_latency_human']['mean_sec']}s`, p10 `{tb['reply_latency_human']['p10_sec']}s` (n={tb['reply_latency_human']['count']})",
        f"- **Inter-reply cadence (repeat accounts):** median `{tb['inter_reply_cadence']['median_sec']}s`, min `{tb['inter_reply_cadence']['min_sec']}s`, std `{tb['inter_reply_cadence']['std_sec']}s` (n={tb['inter_reply_cadence']['sample_count']})",
        f"- **Suspected coordinated bursts** (≥{cfg.burst_min_comments} comments within {cfg.burst_window_seconds}s): **{tb['suspected_burst_count']}**",
        "",
        "### Top Repeat Commenters",
        "| Handle | Replies | Classified | Avg AI Score | Median Latency (s) | Median Inter-Reply (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in tb["top_repeat_commenters"][:10]:
        lines.append(
            f"| `{row['author_handle']}` | {row['reply_count']} | {row['classified_count']} | {row['avg_ai_score']} | {row['median_latency_sec']} | {row['median_inter_reply_sec']} |"
        )
    lines.append("")
    return "\n".join(lines)
