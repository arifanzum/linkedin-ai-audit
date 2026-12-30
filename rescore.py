from __future__ import annotations

import asyncio
import httpx
from src.config import AuditConfig
from src.db import AuditDB
from src.detectors import build_detector
from src.report import generate_reports


async def main() -> None:
    cfg = AuditConfig()
    cfg.detector = "local"
    db = AuditDB(cfg.db_path)
    detector = build_detector("local", "", cfg.ai_threshold)

    posts = db.fetch_all_posts()
    print(f"Re-scoring {len(posts)} posts with {detector.model_id}...")

    scored = 0
    ai_count = 0
    human_count = 0
    short_count = 0

    async with httpx.AsyncClient() as client:
        for p in posts:
            urn = p["post_urn"]
            text = p["text"]
            wc = p["word_count"]
            if wc < cfg.min_words:
                db.save_detection("posts", "post_urn", urn, "local", detector.model_id, None, "too_short_to_classify", None, "done")
                short_count += 1
                continue
            res = await detector.detect(client, text)
            db.save_detection(
                "posts",
                "post_urn",
                urn,
                res.detector_name,
                res.model_version,
                res.ai_probability,
                res.classification,
                res.raw_json,
                "done",
            )
            scored += 1
            if res.classification == "ai":
                ai_count += 1
            else:
                human_count += 1
            if scored % 10 == 0:
                print(f"  Scored {scored} posts... (AI: {ai_count}, Human: {human_count})")

    report = generate_reports(cfg, db)
    db.close()
    pb = report["posts"]["breakdown"]
    ps = report["posts"]["ai_probability_stats"]
    print(f"\nDONE! AI: {pb['ai_count']} ({pb['ai_pct_of_classified']}%) | Human: {pb['human_count']} ({pb['human_pct_of_classified']}%) | Short: {pb['too_short_count']}")
    print(f"Score stats: mean={ps['mean']} median={ps['median']} std={ps['std']} p25={ps['p25']} p75={ps['p75']}")


if __name__ == "__main__":
    asyncio.run(main())
