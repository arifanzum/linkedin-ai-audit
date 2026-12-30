from __future__ import annotations

import argparse
import asyncio
import uuid

import httpx
from rich.console import Console

from src.config import AuditConfig
from src.dashboard import PipelineStats, create_live_dashboard, render_dashboard
from src.db import AuditDB
from src.detectors import build_detector
from src.report import generate_reports
from src.scraper import run_producer
from src.timestamps import utc_now_iso


async def _consumer_worker(
    worker_id: int,
    cfg: AuditConfig,
    db: AuditDB,
    detector: object,
    client: httpx.AsyncClient,
    queue: asyncio.Queue[tuple[str, str, str, int] | None],
    stats: PipelineStats,
) -> None:
    while True:
        item = await queue.get()
        stats.queue_depth = queue.qsize()
        if item is None:
            queue.task_done()
            break

        item_type, item_id, text, word_count = item
        table = "posts" if item_type == "post" else "comments"
        pk_col = "post_urn" if item_type == "post" else "comment_urn"

        # Short-text safeguard: exclude from AI% denominators without burning API calls
        if word_count < cfg.min_words:
            db.save_detection(
                table=table,
                pk_col=pk_col,
                item_id=item_id,
                detector_name=cfg.detector,
                model_version="n/a",
                ai_probability=None,
                classification="too_short_to_classify",
                raw_json=None,
                status="done",
            )
            if item_type == "post":
                stats.too_short_posts += 1
            else:
                stats.too_short_comments += 1
            stats.last_badge = f"[dim]TOO SHORT ({word_count}w)[/dim]"
            queue.task_done()
            continue

        try:
            result = await detector.detect_with_retry(client, text)  # type: ignore[attr-defined]
            db.save_detection(
                table=table,
                pk_col=pk_col,
                item_id=item_id,
                detector_name=result.detector_name,
                model_version=result.model_version,
                ai_probability=result.ai_probability,
                classification=result.classification,
                raw_json=result.raw_json,
                status="done",
            )
            if item_type == "post":
                if result.classification == "ai":
                    stats.ai_posts += 1
                else:
                    stats.human_posts += 1
            else:
                if result.classification == "ai":
                    stats.ai_comments += 1
                else:
                    stats.human_comments += 1

            color = "red" if result.classification == "ai" else "green"
            stats.last_badge = f"[{color}]{item_type.upper()} {result.classification.upper()} ({result.ai_probability:.2f})[/{color}]"
            stats.push_event(f"[W{worker_id}] {item_type} {item_id[-8:]} -> {result.classification} ({result.ai_probability:.2f})")
        except Exception as exc:
            stats.errors += 1
            db.save_detection(
                table=table,
                pk_col=pk_col,
                item_id=item_id,
                detector_name=cfg.detector,
                model_version="",
                ai_probability=None,
                classification="error",
                raw_json=None,
                status="error",
                error_message=str(exc),
            )
            stats.push_event(f"[red][W{worker_id}] ERROR {item_id[-8:]}: {exc}[/red]")
        finally:
            queue.task_done()


async def run_pipeline(cfg: AuditConfig, resume: bool, report_only: bool) -> None:
    cfg.ensure_dirs()
    console = Console()
    db = AuditDB(cfg.db_path)

    if report_only:
        report = generate_reports(cfg, db)
        console.print(f"[bold green]Reports generated in {cfg.output_dir}[/bold green]")
        console.print(f"Posts AI%: {report['posts']['breakdown']['ai_pct_of_classified']}%")
        console.print(f"Comments AI%: {report['comments']['breakdown']['ai_pct_of_classified']}%")
        db.close()
        return

    run_id = str(uuid.uuid4())[:8]
    db.record_run_start(
        {
            "run_id": run_id,
            "target_url": cfg.target_url,
            "started_at_utc": utc_now_iso(),
            "detector_name": cfg.detector,
            "min_words_threshold": cfg.min_words,
            "ai_score_threshold": cfg.ai_threshold,
            "burst_window_seconds": cfg.burst_window_seconds,
            "burst_min_comments": cfg.burst_min_comments,
        }
    )

    detector = build_detector(cfg.detector, cfg.detector_api_key, cfg.ai_threshold)
    stats = PipelineStats(target_posts=cfg.max_posts)
    queue: asyncio.Queue[tuple[str, str, str, int] | None] = asyncio.Queue()

    if resume:
        for pending_item in db.fetch_pending():
            await queue.put(pending_item)
        stats.queue_depth = queue.qsize()
        stats.push_event(f"Resumed {stats.queue_depth} pending items from checkpoint.")

    async with httpx.AsyncClient() as client:
        with create_live_dashboard(stats, console) as live:
            workers = [
                asyncio.create_task(_consumer_worker(i + 1, cfg, db, detector, client, queue, stats))
                for i in range(cfg.concurrency)
            ]

            async def _refresh_loop() -> None:
                while True:
                    live.update(render_dashboard(stats))
                    await asyncio.sleep(0.25)

            refresher = asyncio.create_task(_refresh_loop())
            try:
                await run_producer(cfg, db, queue, stats)
                for _ in workers:
                    await queue.put(None)
                await queue.join()
                await asyncio.gather(*workers)
                stats.status_line = "Generating NumPy statistical report..."
                live.update(render_dashboard(stats))
            finally:
                refresher.cancel()

    db.record_run_finish(run_id, utc_now_iso())
    report = generate_reports(cfg, db)
    db.close()

    console.print(f"\n[bold green]Audit complete.[/bold green] Outputs saved to [cyan]{cfg.output_dir}[/cyan]")
    console.print(
        f"Posts AI%: [bold]{report['posts']['breakdown']['ai_pct_of_classified']}%[/bold] | "
        f"Comments AI%: [bold]{report['comments']['breakdown']['ai_pct_of_classified']}%[/bold] | "
        f"Suspected Bursts: [bold]{report['temporal_behavior']['suspected_burst_count']}[/bold]"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LinkedIn AI Audit Pipeline")
    parser.add_argument("--url", help="Target LinkedIn page URL")
    parser.add_argument("--cdp", help="Chrome CDP URL (default: http://127.0.0.1:9222)")
    parser.add_argument("--detector", choices=["gptzero", "pangram", "originality", "local", "mock"], help="AI detector backend")
    parser.add_argument("--max-posts", type=int, help="Max posts to scrape (default: 100)")
    parser.add_argument("--max-comments", type=int, help="Max comments per post (default: 10)")
    parser.add_argument("--min-words", type=int, help="Minimum words before AI detection (default: 45)")
    parser.add_argument("--resume", action="store_true", help="Resume pending detections from SQLite checkpoint")
    parser.add_argument("--report-only", action="store_true", help="Regenerate CSV/JSON/Markdown reports from SQLite")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AuditConfig()
    if args.url:
        cfg.target_url = args.url
    if args.cdp:
        cfg.cdp_url = args.cdp
    if args.detector:
        cfg.detector = args.detector
    if args.max_posts is not None:
        cfg.max_posts = args.max_posts
    if args.max_comments is not None:
        cfg.max_comments_per_post = args.max_comments
    if args.min_words is not None:
        cfg.min_words = args.min_words

    asyncio.run(run_pipeline(cfg, resume=args.resume, report_only=args.report_only))


if __name__ == "__main__":
    main()
