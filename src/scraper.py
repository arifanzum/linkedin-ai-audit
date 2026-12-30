from __future__ import annotations

import asyncio
import hashlib
import random
import re
from datetime import datetime, timezone
from typing import Any

from playwright.async_api import Page, async_playwright

from .config import AuditConfig
from .dashboard import PipelineStats
from .db import AuditDB
from .timestamps import compute_latency_seconds, resolve_timestamp, utc_now_iso


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _extract_handle_from_url(url: str) -> str:
    if not url:
        return ""
    m = re.search(r"linkedin\.com/(in|company)/([^/?#]+)", url)
    return f"{m.group(1)}/{m.group(2)}" if m else ""


def _fallback_urn(prefix: str, text: str, author: str) -> str:
    digest = hashlib.sha1(f"{author}|{text[:200]}".encode("utf-8")).hexdigest()[:16]
    return f"urn:local:{prefix}:{digest}"


async def _human_sleep(cfg: AuditConfig) -> None:
    await asyncio.sleep(random.uniform(cfg.action_jitter_min, cfg.action_jitter_max))


async def _extract_visible_posts(page: Page, max_comments: int) -> list[dict[str, Any]]:
    """Extract currently loaded posts and their expanded comments via DOM evaluation.
    Supports both classic LinkedIn (data-urn) and 2026 /feed/foryou/ (componentkey) DOMs.
    """
    script = """
    (maxComments) => {
      const classicNodes = Array.from(document.querySelectorAll('div[data-urn^="urn:li:activity:"], div.feed-shared-update-v2'));
      const modernNodes = Array.from(document.querySelectorAll('div[role="listitem"][componentkey^="update-card-focus"], div[componentkey^="update-card-focus"]'));
      const postNodes = classicNodes.length > 0 ? classicNodes : modernNodes;

      return postNodes.map((node) => {
        const urn = node.getAttribute('data-urn') || node.getAttribute('data-id') || node.getAttribute('componentkey') || '';
        const postLinkEl = node.querySelector('a[href*="/feed/update/"], a.app-aware-link[href*="urn:li:activity"], a[href*="/posts/"]');
        const postUrl = postLinkEl ? postLinkEl.href.split('?')[0] : (urn.startsWith('urn:li:') ? `https://www.linkedin.com/feed/update/${urn}/` : window.location.href);

        let authorEl = node.querySelector('.update-components-actor__title span[aria-hidden="true"], .feed-shared-actor__name span[aria-hidden="true"]');
        let authorLinkEl = node.querySelector('a.update-components-actor__meta-link, a.update-components-actor__image, a.feed-shared-actor__container-link');
        if (!authorLinkEl) {
          authorLinkEl = node.querySelector('a[href*="/in/"], a[href*="/company/"]');
        }
        const authorUrl = authorLinkEl ? authorLinkEl.href.split('?')[0] : '';
        let authorName = authorEl ? authorEl.innerText.trim() : '';

        let textEl = node.querySelector('.update-components-text, .feed-shared-update-v2__description, .feed-shared-text');
        let text = textEl ? textEl.innerText.trim() : '';

        const timeEl = node.querySelector('time, .update-components-actor__sub-description span[aria-hidden="true"], .feed-shared-actor__sub-description span[aria-hidden="true"]');
        const domDatetime = timeEl ? (timeEl.getAttribute('datetime') || '') : '';
        let timeRaw = timeEl ? timeEl.innerText.trim() : '';

        // Modern /feed/foryou/ fallback parsing from structured innerText
        if (!text) {
          const lines = (node.innerText || '').split('\\n').map(l => l.trim()).filter(Boolean);
          const filtered = lines.filter(l => l !== 'Feed post' && l !== '… more' && l !== 'Show translation');
          if (!authorName && filtered.length > 0) {
            authorName = filtered[0];
          }
          if (!timeRaw) {
            const timeLine = filtered.find(l => /^\\d+\\s*(s|m|h|d|w|mo|y)\\b/i.test(l));
            if (timeLine) timeRaw = timeLine;
          }
          const bodyLines = filtered.filter((l, idx) => {
            if (idx === 0 && l === authorName) return false;
            if (/^\\d+\\s*(s|m|h|d|w|mo|y)\\b/i.test(l)) return false;
            if (/^(Like|Comment|Repost|Send|Follow|\\+ Follow)$/i.test(l)) return false;
            return true;
          });
          text = bodyLines.join('\\n').trim();
        }

        const commentNodes = Array.from(node.querySelectorAll('article.comments-comment-entity, div.comments-comment-item'));
        const comments = commentNodes.slice(0, maxComments).map((c) => {
          const cUrn = c.getAttribute('data-id') || c.getAttribute('data-urn') || '';
          const isReply = c.classList.contains('comments-comment-entity--reply') || c.closest('.comments-replies-list') !== null;
          const cAuthorEl = c.querySelector('.comments-comment-meta__description-title, .comments-post-meta__name-text span[aria-hidden="true"]');
          const cAuthorName = cAuthorEl ? cAuthorEl.innerText.trim() : '';
          const cAuthorLinkEl = c.querySelector('a.comments-comment-meta__description-container, a.comments-post-meta__actor-link, a[href*="/in/"], a[href*="/company/"]');
          const cAuthorUrl = cAuthorLinkEl ? cAuthorLinkEl.href.split('?')[0] : '';
          const cTextEl = c.querySelector('.comments-comment-item__main-content, .comments-comment-entity__content');
          const cText = cTextEl ? cTextEl.innerText.trim() : '';
          const cTimeEl = c.querySelector('time, .comments-comment-meta__data');
          const cDomDatetime = cTimeEl ? (cTimeEl.getAttribute('datetime') || '') : '';
          const cTimeRaw = cTimeEl ? cTimeEl.innerText.trim() : '';
          return {
            urn: cUrn,
            is_reply: isReply,
            author_name: cAuthorName,
            author_url: cAuthorUrl,
            text: cText,
            dom_datetime: cDomDatetime,
            time_raw: cTimeRaw,
          };
        });

        return {
          urn,
          post_url: postUrl,
          author_name: authorName,
          author_url: authorUrl,
          text,
          dom_datetime: domDatetime,
          time_raw: timeRaw,
          comments,
        };
      });
    }
    """
    return await page.evaluate(script, max_comments)


async def _try_expand_comments(page: Page, post_urn: str) -> None:
    """Quickly click the comment button for a post without hanging if missing/0 comments."""
    if not post_urn:
        return
    try:
        container = page.locator(f'div[data-urn="{post_urn}"]').first
        if await container.count() == 0:
            return
        await container.scroll_into_view_if_needed(timeout=2500)
        btn = container.locator('button[aria-label*="comment" i], button.comment-button, button:has-text("Comment")').first
        if await btn.count() > 0 and await btn.is_visible():
            await btn.click(timeout=2000)
            await asyncio.sleep(0.8)
    except Exception:
        # Gracefully move on if a post has disabled/missing comments
        return


async def run_producer(
    cfg: AuditConfig,
    db: AuditDB,
    queue: asyncio.Queue[tuple[str, str, str, int] | None],
    stats: PipelineStats,
) -> None:
    """Attach to existing visible Chrome over CDP and scrape posts + comments."""
    async with async_playwright() as p:
        stats.status_line = f"Attaching to Chrome at {cfg.cdp_url}..."
        browser = await p.chromium.connect_over_cdp(cfg.cdp_url)
        if not browser.contexts:
            raise RuntimeError("No open Chrome context found. Ensure Chrome is running with --remote-debugging-port=9222.")
        context = browser.contexts[0]
        page = context.pages[0] if context.pages else await context.new_page()

        if cfg.target_url and cfg.target_url not in page.url:
            stats.status_line = f"Navigating to {cfg.target_url}..."
            await page.goto(cfg.target_url, wait_until="domcontentloaded", timeout=45000)
            await _human_sleep(cfg)

        seen_posts: set[str] = set()
        seen_comments: set[str] = set()
        stagnant_scrolls = 0
        max_stagnant = 12

        while stats.posts_scraped < cfg.max_posts and stagnant_scrolls < max_stagnant:
            stats.status_line = f"Scanning feed ({stats.posts_scraped}/{cfg.max_posts} posts)..."
            raw_posts = await _extract_visible_posts(page, cfg.max_comments_per_post)
            new_found = 0

            for rp in raw_posts:
                if stats.posts_scraped >= cfg.max_posts:
                    break
                text = (rp.get("text") or "").strip()
                if not text:
                    continue
                urn = rp.get("urn") or _fallback_urn("post", text, rp.get("author_name", ""))
                if urn in seen_posts:
                    continue
                seen_posts.add(urn)
                new_found += 1

                # Expand comments for B-roll visibility and to load up to 10 comments
                if rp.get("urn"):
                    await _try_expand_comments(page, rp["urn"])
                    refreshed = await _extract_visible_posts(page, cfg.max_comments_per_post)
                    for cand in refreshed:
                        if cand.get("urn") == rp["urn"]:
                            rp = cand
                            break

                scraped_at = datetime.now(timezone.utc)
                ts_utc, ts_raw, ts_src, ts_prec = resolve_timestamp(
                    urn, rp.get("dom_datetime"), rp.get("time_raw"), scraped_at
                )
                wc = _word_count(text)

                post_record = {
                    "post_urn": urn,
                    "post_url": rp.get("post_url", ""),
                    "author_name": rp.get("author_name", ""),
                    "author_handle": _extract_handle_from_url(rp.get("author_url", "")) or rp.get("author_name", ""),
                    "author_url": rp.get("author_url", ""),
                    "text": text,
                    "word_count": wc,
                    "timestamp_utc": ts_utc,
                    "timestamp_raw": ts_raw,
                    "timestamp_source": ts_src,
                    "timestamp_precision": ts_prec,
                    "scraped_at_utc": utc_now_iso(),
                }

                if not db.post_exists(urn):
                    db.upsert_post(post_record)
                    await queue.put(("post", urn, text, wc))
                    stats.queue_depth = queue.qsize()
                stats.posts_scraped += 1
                stats.last_snippet = text[:90].replace("\n", " ")

                # Process up to max_comments_per_post comments
                for rc in (rp.get("comments") or [])[: cfg.max_comments_per_post]:
                    c_text = (rc.get("text") or "").strip()
                    if not c_text:
                        continue
                    c_urn = rc.get("urn") or _fallback_urn("comment", c_text, rc.get("author_name", ""))
                    if c_urn in seen_comments:
                        continue
                    seen_comments.add(c_urn)

                    c_ts_utc, c_ts_raw, c_ts_src, c_ts_prec = resolve_timestamp(
                        c_urn, rc.get("dom_datetime"), rc.get("time_raw"), scraped_at
                    )
                    c_wc = _word_count(c_text)
                    latency = compute_latency_seconds(ts_utc, c_ts_utc)

                    comment_record = {
                        "comment_urn": c_urn,
                        "post_urn": urn,
                        "parent_comment_urn": None,
                        "reply_depth": 1 if rc.get("is_reply") else 0,
                        "author_name": rc.get("author_name", ""),
                        "author_handle": _extract_handle_from_url(rc.get("author_url", "")) or rc.get("author_name", ""),
                        "author_url": rc.get("author_url", ""),
                        "text": c_text,
                        "word_count": c_wc,
                        "timestamp_utc": c_ts_utc,
                        "timestamp_raw": c_ts_raw,
                        "timestamp_source": c_ts_src,
                        "timestamp_precision": c_ts_prec,
                        "reply_latency_seconds": latency,
                        "scraped_at_utc": utc_now_iso(),
                    }

                    if not db.comment_exists(c_urn):
                        db.upsert_comment(comment_record)
                        await queue.put(("comment", c_urn, c_text, c_wc))
                        stats.queue_depth = queue.qsize()
                    stats.comments_scraped += 1

                await _human_sleep(cfg)

            if new_found == 0:
                stagnant_scrolls += 1
            else:
                stagnant_scrolls = 0

            # Scroll main#workspace directly and click "Show more feed updates" if present
            await page.evaluate("""() => {
                const ws = document.querySelector('#workspace') || document.querySelector('main');
                if (ws) {
                    ws.scrollTo({ top: ws.scrollHeight, behavior: 'smooth' });
                } else {
                    window.scrollBy({ top: 1800, behavior: 'smooth' });
                }
                const buttons = Array.from(document.querySelectorAll('button'));
                const loadMore = buttons.find(b => /show more feed updates|load more|see more/i.test((b.innerText || '').trim()));
                if (loadMore) loadMore.click();
            }""")
            await _human_sleep(cfg)

        stats.status_line = "Scraping complete — draining AI detection queue..."
