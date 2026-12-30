# LinkedIn AI Audit Pipeline

A fault-tolerant, producer-consumer scraping, AI-detection, and NumPy statistical reporting pipeline built to investigate how much content on a live LinkedIn home feed is AI-generated.

Designed for **journalistic reproducibility**: attaches to an existing logged-in Chrome session via Chrome DevTools Protocol (CDP), checkpoints every item in real time to SQLite, excludes short-text false positives (`< 45 words`), and exports fact-checkable CSV/JSON audit logs alongside publication-ready charts.

![LinkedIn Home Feed AI Audit — Desklib DeBERTa-v3-large](output/desklib_charts.png)

---

## Key Findings (n = 100 Home Feed Posts)

We scraped **100 posts** from a live LinkedIn `/feed/foryou/` session (**94 classified**, **6 excluded** as `< 45` words, **0 errors**) and re-scored the exact same dataset across three open-source AI text detectors to compare sensitivity on modern LLM writing:

| Model | Era / Architecture | AI-Generated | Human-Written | Mean AI Score |
|---|---|---:|---:|---:|
| `Hello-SimpleAI/chatgpt-detector-roberta` | 2023 RoBERTa (GPT-3.5 era) | 0 (0.0%) | 94 (100.0%) | 0.0062 |
| `fakespot-ai/roberta-base-ai-text-detection-v1` | Modern RoBERTa-base | 11 (11.7%) | 83 (88.3%) | 0.1499 |
| **`desklib/ai-text-detector-v1.01`** | **DeBERTa-v3-large (mean pooling)** | **49 (52.13%)** | **45 (47.87%)** | **0.5180** |

### Desklib Distribution Stats (NumPy)
* **Mean:** `0.5180` | **Median:** `0.5850` | **Std Dev:** `0.4130`
* **IQR:** `[0.0566, 0.9895]` (`p25`–`p75`)

> **Methodology Note:** AI detectors produce noisy scores on very short text and can vary sharply depending on training era and language. This sample includes some non-English posts (e.g., Bengali), whereas Desklib DeBERTa is primarily benchmarked on English text. All results should be interpreted as *model-estimated probabilities*, not definitive proof of authorship.

---

## Features & Architecture

* **Visible CDP Attachment (B-Roll Friendly):** Uses Playwright `connect_over_cdp` to attach to your already-open, logged-in Google Chrome window—no headless browser, no credential handling, smooth scrolling of `<main id="workspace">`, and a high-contrast `rich` live terminal dashboard.
* **Async Producer-Consumer Pipeline:** While the browser scrapes posts (and optional comments), a concurrent `asyncio` worker pool runs AI detection in parallel.
* **Real-Time Checkpointing:** Every scraped post, comment, and detection score is committed immediately to SQLite (`WAL` mode) so crashes resume seamlessly with `--resume`.
* **Pluggable Detectors:** Supports:
  * `local` — **`desklib/ai-text-detector-v1.01`** (default local model)
  * `gptzero` — GPTZero API
  * `pangram` — Pangram Labs API
  * `originality` — Originality.ai API
  * `mock` — Deterministic local dry-run mode
* **Short-Text Safeguard:** Posts/comments under `MIN_WORDS` (default `45`) are flagged `too_short_to_classify` and excluded from AI% denominators.
* **3-Tier Timestamp Resolution:** LinkedIn Snowflake URN bit-decoding → DOM `datetime` → relative string fallback with explicit precision tagging.
* **NumPy Statistical Report & Charts:** Exports `audit_posts.csv`, `audit_comments.csv`, `audit_full.json`, `report_stats.json`, `report_summary.md`, and `desklib_charts.png`.

---

## Project Structure

```text
linkedin-ai-audit/
├── main.py              # CLI entrypoint (producer-consumer pipeline + dashboard)
├── rescore.py           # Re-score already-scraped SQLite posts with a new model
├── plot_report.py       # Generate 2x2 dark-themed NumPy + Matplotlib chart dashboard
├── requirements.txt
├── .env.example
└── src/
    ├── config.py        # Environment-backed AuditConfig
    ├── db.py            # SQLite WAL checkpoint store
    ├── detectors.py     # Pluggable detectors (Desklib, GPTZero, Pangram, Originality, Mock)
    ├── dashboard.py     # Rich live terminal dashboard
    ├── scraper.py       # Playwright CDP scraper (classic + 2026 /feed/foryou/ DOMs)
    ├── report.py        # NumPy statistics + CSV/JSON/Markdown exporters
    └── timestamps.py    # 3-tier timestamp extraction & latency helpers
```

---

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```
For local inference with `desklib/ai-text-detector-v1.01`:
```powershell
pip install torch transformers matplotlib
```

### 2. Configure Environment
```powershell
Copy-Item .env.example .env
```
Edit `.env` to set `TARGET_URL` (e.g., `https://www.linkedin.com/feed/`), `DETECTOR`, and (if using an API detector) `DETECTOR_API_KEY`.

### 3. Launch Chrome with Remote Debugging
```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="$env:LOCALAPPDATA\Google\Chrome\LinkedInDebugProfile" https://www.linkedin.com/feed/
```
Log into LinkedIn in that window.

### 4. Run the Pipeline
```powershell
# Full audit using local Desklib DeBERTa
python main.py --detector local --max-posts 100

# Resume pending detections from checkpoint
python main.py --resume

# Re-score existing posts in data/audit.db without re-scraping
python rescore.py

# Generate 2x2 NumPy charts
python plot_report.py
```

---

## Privacy & Public Repo Checklist

Before pushing publicly, make sure **not** to commit:
* `.env` (contains API keys/config)
* `data/audit.db` (raw scraped feed data)
* `output/audit_posts.csv`, `output/audit_full.json` (contains scraped post text & author handles)

You can safely commit the code, `README.md`, and `output/desklib_charts.png` (aggregate visualization only).
