# LinkedIn AI Audit — Statistical Report

- **Target URL:** `https://www.linkedin.com/feed/`
- **Detector:** `local`
- **Short-text threshold:** `45` words (excluded from AI % denominators)
- **AI classification threshold:** `0.5`

## 1. Posts Breakdown
- Total scraped: **100** | Classified: **94** | Too short: **6** | Errors: **0**
- AI-generated: **49 (52.13%)**
- Human-written: **45 (47.87%)**
- AI score stats: mean `0.518`, median `0.585`, std `0.413`, p25 `0.0566`, p75 `0.9895`

## 2. Comments Breakdown
- Total scraped: **0** | Classified: **0** | Too short: **0** | Errors: **0**
- AI-generated: **0 (0.0%)**
- Human-written: **0 (0.0%)**
- AI score stats: mean `None`, median `None`, std `None`, p25 `None`, p75 `None`

## 3. Bot-to-Bot Interaction Matrix
| Interaction | Count | % of Paired |
|---|---:|---:|
| AI comment on AI post | 0 | 0.0% |
| AI comment on Human post | 0 | 0.0% |
| Human comment on AI post | 0 | 0.0% |
| Human comment on Human post | 0 | 0.0% |

## 4. Reply Frequency & Temporal Bot Behavior
- **Reply Latency (AI comments):** median `Nones`, mean `Nones`, p10 `Nones` (n=0)
- **Reply Latency (Human comments):** median `Nones`, mean `Nones`, p10 `Nones` (n=0)
- **Inter-reply cadence (repeat accounts):** median `Nones`, min `Nones`, std `Nones` (n=0)
- **Suspected coordinated bursts** (≥3 comments within 300s): **0**

### Top Repeat Commenters
| Handle | Replies | Classified | Avg AI Score | Median Latency (s) | Median Inter-Reply (s) |
|---|---:|---:|---:|---:|---:|
