from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.config import AuditConfig
from src.db import AuditDB


def main() -> None:
    cfg = AuditConfig()
    cfg.ensure_dirs()
    db = AuditDB(cfg.db_path)
    posts = db.fetch_all_posts()
    db.close()

    classified = [p for p in posts if p.get("ai_probability") is not None]
    short_posts = [p for p in posts if p.get("classification") == "too_short_to_classify"]

    probs = np.array([float(p["ai_probability"]) for p in classified], dtype=np.float64)
    words = np.array([int(p["word_count"]) for p in classified], dtype=np.float64)
    ai_mask = probs >= cfg.ai_threshold
    human_mask = ~ai_mask

    ai_count = int(np.sum(ai_mask))
    human_count = int(np.sum(human_mask))
    short_count = len(short_posts)
    total_classified = ai_count + human_count

    mean_p = float(np.mean(probs))
    median_p = float(np.median(probs))
    std_p = float(np.std(probs))
    p25 = float(np.percentile(probs, 25))
    p75 = float(np.percentile(probs, 75))

    # High-contrast dark theme (looks great on video / journalism graphics)
    plt.style.use("dark_background")
    bg = "#0f1117"
    panel_bg = "#161b26"
    ai_color = "#ff5c5c"
    human_color = "#2ecc71"
    short_color = "#6b7280"
    accent = "#38bdf8"

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=bg)
    fig.suptitle(
        "LinkedIn Home Feed AI Audit — Desklib DeBERTa-v3-large (n = 100 Posts)",
        fontsize=16,
        fontweight="bold",
        color="white",
        y=0.97,
    )

    # 1. Classification Donut Chart
    ax1 = axes[0, 0]
    ax1.set_facecolor(panel_bg)
    sizes = [ai_count, human_count, short_count]
    labels = [
        f"AI-Generated\n{ai_count} ({ai_count / total_classified * 100:.1f}% of class.)",
        f"Human-Written\n{human_count} ({human_count / total_classified * 100:.1f}% of class.)",
        f"Too Short (<{cfg.min_words}w)\n{short_count} (excluded)",
    ]
    wedges, texts = ax1.pie(
        sizes,
        labels=labels,
        colors=[ai_color, human_color, short_color],
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": bg, "linewidth": 2},
        textprops={"color": "white", "fontsize": 10},
    )
    ax1.text(0, 0, f"{ai_count / total_classified * 100:.1f}%\nAI", ha="center", va="center", fontsize=16, fontweight="bold", color=ai_color)
    ax1.set_title("1. Post Classification Breakdown", fontsize=12, fontweight="bold", pad=12)

    # 2. Score Distribution Histogram (NumPy bins)
    ax2 = axes[0, 1]
    ax2.set_facecolor(panel_bg)
    bins = np.linspace(0.0, 1.0, 11)
    counts, edges = np.histogram(probs, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    bar_colors = [ai_color if c >= cfg.ai_threshold else human_color for c in centers]
    ax2.bar(centers, counts, width=0.088, color=bar_colors, edgecolor=bg, linewidth=1.2)
    ax2.axvline(mean_p, color=accent, linestyle="--", linewidth=2, label=f"Mean = {mean_p:.3f}")
    ax2.axvline(median_p, color="#facc15", linestyle="-", linewidth=2, label=f"Median = {median_p:.3f}")
    ax2.axvspan(p25, p75, color=accent, alpha=0.10, label=f"IQR [{p25:.2f}, {p75:.2f}]")
    ax2.set_xlabel("AI Probability Score (0 = Human, 1 = AI)", fontsize=10)
    ax2.set_ylabel("Number of Posts", fontsize=10)
    ax2.set_title(f"2. Score Distribution (std = {std_p:.3f})", fontsize=12, fontweight="bold", pad=12)
    ax2.legend(loc="upper center", fontsize=9, facecolor=bg, edgecolor="#374151")
    ax2.grid(axis="y", alpha=0.2)

    # 3. Word Count vs AI Probability Scatter
    ax3 = axes[1, 0]
    ax3.set_facecolor(panel_bg)
    ax3.scatter(words[human_mask], probs[human_mask], color=human_color, alpha=0.8, s=42, edgecolors=bg, label="Human")
    ax3.scatter(words[ai_mask], probs[ai_mask], color=ai_color, alpha=0.8, s=42, edgecolors=bg, label="AI")
    ax3.axhline(cfg.ai_threshold, color="#facc15", linestyle="--", linewidth=1.5, alpha=0.8, label=f"Threshold ({cfg.ai_threshold})")
    ax3.set_xlabel("Post Word Count", fontsize=10)
    ax3.set_ylabel("AI Probability Score", fontsize=10)
    ax3.set_title("3. Post Length vs. AI Probability", fontsize=12, fontweight="bold", pad=12)
    ax3.legend(loc="best", fontsize=9, facecolor=bg, edgecolor="#374151")
    ax3.grid(alpha=0.2)

    # 4. Model Comparison Bar Chart (same 94 classified posts)
    ax4 = axes[1, 1]
    ax4.set_facecolor(panel_bg)
    model_names = ["Hello-SimpleAI\n(2023 RoBERTa)", "Fakespot\n(RoBERTa v1)", "Desklib\n(DeBERTa-v3-large)"]
    ai_pcts = np.array([0.0, 11.7, round(ai_count / total_classified * 100.0, 2)])
    bars = ax4.bar(model_names, ai_pcts, color=["#64748b", "#f59e0b", ai_color], width=0.55, edgecolor=bg, linewidth=1.5)
    for bar, val in zip(bars, ai_pcts):
        ax4.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold", color="white")
    ax4.set_ylim(0, max(ai_pcts) + 15)
    ax4.set_ylabel("% of Classified Posts Flagged AI", fontsize=10)
    ax4.set_title("4. AI % by Open-Source Detector (Same 94 Posts)", fontsize=12, fontweight="bold", pad=12)
    ax4.grid(axis="y", alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = cfg.output_dir / "desklib_charts.png"
    fig.savefig(out_path, dpi=200, facecolor=bg)
    plt.close(fig)
    print(f"Saved combined chart: {out_path}")


if __name__ == "__main__":
    main()
