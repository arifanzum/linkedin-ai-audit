from __future__ import annotations

from dataclasses import dataclass, field
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


@dataclass
class PipelineStats:
    target_posts: int = 100
    posts_scraped: int = 0
    comments_scraped: int = 0
    ai_posts: int = 0
    human_posts: int = 0
    too_short_posts: int = 0
    ai_comments: int = 0
    human_comments: int = 0
    too_short_comments: int = 0
    queue_depth: int = 0
    errors: int = 0
    status_line: str = "Initializing CDP connection..."
    last_snippet: str = ""
    last_badge: str = ""
    recent_events: list[str] = field(default_factory=list)

    def push_event(self, msg: str) -> None:
        self.recent_events.append(msg)
        if len(self.recent_events) > 6:
            self.recent_events = self.recent_events[-6:]


def render_dashboard(stats: PipelineStats) -> Panel:
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)

    left = Table(show_header=False, box=None, padding=(0, 1))
    left.add_column("Metric", style="bold cyan")
    left.add_column("Value", style="bold white")
    left.add_row("Posts Scraped", f"{stats.posts_scraped} / {stats.target_posts}")
    left.add_row("Comments Scraped", f"{stats.comments_scraped}")
    left.add_row("Detection Queue", f"{stats.queue_depth}")
    left.add_row("Errors / Retries", f"[yellow]{stats.errors}[/yellow]" if stats.errors else "0")

    right = Table(show_header=False, box=None, padding=(0, 1))
    right.add_column("Category", style="bold magenta")
    right.add_column("Breakdown", style="white")
    right.add_row(
        "Posts",
        f"[red]AI {stats.ai_posts}[/red] | [green]Human {stats.human_posts}[/green] | [dim]Short {stats.too_short_posts}[/dim]",
    )
    right.add_row(
        "Comments",
        f"[red]AI {stats.ai_comments}[/red] | [green]Human {stats.human_comments}[/green] | [dim]Short {stats.too_short_comments}[/dim]",
    )
    right.add_row("Last Item", stats.last_badge or "-")

    grid.add_row(left, right)

    body = Table.grid(expand=True)
    body.add_row(grid)
    body.add_row(Text(""))
    body.add_row(Text(f"Status: {stats.status_line}", style="bold yellow"))
    if stats.last_snippet:
        body.add_row(Text(f"Preview: {stats.last_snippet}", style="dim"))
    if stats.recent_events:
        body.add_row(Text(""))
        for ev in stats.recent_events:
            body.add_row(Text(f"  {ev}", style="white"))

    return Panel(
        body,
        title="[bold white]LINKEDIN AI AUDIT — LIVE PIPELINE[/bold white]",
        border_style="bright_blue",
        padding=(1, 2),
    )


def create_live_dashboard(stats: PipelineStats, console: Console) -> Live:
    return Live(render_dashboard(stats), console=console, refresh_per_second=4, transient=False)
