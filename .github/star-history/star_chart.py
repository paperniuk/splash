#!/usr/bin/env python3
"""Draw the fork's star history with its releases marked, as an SVG (.github/workflows/star-history.yml).

LABELS names the releases that brought a new model or feature; every other release is a plain dot.

Usage: star_chart.py STARS.txt RELEASES.tsv OUT.svg
STARS.txt: one ISO time a line (stargazers' starred_at).
RELEASES.tsv: published ISO time, tag, prerelease flag (true/false), tab-separated.
"""
import sys
from datetime import datetime, timedelta, timezone

LABELS = {
    "1.0.2-m1": "First release",
    "1.3.0-m1": "Neural Engine prefill",
    "1.4.0-m1": "Qwen3.8-Flash-Next",
    "1.6.1-m1": "Desktop app",
    "1.7.3-m1": "Inkling-2-Mini",
    "1.7.6-m1": "Qwen4-35B-A3B",
    "1.8.1-m1": "LoRA adapters",
    "1.9.1-m1": "Muse Glimmer 1.5",
    "1.9.3-m1": "Mistral 5 Nano",
}
# Labels kept left of their dot, raised above any label there: to the right
# they would reach into the next month and read as a later release.
LEFT_OF_DOT = {"1.7.3-m1", "1.9.1-m1", "1.9.3-m1"}
WIDTH, HEIGHT = 900, 420
LEFT, RIGHT, TOP, BOTTOM = 60, 30, 40, 50


def when(text):
    return datetime.fromisoformat(text.strip().replace("Z", "+00:00"))


def main(stars_path, releases_path, out_path):
    stars = sorted(when(line) for line in open(stars_path) if line.strip())
    releases = []
    for line in open(releases_path):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3 and parts[2] != "true":
            releases.append((when(parts[0]), parts[1]))
    releases.sort()
    if not stars:
        raise SystemExit("no stars")
    start = min(stars[0], releases[0][0] if releases else stars[0]) - timedelta(days=1)
    # The last star or release ends the axis, so the chart changes only when they do.
    end = max(stars[-1], releases[-1][0] if releases else stars[-1]) + timedelta(hours=12)
    top = max(50, -(-len(stars) * 11 // 10 // 50) * 50)
    span = (end - start).total_seconds()

    def x(t):
        return LEFT + (t - start).total_seconds() / span * (WIDTH - LEFT - RIGHT)

    def y(n):
        return HEIGHT - BOTTOM - n / top * (HEIGHT - TOP - BOTTOM)

    def count_at(t):
        lo, hi = 0, len(stars)
        while lo < hi:
            mid = (lo + hi) // 2
            if stars[mid] <= t:
                lo = mid + 1
            else:
                hi = mid
        return lo

    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
        'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">')
    add('<style>.bg{fill:#ffffff}.axis{stroke:#d0d7de}.grid{stroke:#eaeef2}.text{fill:#57606a;font-size:12px}'
        '.title{fill:#1f2328;font-size:15px;font-weight:600}.line{stroke:#0969da;fill:none;stroke-width:2.5}'
        '.area{fill:#0969da;fill-opacity:0.08}.dot{fill:#ffffff;stroke:#0969da;stroke-width:1.5}'
        '.key{fill:#cf222e;stroke:#ffffff;stroke-width:1.5}.label{fill:#1f2328;font-size:11.5px}'
        '.tick{stroke:#cf222e;stroke-opacity:0.35;stroke-dasharray:2 3}'
        '@media (prefers-color-scheme: dark){.bg{fill:#0d1117}.axis{stroke:#30363d}.grid{stroke:#21262d}'
        '.text{fill:#8b949e}.title{fill:#e6edf3}.line{stroke:#4493f8}.area{fill:#4493f8}'
        '.dot{fill:#0d1117;stroke:#4493f8}.key{fill:#ff7b72;stroke:#0d1117}.label{fill:#e6edf3}'
        '.tick{stroke:#ff7b72}}</style>')
    add(f'<rect class="bg" width="{WIDTH}" height="{HEIGHT}" rx="8"/>')
    add(f'<text class="title" x="{LEFT}" y="24">paperniuk/splash stars: {len(stars)}</text>')
    for n in range(0, top + 1, 100 if top > 300 else 50):
        add(f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(n):.1f}" y2="{y(n):.1f}"/>')
        add(f'<text class="text" x="{LEFT - 8}" y="{y(n) + 4:.1f}" text-anchor="end">{n}</text>')
    month = datetime(start.year, start.month, 1, tzinfo=timezone.utc)
    while month <= end:
        if month >= start:
            add(f'<text class="text" x="{x(month):.1f}" y="{HEIGHT - BOTTOM + 20}" text-anchor="middle">'
                f'{month.strftime("%b %Y")}</text>')
            add(f'<line class="axis" x1="{x(month):.1f}" x2="{x(month):.1f}" y1="{HEIGHT - BOTTOM}" '
                f'y2="{HEIGHT - BOTTOM + 5}"/>')
        month = datetime(month.year + month.month // 12, month.month % 12 + 1, 1, tzinfo=timezone.utc)
    add(f'<line class="axis" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{HEIGHT - BOTTOM}" y2="{HEIGHT - BOTTOM}"/>')

    points = [(x(start), y(0))] + [(x(t), y(i + 1)) for i, t in enumerate(stars)] + [(x(end), y(len(stars)))]
    path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
    add(f'<polygon class="area" points="{path} {x(end):.1f},{y(0):.1f}"/>')
    add(f'<polyline class="line" points="{path}"/>')

    labelled = [(t, tag) for t, tag in releases if tag in LABELS]
    for t, tag in releases:
        n = count_at(t)
        if tag in LABELS:
            continue
        add(f'<circle class="dot" cx="{x(t):.1f}" cy="{y(n):.1f}" r="3"><title>{tag}</title></circle>')
    placed = []  # label boxes (x0, x1, y_top, y_bottom) already drawn

    def collides(x0, x1, ly):
        return any(x0 < b[1] and b[0] < x1 and ly - 12 < b[3] and b[2] < ly + 4 for b in placed)

    def option(anchor, px, py, width):
        # Left of the point the rising curve is lower; right of it, the text must clear where it ends.
        if anchor == "end":
            return px - 6 - width, px - 6, py - 22
        x1 = px + 6 + width
        end_count = count_at(start + timedelta(seconds=(x1 - LEFT) / (WIDTH - LEFT - RIGHT) * span))
        return px + 6, x1, min(py, y(end_count)) - 14

    for t, tag in labelled:
        n = count_at(t)
        px, py = x(t), y(n)
        width = 6.4 * len(f"{LABELS[tag]} {tag}")
        anchors = ["end", "start"] if px - 6 - width >= LEFT + 4 else ["start"]
        anchors = [a for a in anchors if a == "end" or px + 6 + width <= WIDTH - RIGHT] or ["end"]
        if tag in LEFT_OF_DOT:
            anchors = ["end"]
        choice = next(((a, *option(a, px, py, width)) for a in anchors if not collides(*option(a, px, py, width))),
                      None)
        if choice is None:
            anchor = anchors[0]
            x0, x1, ly = option(anchor, px, py, width)
            while collides(x0, x1, ly):
                ly -= 18
        else:
            anchor, x0, x1, ly = choice
        placed.append((x0, x1, ly - 12, ly + 4))
        add(f'<line class="tick" x1="{px:.1f}" x2="{px:.1f}" y1="{py:.1f}" y2="{ly + 4:.1f}"/>')
        add(f'<circle class="key" cx="{px:.1f}" cy="{py:.1f}" r="4.5"><title>{tag}</title></circle>')
        tx = x0 if anchor == "start" else x1
        add(f'<text class="label" x="{tx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{LABELS[tag]} '
            f'<tspan class="text">{tag}</tspan></text>')
    add(f'<circle class="dot" cx="{LEFT + 4}" cy="{HEIGHT - 14}" r="3"/>'
        f'<text class="text" x="{LEFT + 12}" y="{HEIGHT - 10}">release</text>')
    add(f'<circle class="key" cx="{LEFT + 74}" cy="{HEIGHT - 14}" r="4.5"/>'
        f'<text class="text" x="{LEFT + 84}" y="{HEIGHT - 10}">release with a new model or feature</text>')
    add("</svg>")
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
