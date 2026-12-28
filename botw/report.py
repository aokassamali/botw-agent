"""Print session measures and build a self-contained map and report beside each log."""

import argparse
import math
from html import escape
from pathlib import Path

from .metrics import compute
from .record import load_run
from .state import LANDMARKS, PLATEAU_STEPS

COUNTS = ("koroks", "shrines_found", "shrines_cleared", "towers")


def _rows(m):
    yield "Game seconds", f"{m['seconds']:.2f}"
    yield "Decisions", str(m["decisions"])
    yield f"Cells ({m['cell_size']:g} units)", str(m["coverage"])
    yield "Damage (quarter hearts)", str(m["damage"])
    yield "Deaths", str(m["deaths"])
    yield "Repetition", f"{m['repetition']:.2%}"
    yield "Skill variety", "—" if m["variety"] is None else f"{m['variety']:.3f}"
    for name, share in m["time_split"].items():
        yield name.title(), f"{share:.2%}"
    for name in COUNTS:
        yield name.replace("_", " ").title(), str(m["collectibles"].get(name, "—"))
    for step in PLATEAU_STEPS:
        t = m["progress"].get(step.name)
        yield step.name, "—" if t is None else f"{t:.2f} s"


def comparison(labels, stats):
    """Return the same comparison as aligned plain text and a table for the browser."""
    columns = [dict(_rows(m)) for m in stats]
    rows = [["Measure", *labels]] + [[k, *(column[k] for column in columns)] for k in columns[0]]
    widths = [max(map(len, col)) for col in zip(*rows)]
    text = "\n".join("  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip() for row in rows)
    table = "<table>"
    for i, row in enumerate(rows):
        table += "<tr>"
        for j, value in enumerate(row):
            tag = "th" if not i or not j else "td"
            table += f"<{tag}>{escape(value)}</{tag}>"
        table += "</tr>"
    return text, table + "</table>"


def _map(run, m, *, overview=False):
    """Use one equal scale for both world axes. Loads interrupt the recorded route."""
    size = m["cell_size"]
    cells = [(*map(int, key.split(",")), n) for key, n in m["visits"].items()]
    path = []
    start = run["meta"].get("start_position")
    if start:
        path.append(("M", start))
    move = not path
    episode = None
    for row in run["steps"]:
        if episode is not None and episode != row.get("episode"):
            move = True
        episode = row.get("episode")
        if row.get("loading"):
            move = True
        else:
            path.append(("M" if move else "L", row["position"]))
            move = row.get("dead", False)

    points = [p for _, p in path]
    if overview or not points:
        points += list(LANDMARKS.values())
    xs, _, zs = zip(*points)
    scale = min(760 / (max(xs) - min(xs) + 2 * size), 380 / (max(zs) - min(zs) + 2 * size))
    cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2

    def xy(p):
        return 480 + (p[0] - cx) * scale, 240 + (p[2] - cz) * scale

    label = "Great Plateau landmarks" if overview else "Visit counts and route"
    parts = [f'<svg viewBox="0 0 960 480" role="img" aria-label="{label}" xmlns="http://www.w3.org/2000/svg">',
             '<rect width="960" height="480" fill="#edf2e9"/>']
    peak = max(m["visits"].values(), default=1)
    for i, j, n in cells:
        x, y = xy((i * size, 0, j * size))
        side = size * scale
        shade = 0.12 + 0.73 * math.log1p(n) / math.log1p(peak)
        parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{side:.2f}" height="{side:.2f}" '
                     f'fill="#147567" fill-opacity="{shade:.3f}" stroke="#edf2e9" stroke-width="0.4">'
                     f'<title>Cell {i}, {j} · {n} visits</title></rect>')
    if path:
        d = " ".join(f"{cmd}{x:.2f},{y:.2f}" for cmd, p in path for x, y in [xy(p)])
        parts.append(f'<path d="{d}" fill="none" stroke="#23365d" stroke-width="2" stroke-linejoin="round"/>')
        for p, title, color, r in ((path[0][1], "Start", "#2276c9", 9), (path[-1][1], "End", "#c64222", 6)):
            x, y = xy(p)
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="white" '
                         f'stroke-width="2"><title>{title} · {_position(p)}</title></circle>')
    if overview:
        for name, p in LANDMARKS.items():
            x, y = xy(p)
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#8e4816"/>'
                         f'<text x="{x:.2f}" y="{y-13:.2f}" text-anchor="middle">{escape(name)}</text>')
    else:
        for shot in run["shots"]:
            if shot["position"]:
                x, y = xy(shot["position"])
                f = shot["game_frame"]
                parts.append(f'<circle id="point-{f}" class="point" cx="{x:.2f}" cy="{y:.2f}" r="10"/>')
    length = 10 ** math.floor(math.log10(155 / scale))
    while length * scale < 66:
        length *= 2
    parts.append(f'<path d="M24 456h{length*scale:.1f}" stroke="#25433d" stroke-width="3"/>'
                 f'<text x="24" y="447">{length:g} units</text><text x="900" y="36">↑ N</text></svg>')
    return "".join(parts)


def _position(p):
    return ", ".join(f"{v:.2f}" for v in p) if p else "Unavailable"


_STYLE = """
body{margin:32px auto;padding:0 20px;max-width:1160px;background:#faf9f5;color:#193b34;
font:16px/1.5 system-ui,sans-serif}h1,h2{line-height:1.15;font-weight:650}h2{margin:1.7em 0 .6em}
small{color:#476963}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;text-align:left;border-bottom:1px solid #d3dfd6}
th{font-weight:600}svg{display:block;width:100%;border-radius:8px}
svg text{fill:#173633;font-weight:600;paint-order:stroke;stroke:#edf2e9;stroke-width:4}
.point{display:none;stroke:#c64222;fill:white;stroke-width:4}
.point.active{display:block}.strip{display:flex;gap:10px;overflow:auto;padding:6px 0}
.strip a{color:inherit;text-decoration:none;font-size:.85rem}.strip a:hover,.strip a:focus{color:#ab351c}
img{width:250px;display:block;border-radius:5px}.panels{display:grid;grid-template-columns:1fr 1fr;gap:26px}
.scroll{max-height:560px;overflow:auto}.bar{display:grid;grid-template-columns:78px 1fr 64px;
align-items:center;gap:12px;margin:12px 0}.track{background:#e4ebe4}.track div{height:14px;background:#147567}
@media(max-width:760px){.panels{grid-template-columns:1fr}}
"""


def _page(title, body):
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"/>'
            '<meta name="viewport" content="width=device-width, initial-scale=1"/>'
            f'<title>{escape(title)}</title><style>{_STYLE}</style></head>'
            f'<body><h1>{escape(title)}</h1>{body}</body></html>\n')


def _detail(run, m):
    meta = run["meta"]
    parts = [f'<small>{escape(str(meta.get("started", "")))} · {escape(str(meta.get("build")))} · '
             f'{meta["step"]} frames per game second</small>',
             f'<p>{m["seconds"]:.1f} game seconds · {m["decisions"]} decisions · '
             f'{m["coverage"]} cells · {m["damage"]} quarter hearts lost · {m["deaths"]} deaths</p>',
             '<h2>Coverage</h2><p>North is up. +x runs east to the right and +z south down the page. '
             f'Darker cells have more visits ({m["cell_size"]:g} units per cell). '
             'Blue marks the start and orange the end.</p>', _map(run, m)]
    if run["shots"]:
        parts.append('<p>Hover over or focus a thumbnail to locate it on the map.</p><div class="strip">')
        for shot in run["shots"]:
            f, src = shot["game_frame"], escape(shot["path"])
            parts.append(f'<a href="{src}" data-point="point-{f}"><img src="{src}" loading="lazy" '
                         f'alt="Frame {f}"/>Frame {f}<br/>{_position(shot["position"])}</a>')
        parts.append("""</div><script>
document.querySelectorAll('[data-point]').forEach(a => {
  const p = document.getElementById(a.dataset.point)
  if (p) for (const e of ['mouseenter','mouseleave','focus','blur'])
    a.addEventListener(e, () => p.classList.toggle('active', e === 'mouseenter' || e === 'focus'))
})
</script>""")
    parts += ['<div class="panels"><section><h2>Plateau</h2>', _map(run, m, overview=True),
              '</section><section><h2>Time split</h2>']
    for name, share in m["time_split"].items():
        parts.append(f'<div class="bar">{name.title()}<div class="track"><div style="width:{share:.4%}">'
                     f'</div></div>{share:.1%}</div>')
    variety = "unlabelled" if m["variety"] is None else f'{m["variety"]:.3f}'
    parts.append(f'<p>Repetition {m["repetition"]:.1%} · Skill variety {variety}</p></section></div>')
    records = meta.get("progress")
    for row in run["steps"]:
        if row.get("progress"):
            records = row["progress"]
    counts = m["collectibles"]
    totals = " · ".join(f"{name.replace('_', ' ').capitalize()} {counts.get(name, '—')}" for name in COUNTS)
    if counts.get("tower_names"):
        totals += " (" + ", ".join(counts["tower_names"]) + ")"
    if counts.get("state", "ready") != "ready":
        totals += f" · {counts['state']}"
    parts.append('<h2>Progress</h2><p>' + escape(totals) +
                 '</p><table><tr><th>Step</th><th>First reached</th><th>Last flag reading</th></tr>')
    for step in PLATEAU_STEPS:
        t = m["progress"].get(step.name)
        reading = (records or {}).get("steps", {}).get(step.name)
        flag = step.flag or "Position"
        if step.flag:
            if reading:
                flag = reading.get("flag") or flag
                value = str(reading["value"]) if reading["found"] else "missing"
            else:
                value = "unread"
            flag = f"{flag} · {value}"
        reached = "—" if t is None else f"{t:.2f} s"
        parts.append(f"<tr><td>{step.name}</td><td>{reached}</td><td>{escape(flag)}</td></tr>")
    parts.append('</table><h2>Events</h2><div class="scroll"><table><tr><th>Frame</th><th>Hour</th>'
                 '<th>Kind</th><th>Details</th></tr>')
    for event in run["events"]:
        details = " · ".join(f"{k}={v}" for k, v in event["payload"].items())
        parts.append(f'<tr><td>{event["game_frame"]}</td><td>{escape(str(event.get("hour")))}</td>'
                     f'<td>{escape(event["kind"])}</td><td>{escape(details)}</td></tr>')
    return "".join(parts) + "</table></div>"


def write_report(run_dir):
    """Recompute from the logs, including runs interrupted before summary.json was written."""
    run = load_run(run_dir)
    stats = compute(run)
    title = run["meta"].get("label") or Path(run_dir).name
    (Path(run_dir) / "report.html").write_text(_page(title, _detail(run, stats)), encoding="utf-8")
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    stats = [write_report(path) for path in args.runs]
    text, table = comparison([path.name for path in args.runs], stats)
    print(text)
    if len(args.runs) > 1:
        dest = args.runs[0] / "comparison.html"
        dest.write_text(_page("Run comparison", table), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
