"""``TuningLog.to_html``: one self-contained page from a tuning log - every stage, rung and candidate, with the runs behind them.

Inline SVG and CSS only (numpy for the arithmetic, no scripts, no external files), so the page opens anywhere and travels as one file.
WHY degrees and millimetres: a person reads an error as an angle in degrees or a length in mm; the log and ``gains.json`` stay SI
(mrad / rad), and only this page converts. Gains read per degree (N.m/deg) or per mm (N/mm) for the same reason; bandwidth in Hz.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .log import TuningEvent, TuningLog

DEG_PER_MRAD = 180.0 / math.pi / 1000.0
MAX_POINTS = 700  # per polyline: enough for a smooth curve, small enough to keep the page light
PALETTE = ("#2f6fdf", "#e0702a", "#1f9e74", "#b03aa8", "#c9a227", "#6b7c93")
NUMBER = r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
MRAD_TEXT = re.compile(rf"({NUMBER}) ?mrad")
WN_TEXT = re.compile(rf"\bwn (<=|>=|<|>)? ?({NUMBER})(?: rad/s)?")
RAD_S_TEXT = re.compile(rf"({NUMBER}) rad/s")

CSS = """
:root { --bg: #fbfbfa; --fg: #1d2330; --muted: #5f6b7a; --line: #d9dde3; --card: #ffffff; --accent: #2f6fdf; --good: #1f9e74; --bad: #c8412b;
        --grid: #eceef1; --chip: #eef2f8; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg: #14171c; --fg: #e5e8ee; --muted: #9aa5b4; --line: #2b313b;
        --card: #1b1f26; --accent: #6b9bff; --good: #3fc59a; --bad: #ff7a63; --grid: #242a33; --chip: #222a36; } }
:root[data-theme="dark"] { --bg: #14171c; --fg: #e5e8ee; --muted: #9aa5b4; --line: #2b313b; --card: #1b1f26; --accent: #6b9bff; --good: #3fc59a;
        --bad: #ff7a63; --grid: #242a33; --chip: #222a36; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 8px; border-top: 1px solid var(--line); padding-top: 20px; }
h3 { font-size: 15px; margin: 22px 0 6px; } p.lead { color: var(--muted); margin: 0 0 16px; } .muted { color: var(--muted); }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin: 10px 0 6px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.card .k { color: var(--muted); font-size: 12px; } .card .v { font-size: 17px; font-weight: 600; font-variant-numeric: tabular-nums; }
.good { color: var(--good); } .bad { color: var(--bad); }
.chart { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 6px; margin: 8px 0; overflow-x: auto; }
.chart svg { display: block; width: 100%; height: auto; min-width: 320px; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 10px; }
.table { overflow-x: auto; } table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; } th { color: var(--muted); font-weight: 500; }
td.why { white-space: normal; min-width: 220px; } tr.rejected td { color: var(--muted); } tr.picked td { font-weight: 600; }
.chip { display: inline-block; background: var(--chip); border-radius: 10px; padding: 1px 8px; font-size: 12px; margin-right: 4px; }
ul.notes { margin: 6px 0; padding-left: 18px; } details { margin: 12px 0; } summary { cursor: pointer; color: var(--accent); }
.legend { font-size: 12px; color: var(--muted); margin: 2px 6px 4px; } .legend span { margin-right: 12px; white-space: nowrap; }
.legend i { display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 4px; border-radius: 2px; }
"""


def _e(value: Any) -> str:
    return html.escape(str(value))


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 10 ** digits or magnitude < 1e-4:
        return f"{value:.{digits - 1}e}"
    return f"{value:.{digits}g}"


class Units:
    """One joint's display units: an error in mrad (SI x 1e3) reads in degrees on a rotary joint, in mm on a linear one."""

    def __init__(self, axis: str):
        self.linear = axis == "linear"
        self.length = "mm" if self.linear else "°"
        self.per = "mm" if self.linear else "deg"

    def error(self, mrad: float | None) -> float | None:
        if mrad is None or not math.isfinite(mrad):
            return mrad
        return mrad if self.linear else mrad * DEG_PER_MRAD

    def error_text(self, mrad: float | None) -> str:
        value = self.error(mrad)
        if value is None or not math.isfinite(value):
            return "-"
        return f"{_fmt(value)} mm" if self.linear else f"{_fmt(value)}°"

    def text(self, words: str) -> str:
        """A tuner's label or note with its SI numbers read as this page reads them: mrad -> degrees (or mm), wn rad/s -> Hz."""

        words = MRAD_TEXT.sub(lambda match: self.error_text(float(match.group(1))), words)
        words = WN_TEXT.sub(lambda match: f"bandwidth {match.group(1) + ' ' if match.group(1) else ''}{_fmt(float(match.group(2)) / (2 * math.pi))} Hz", words)
        return RAD_S_TEXT.sub(lambda match: f"{_fmt(float(match.group(1)) / (2 * math.pi))} Hz", words)

    def series(self, metres_or_radians: np.ndarray) -> np.ndarray:
        return metres_or_radians * (1e3 if self.linear else 180.0 / math.pi)

    def kp(self, kp: float) -> str:
        return f"{_fmt(kp / 1e3)} N/mm" if self.linear else f"{_fmt(kp * math.pi / 180.0)} N·m/deg"

    def kd(self, kd: float) -> str:
        return f"{_fmt(kd / 1e3)} N·s/mm" if self.linear else f"{_fmt(kd * math.pi / 180.0)} N·m·s/deg"


def _hz(wn: float | None) -> str:
    return "-" if wn is None or not math.isfinite(wn) else f"{_fmt(wn / (2 * math.pi))} Hz"


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    if not (math.isfinite(low) and math.isfinite(high)) or high <= low:
        return [low]
    raw = (high - low) / max(count, 1)
    power = 10 ** math.floor(math.log10(raw))
    step = min((factor * power for factor in (1, 2, 2.5, 5, 10) if factor * power >= raw), default=raw)
    first = math.ceil(low / step) * step
    return [first + index * step for index in range(int((high - first) / step + 1e-9) + 1)]


def _thin(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) <= MAX_POINTS:
        return x, y
    index = np.linspace(0, len(x) - 1, MAX_POINTS).astype(int)
    return x[index], y[index]


def _frame(x_range: tuple[float, float], y_range: tuple[float, float], x_label: str, y_label: str, width: int, height: int, *, log_x: bool = False):
    """(svg head + axes, x -> px, y -> px)."""

    left, right, top, bottom = 58, 14, 12, 38
    x_low, x_high = x_range
    y_low, y_high = y_range
    if x_high <= x_low:
        x_low, x_high = x_low - 1.0, x_high + 1.0
    if y_high <= y_low:
        pad = abs(y_low) * 0.1 or 1.0
        y_low, y_high = y_low - pad, y_high + pad
    tx = (lambda v: math.log10(v)) if log_x else (lambda v: v)
    xl, xh = tx(x_low), tx(x_high)

    def px(v: float) -> float:
        return left + (tx(v) - xl) / (xh - xl) * (width - left - right)

    def py(v: float) -> float:
        return top + (y_high - v) / (y_high - y_low) * (height - top - bottom)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_e(y_label)} against {_e(x_label)}">',
             f'<rect x="{left}" y="{top}" width="{width - left - right}" height="{height - top - bottom}" fill="none" stroke="var(--line)"/>']
    for tick in _nice_ticks(y_low, y_high):
        y = py(tick)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--grid)"/>'
                     f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="var(--muted)">{_e(_fmt(tick, 3))}</text>')
    if log_x:
        ticks = [10 ** power for power in range(math.floor(xl), math.ceil(xh) + 1) if x_low <= 10 ** power <= x_high]
        for mantissa in (2, 5):
            ticks += [mantissa * 10 ** power for power in range(math.floor(xl), math.ceil(xh) + 1) if x_low <= mantissa * 10 ** power <= x_high]
        ticks = sorted(ticks) or [x_low, x_high]
    else:
        ticks = _nice_ticks(x_low, x_high, 6)
    for tick in ticks:
        x = px(tick)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{height - bottom}" stroke="var(--grid)"/>'
                     f'<text x="{x:.1f}" y="{height - bottom + 15}" text-anchor="middle" font-size="11" fill="var(--muted)">{_e(_fmt(tick, 3))}</text>')
    parts.append(f'<text x="{(left + width - right) / 2:.0f}" y="{height - 6}" text-anchor="middle" font-size="12" fill="var(--muted)">{_e(x_label)}</text>'
                 f'<text x="14" y="{(top + height - bottom) / 2:.0f}" text-anchor="middle" font-size="12" fill="var(--muted)" '
                 f'transform="rotate(-90 14 {(top + height - bottom) / 2:.0f})">{_e(y_label)}</text>')
    return parts, px, py


def line_chart(series: Sequence[dict[str, Any]], *, x_label: str, y_label: str, width: int = 960, height: int = 260) -> str:
    """``series``: {"x", "y", "color", "label", "width"?, "dash"?, "opacity"?}."""

    drawn = [(item, *_thin(np.asarray(item["x"], float), np.asarray(item["y"], float))) for item in series]
    drawn = [(item, x, y) for item, x, y in drawn if len(x) > 1]
    if not drawn:
        return '<p class="muted">no data</p>'
    xs = np.concatenate([x for _, x, _ in drawn])
    ys = np.concatenate([y for _, _, y in drawn])
    low, high = float(np.min(ys)), float(np.max(ys))
    pad = 0.06 * (high - low) if high > low else 1.0
    parts, px, py = _frame((float(np.min(xs)), float(np.max(xs))), (low - pad, high + pad), x_label, y_label, width, height)
    for item, x, y in drawn:
        points = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, y))
        dash = f' stroke-dasharray="{item["dash"]}"' if item.get("dash") else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{item["color"]}" stroke-width="{item.get("width", 1.4)}" '
                     f'stroke-opacity="{item.get("opacity", 1.0)}"{dash}><title>{_e(item.get("label", ""))}</title></polyline>')
    parts.append("</svg>")
    legend = "".join(f'<span><i style="background:{item["color"]}"></i>{_e(item["label"])}</span>' for item, _, _ in drawn if item.get("legend", True))
    return f'<div class="chart">{"".join(parts)}<div class="legend">{legend}</div></div>'


def scatter_chart(points: Sequence[dict[str, Any]], *, x_label: str, y_label: str, width: int = 960, height: int = 280, log_x: bool = False,
                  legend: str = "") -> str:
    """``points``: {"x", "y", "color", "shape" ("o" / "x" / "star"), "title"}."""

    usable = [point for point in points if math.isfinite(point["x"]) and math.isfinite(point["y"]) and (not log_x or point["x"] > 0)]
    if not usable:
        return '<p class="muted">no data</p>'
    xs, ys = [point["x"] for point in usable], [point["y"] for point in usable]
    x_low, x_high = min(xs), max(xs)
    if log_x:
        x_low, x_high = x_low / 1.15, x_high * 1.15
    else:
        span = (x_high - x_low) or abs(x_high) or 1.0
        x_low, x_high = x_low - 0.06 * span, x_high + 0.06 * span
    y_span = (max(ys) - min(ys)) or abs(max(ys)) or 1.0
    parts, px, py = _frame((x_low, x_high), (min(ys) - 0.08 * y_span, max(ys) + 0.08 * y_span), x_label, y_label, width, height, log_x=log_x)
    for point in usable:
        x, y, color, title = px(point["x"]), py(point["y"]), point["color"], f"<title>{_e(point.get('title', ''))}</title>"
        shape = point.get("shape", "o")
        if shape == "x":
            parts.append(f'<g stroke="{color}" stroke-width="1.8">{title}<line x1="{x - 4:.1f}" y1="{y - 4:.1f}" x2="{x + 4:.1f}" y2="{y + 4:.1f}"/>'
                         f'<line x1="{x - 4:.1f}" y1="{y + 4:.1f}" x2="{x + 4:.1f}" y2="{y - 4:.1f}"/></g>')
        elif shape == "star":
            star = " ".join(f"{x + (7 if index % 2 == 0 else 3) * math.sin(index * math.pi / 5):.1f},{y - (7 if index % 2 == 0 else 3) * math.cos(index * math.pi / 5):.1f}"
                            for index in range(10))
            parts.append(f'<polygon points="{star}" fill="{color}" stroke="var(--fg)" stroke-width="0.6">{title}</polygon>')
        elif shape == "square":
            parts.append(f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="none" stroke="{color}" stroke-width="2">{title}</rect>')
        else:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{point.get("r", 4.5)}" fill="{color}" fill-opacity="0.85" stroke="var(--card)">{title}</circle>')
    parts.append("</svg>")
    return f'<div class="chart">{"".join(parts)}<div class="legend">{legend}</div></div>'


def _ramp(fraction: float) -> str:
    """Blue (low) to orange (high): a rung's place in the ladder, a candidate's cost."""

    fraction = min(max(fraction, 0.0), 1.0)
    low, high = (47, 111, 223), (224, 112, 42)
    return "#" + "".join(f"{round(a + (b - a) * fraction):02x}" for a, b in zip(low, high))


def _table(headers: Sequence[str], rows: Sequence[tuple[Sequence[str], str]]) -> str:
    head = "".join(f"<th>{_e(header)}</th>" for header in headers)
    body = []
    for cells, css in rows:
        body.append(f'<tr class="{css}">' + "".join(f'<td class="why">{cell}</td>' if index == len(cells) - 1 else f"<td>{cell}</td>"
                                                   for index, cell in enumerate(cells)) + "</tr>")
    return f'<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _card(key: str, value: str, extra: str = "") -> str:
    return f'<div class="card"><div class="k">{_e(key)}</div><div class="v">{value}</div>{f"<div class=muted>{extra}</div>" if extra else ""}</div>'


def _error_series(log: TuningLog, event: TuningEvent, units: Units, color: str, label: str, *, index: int = 0, **style: Any) -> dict[str, Any] | None:
    traces = log.traces_of(event)
    if len(traces) <= index:
        return None
    trace = traces[index].window()
    if not len(trace.t):
        return None
    return {"x": trace.t - trace.t[0], "y": units.series(trace.q - trace.q_target), "color": color, "label": label, **style}


def _verdict(gates: dict[str, Any], units: Units) -> str:
    rejected = gates.get("rejected")
    if rejected:
        return '<span class="bad">' + _e(units.text("; ".join(rejected))) + "</span>"
    if gates.get("rings"):
        return '<span class="bad">stop: ' + _e(", ".join(gates.get("why") or [])) + "</span>"
    if rejected is not None or "rings" in gates:
        return '<span class="good">passes</span>'
    return ""


def _joint_section(log: TuningLog, joint: str, events: list[TuningEvent], axis: str) -> str:
    units = Units(axis)
    start = next((event for event in events if event.stage == "tune" and event.kind == "start"), None)
    done = next((event for event in events if event.stage == "tune" and event.kind == "done"), None)
    result = next((event for event in events if event.stage == "verify" and event.kind == "result"), None)
    before = next((event for event in events if event.stage == "verify" and event.kind == "before"), None)
    arm_before = next((event for event in events if event.stage == "arm" and event.kind == "before"), None)
    arm_after = next((event for event in events if event.stage == "arm" and event.kind == "after"), None)
    out = [f'<h2 id="{_e(joint)}">{_e(joint)}</h2>']
    if start is not None:
        out.append(f'<p class="lead">{units.per == "mm" and "Linear axis" or "Rotary joint"} · feed-forward held fixed in every run: '
                   f'<span class="chip">{_e(start.data.get("feedforward", "none"))}</span> · damping ratio asked '
                   f'{_e(_fmt((start.data.get("objective") or {}).get("damping_ratio")))}</p>')

    final_before = arm_before.score if arm_before is not None else (before.score if before is not None else None)
    final_after = arm_after.score if arm_after is not None else (result.score if result is not None else None)
    tuned = arm_after.gains if arm_after is not None else (done.gains if done is not None else None)
    cards = []
    if start is not None and start.gains is not None and tuned is not None:
        cards.append(_card("kp  as found → tuned", f"{units.kp(start.gains.kp)} → {units.kp(tuned.kp)}"))
        cards.append(_card("kd  as found → tuned", f"{units.kd(start.gains.kd)} → {units.kd(tuned.kd)}"))
    if final_before is not None and final_after is not None:
        for key, name in (("stop p90", "stop_p90_mrad"), ("tracking RMS", "tracking_rms_mrad")):
            old, new = getattr(final_before, name), getattr(final_after, name)
            css = "good" if math.isfinite(old) and math.isfinite(new) and new < old else ("bad" if math.isfinite(old) and math.isfinite(new) and new > old else "")
            cards.append(_card(f"{key}  before → after", f'{units.error_text(old)} → <span class="{css}">{units.error_text(new)}</span>',
                               "held-out tapes, the whole arm moving" if arm_after is not None else "held-out tapes"))
    ideal = next((event for event in events if event.stage == "ideal" and event.kind == "result"), None)
    if ideal is not None:
        regret, ungraded = ideal.data.get("regret"), ideal.data.get("ungraded")
        if ungraded:
            cards.append(_card("regret vs the search ideal", "ungraded", _e(ungraded)))
        else:
            cards.append(_card("regret vs the search ideal", _e(_fmt(regret, 3)), f"search ideal kp {units.kp(ideal.gains.kp)}, kd {units.kd(ideal.gains.kd)}"))
    out.append(f'<div class="cards">{"".join(cards)}</div>')

    notes = [event.label for event in events if event.stage == "tune" and event.kind == "note"]
    if notes:
        out.append('<ul class="notes">' + "".join(f"<li>{_e(units.text(note))}</li>" for note in notes) + "</ul>")

    # 1 identify
    models = [event for event in events if event.stage == "identify" and event.kind == "model"]
    delay = next((event for event in events if event.stage == "identify" and event.kind == "delay"), None)
    if models:
        out.append("<h3>1 · Identify: J and b (they map bandwidth and damping to kp and kd)</h3>")
        rows = []
        for event in models:
            data = event.data
            inertia_unit = "kg" if units.linear else "kg·m²"
            viscous = data.get("viscous_nm_s_rad")
            rows.append(([_e(units.text(event.label)), f"{_fmt(data.get('inertia_kg_m2'))} {inertia_unit}",
                          (f"{_fmt(viscous / 1e3)} N·s/mm" if units.linear else f"{_fmt(viscous * math.pi / 180)} N·m·s/deg") if viscous is not None else "-",
                          _e(data.get("rows")), _e(_fmt(data.get("condition"))), _e(data.get("source"))], ""))
        out.append(_table(["identified", "J", "b", "rows", "condition", "source"], rows))
        if delay is not None:
            out.append(f'<p class="muted">{_e(units.text(delay.label))}</p>')

    # 1b the held-load probe (tune.held_load)
    held_runs = [event for event in events if event.stage == "hold" and event.kind == "run"]
    held_load = next((event for event in events if event.stage == "hold" and event.kind == "load"), None)
    if held_runs or held_load is not None:
        out.append("<h3>1b · Held load at the reach: each end held from below and from above, slowly</h3>")
        rows = []
        for event in held_runs:
            for end in event.data.get("ends") or []:
                holds = end.get("holds") or []
                target = end.get("target", math.nan)
                where = f"{1e3 * target:+.4g} mm" if units.linear else f"{math.degrees(target):+.4g}°"
                rows.append(([_e(f"{where} from the origin"), *[_e(_fmt(hold.get("torque_nm"))) for hold in holds[:2]],
                              _e(_fmt(end.get("load_nm")))], ""))
        if rows:
            out.append(_table(["end of the reach", "held, approached from inside", "held, approached from outside", "load (their mean)"], rows))
        if held_load is not None:
            out.append(f'<p class="muted">{_e(units.text(held_load.label))}</p>')

    # 2 sweep
    rungs = [event for event in events if event.stage == "sweep" and event.kind == "rung"]
    limit = next((event for event in events if event.stage == "sweep" and event.kind == "limit"), None)
    if rungs:
        out.append("<h3>2 · Sweep: bandwidth up ×1.2 per rung until a hold rings, chatters or crosses</h3>")
        series = []
        for index, event in enumerate(rungs):
            color = "var(--bad)" if event.gates.get("rings") else _ramp(index / max(len(rungs) - 1, 1))
            item = _error_series(log, event, units, color, f"rung {index + 1}: {_hz(event.data.get('wn'))}" + (" (stop)" if event.gates.get("rings") else ""),
                                 width=1.6 if event.gates.get("rings") else 1.2)  # fmt: skip
            if item is not None:
                series.append(item)
        threshold = rungs[0].gates.get("ringing_mrad")
        points = [{"x": event.data.get("wn", math.nan) / (2 * math.pi), "y": units.error(event.score.ringing_mrad) if event.score else math.nan,
                   "color": "var(--bad)" if event.gates.get("rings") else "var(--accent)", "shape": "x" if event.gates.get("rings") else "o",
                   "title": f"{event.label}: ringing {units.error_text(event.score.ringing_mrad if event.score else None)}, crossings "
                            f"{event.score.crossings if event.score else '-'}"} for event in rungs]  # fmt: skip
        legend = f"<span>ringing threshold {units.error_text(threshold)}</span>" if threshold is not None else ""
        if limit is not None:
            legend += f"<span>deploy ≤ {_hz(limit.data.get('wn_max'))}</span><span>{_e(units.text(str(limit.data.get('why'))))}</span>"
        out.append('<div class="charts">' + line_chart(series, x_label="time on the step tape [s]", y_label=f"error [{units.length}]", width=560, height=300)
                   + scatter_chart(points, x_label="bandwidth [Hz]", y_label=f"hold ringing [{units.length}]", log_x=True, legend=legend, width=560, height=300)
                   + "</div>")
        out.append(_table(["rung", "bandwidth", "ζ", "kp", "kd", "ringing", "crossings", "overshoot", "verdict"],
                          [([str(index + 1), _hz(event.data.get("wn")), _e(_fmt(event.data.get("zeta"))), units.kp(event.gains.kp), units.kd(event.gains.kd),
                             units.error_text(event.score.ringing_mrad), _e(event.score.crossings), f"{_fmt(100 * event.score.overshoot)} %", _verdict(event.gates, units)],
                            "rejected" if event.gates.get("rings") else "") for index, event in enumerate(rungs)]))  # fmt: skip

    # 3 refine
    reference = next((event for event in events if event.stage == "refine" and event.kind == "reference"), None)
    candidates = [event for event in events if event.stage == "refine" and event.kind == "candidate"]
    pick = next((event for event in events if event.stage == "refine" and event.kind == "pick"), None)
    if candidates:
        out.append("<h3>3 · Refine: every (bandwidth, ζ) candidate on the evaluation tapes, against the gates</h3>")
        costs = [event.data.get("cost", math.nan) for event in candidates if not event.gates.get("rejected")]
        low, high = (min(costs), max(costs)) if costs else (0.0, 1.0)
        points = []
        for event in candidates:
            rejected = bool(event.gates.get("rejected"))
            fraction = (event.data.get("cost", high) - low) / (high - low) if high > low else 0.0
            points.append({"x": event.data.get("wn", math.nan) / (2 * math.pi), "y": event.data.get("zeta", math.nan), "color": "var(--muted)" if rejected else _ramp(fraction),
                           "shape": "x" if rejected else "o", "title": f"{event.label}: cost {_fmt(event.data.get('cost'))}"})  # fmt: skip
        if reference is not None:
            points.append({"x": reference.data.get("wn", math.nan) / (2 * math.pi), "y": reference.data.get("zeta", math.nan), "color": "var(--fg)",
                           "shape": "square", "title": "as found"})
        if pick is not None and pick.gains is not None:
            chosen = next((event for event in candidates if event.gains == pick.gains), None)
            if chosen is not None:
                points.append({"x": chosen.data.get("wn", math.nan) / (2 * math.pi), "y": chosen.data.get("zeta", math.nan), "color": "var(--good)",
                               "shape": "star", "title": "the pick"})
        legend = "<span>● admissible (blue = lowest cost)</span><span>× rejected by a gate</span><span>□ as found</span><span>★ the pick</span>"
        out.append(scatter_chart(points, x_label="bandwidth [Hz]", y_label="damping ratio ζ", log_x=True, legend=legend))
        rows = []
        if reference is not None and reference.score is not None:
            rows.append((["as found", units.kp(reference.gains.kp), units.kd(reference.gains.kd), _hz(reference.data.get("wn")), _e(_fmt(reference.data.get("zeta"))),
                          units.error_text(reference.score.stop_p90_mrad), units.error_text(reference.score.tracking_rms_mrad), _e(_fmt(reference.data.get("cost"))),
                          "the reference every gate compares against"], ""))  # fmt: skip
        for event in candidates:
            picked = pick is not None and pick.gains == event.gains
            rows.append(([_e(units.text(event.label)), units.kp(event.gains.kp), units.kd(event.gains.kd), _hz(event.data.get("wn")), _e(_fmt(event.data.get("zeta"))),
                          units.error_text(event.score.stop_p90_mrad), units.error_text(event.score.tracking_rms_mrad), _e(_fmt(event.data.get("cost"))),
                          _verdict(event.gates, units) + (" · picked" if picked else "")], "rejected" if event.gates.get("rejected") else ("picked" if picked else "")))  # fmt: skip
        out.append(_table(["candidate", "kp", "kd", "bandwidth", "ζ", "stop p90", "tracking", "cost", "verdict"], rows))
        if pick is not None:
            out.append(f'<p class="muted">{_e(units.text(pick.label))}</p>')

    # 4 verify
    finals = [event for event in events if event.stage == "verify" and event.kind == "final"]
    if before is not None:
        out.append("<h3>4 · Verify: as found and the pick on held-out tapes (another seed)</h3>")
        delivered = result if result is not None and result.traces else None  # no traces: the as-found gains were kept (after = before)
        series = [item for item in (_error_series(log, before, units, PALETTE[5], "as found", width=1.2),
                                    _error_series(log, delivered, units, PALETTE[2], "tuned", width=1.6) if delivered is not None else None) if item]
        if series:
            out.append(line_chart(series, x_label=f"time on held-out tape '{before.tapes[0] if before.tapes else ''}' [s]", y_label=f"error [{units.length}]"))
        rows = [(["as found", units.kp(before.gains.kp), units.kd(before.gains.kd), units.error_text(before.score.stop_p90_mrad),
                  units.error_text(before.score.tracking_rms_mrad), "-", ""], "")]  # fmt: skip
        for event in finals:
            chosen = result is not None and event.gains == result.gains
            rows.append(([_e(units.text(event.label)), units.kp(event.gains.kp), units.kd(event.gains.kd), units.error_text(event.score.stop_p90_mrad),
                          units.error_text(event.score.tracking_rms_mrad), _e(_fmt(event.data.get("cost"))),
                          _verdict(event.gates, units) + (" · beats as found" if event.gates.get("beats_as_found") else " · not 10 % better") + (" · delivered" if chosen else "")],
                         "picked" if chosen else ("rejected" if event.gates.get("rejected") else "")))  # fmt: skip
        out.append(_table(["gains", "kp", "kd", "stop p90", "tracking", "cost", "verdict"], rows))

    # arm check
    checks = [event for event in events if event.stage == "arm" and event.kind in ("check", "back off")]
    if arm_after is not None:
        out.append("<h3>5 · The whole arm moving: every joint's held-out pick-and-place at once</h3>")
        series = [item for item in (_error_series(log, arm_before, units, PALETTE[5], "as found (arm)", width=1.2) if arm_before else None,
                                    _error_series(log, arm_after, units, PALETTE[2], "delivered (arm)", width=1.6)) if item]
        if series:
            out.append(line_chart(series, x_label="time on the first coordinated tape [s]", y_label=f"error [{units.length}]"))
        rows = []
        for event in checks:
            if event.kind == "check":
                rows.append(([f"round {event.data.get('round')}", units.kp(event.gains.kp), units.kd(event.gains.kd), units.error_text(event.score.stop_p90_mrad),
                              units.error_text(event.score.tracking_rms_mrad), units.error_text(event.score.ringing_mrad),
                              '<span class="bad">offends: backs off</span>' if event.gates.get("offends") else '<span class="good">passes</span>'], ""))  # fmt: skip
            else:
                rows.append(([f"back off {event.data.get('round')}", units.kp(event.gains.kp), units.kd(event.gains.kd), "", "", "", _e(units.text(event.label))], "rejected"))
        if rows:
            out.append(_table(["step", "kp", "kd", "stop p90", "tracking", "ringing", "verdict"], rows))

    # oracle
    closed = next((event for event in events if event.stage == "ideal" and event.kind == "closed-form"), None)
    grid = [event for event in events if event.stage == "ideal" and event.kind == "candidate"]
    if ideal is not None:
        out.append("<h3>Oracle: the gains a perfect description gives, and the best a brute-force search finds on the true plant</h3>")
        costs = [event.data.get("cost", math.nan) for event in grid if not event.gates.get("rejected")]
        low, high = (min(costs), max(costs)) if costs else (0.0, 1.0)
        points = [{"x": event.data.get("wn", math.nan) / (2 * math.pi), "y": event.data.get("zeta", math.nan),
                   "color": "var(--muted)" if event.gates.get("rejected") else _ramp((event.data.get("cost", high) - low) / (high - low) if high > low else 0.0),
                   "shape": "x" if event.gates.get("rejected") else "o", "title": f"{event.label}: cost {_fmt(event.data.get('cost'))}"} for event in grid]  # fmt: skip
        if points:
            out.append(scatter_chart(points, x_label="bandwidth on the true model [Hz]", y_label="damping ratio ζ on the true model", log_x=True,
                                     legend="<span>● admissible (blue = lowest cost)</span><span>× rejected by a gate</span>"))
        rows = []
        if closed is not None:
            rows.append((["closed form (true model)", units.kp(closed.gains.kp), units.kd(closed.gains.kd), _e(_fmt(ideal.data.get("closed_form_cost"))),
                          _e(units.text(closed.label)) + ("" if closed.data.get("inside_guard") else " · outside this session's gain guard")], ""))  # fmt: skip
        ungraded = ideal.data.get("ungraded")
        if ungraded:
            rows.append((["search ideal", "-", "-", "-", _e(ungraded)], ""))
        else:
            rows.append((["search ideal", units.kp(ideal.gains.kp), units.kd(ideal.gains.kd), _e(_fmt(ideal.data.get("search_cost"))),
                          f"best of {ideal.data.get('candidates')} candidates under the same gates and feed-forward"], "picked"))  # fmt: skip
        if tuned is not None:
            rows.append((["tuned", units.kp(tuned.kp), units.kd(tuned.kd), _e(_fmt(ideal.data.get("tuned_cost"))),
                          "regret: ungraded" if ungraded else f"regret {_fmt(ideal.data.get('regret'))}"], ""))
        out.append(_table(["gains", "kp", "kd", "cost (vs as found)", ""], rows))
    return "\n".join(out)


def render(log: TuningLog, *, title: str = "pidtuna tuning log") -> str:
    events = log.events
    axes: dict[str, str] = {}
    arm_name = None
    for event in events:
        if event.stage == "tune" and event.kind == "start":
            axes[event.joint] = event.data.get("axis", "rotary")
        if event.stage == "arm" and event.kind == "start":
            arm_name = event.joint
            axes.update(event.data.get("axes") or {})
    joints = [joint for joint in dict.fromkeys(event.joint for event in events) if joint in axes and joint != arm_name]
    if arm_name is not None:
        start = next(event for event in events if event.stage == "arm" and event.kind == "start")
        order = start.data.get("joints") or joints
        joints = [joint for joint in order if joint in joints] + [joint for joint in joints if joint not in order]
    wall = events[-1].wall_s if events else 0.0
    sections = [_joint_section(log, joint, [event for event in events if event.joint == joint], axes.get(joint, "rotary")) for joint in joints]
    arm_notes = [event.label for event in events if event.stage == "arm" and event.kind == "back off"]
    nav = " ".join(f'<a class="chip" href="#{_e(joint)}">{_e(joint)}</a>' for joint in joints)
    head = (f"<h1>{_e(title)}</h1><p class=\"lead\">PD gains only: the feed-forward was an input, held fixed in every run. "
            f"{len(events)} events, {len(log.traces)} runs kept, {_fmt(wall)} s of tuning. Errors read in degrees on rotary joints and in mm on linear "
            f"axes; gains per degree or per mm; bandwidth in Hz.</p><p>{nav}</p>")
    if arm_name is not None and arm_notes:
        head += '<ul class="notes">' + "".join(f"<li>{_e(Units('rotary').text(note))}</li>" for note in arm_notes) + "</ul>"
    rows = []
    for index, event in enumerate(events):
        units = Units(axes.get(event.joint, "rotary"))
        score = event.score
        rows.append(([str(index + 1), _fmt(event.wall_s), _e(event.stage), _e(event.kind), _e(event.joint), _e(units.text(event.label)),
                      units.kp(event.gains.kp) if event.gains else "", units.kd(event.gains.kd) if event.gains else "",
                      units.error_text(score.stop_p90_mrad) if score else "", units.error_text(score.tracking_rms_mrad) if score else "",
                      _verdict(dict(event.gates), units)], "rejected" if event.gates.get("rejected") or event.gates.get("rings") else ""))  # fmt: skip
    table = _table(["#", "t [s]", "stage", "kind", "joint", "label", "kp", "kd", "stop p90", "tracking", "verdict"], rows)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body><main>{head}{''.join(sections)}"
            f"<h2>Every event, in order</h2><details><summary>{len(events)} events (the same ones an observer saw live)</summary>{table}</details>"
            f"</main></body></html>\n")
