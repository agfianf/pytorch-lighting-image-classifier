"""Small inline SVG charts for the report. Colours are the CSS variables defined in html.py."""
import html
import math
from typing import Dict, List, Optional, Sequence

W, H = 560, 250
LEFT, RIGHT, TOP, BOTTOM = 46, 16, 12, 30


def _ticks(low: float, high: float, count: int = 5) -> List[float]:
    span = high - low
    if span <= 0:
        return [low]
    raw = span / count
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    return [round(i * step, 10) for i in range(first, int(math.floor(high / step + 1e-9)) + 1)]


def _tick_label(value: float) -> str:
    return f"{value:.6g}" if abs(value) >= 1e-4 or value == 0 else f"{value:.1e}"


def line_chart(
    series: Dict[str, Sequence[float]],
    x: Sequence[float],
    x_name: str,
    y_range: Optional[Sequence[float]] = None,
    mark: Optional[float] = None,
    mark_name: str = "",
    digits: int = 3,
) -> str:
    """Lines over a shared x axis, one colour per series in the given order, with a legend from two series on."""
    values = [v for ys in series.values() for v in ys if math.isfinite(v)]
    if not values or not len(x):
        return '<p class="muted">No data.</p>'
    low, high = y_range or (min(values), max(values))
    if y_range is None:
        pad = (high - low) * 0.08 or max(abs(high) * 0.1, 1e-3)
        low, high = (max(0.0, low - pad) if low >= 0 else low - pad), high + pad
    x0, x1 = x[0], x[-1]

    def px(v):
        return LEFT + (W - LEFT - RIGHT) * ((v - x0) / (x1 - x0) if x1 > x0 else 0.5)

    def py(v):
        return TOP + (H - TOP - BOTTOM) * (1 - (min(max(v, low), high) - low) / (high - low))

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(", ".join(series))} by {html.escape(x_name)}">']
    for t in _ticks(low, high):
        out.append(f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{py(t):.1f}" y2="{py(t):.1f}"/><text x="{LEFT - 6}" y="{py(t) + 4:.1f}" text-anchor="end">{_tick_label(t)}</text>')
    whole = all(float(v).is_integer() for v in x)
    for t in _ticks(x0, x1, 6):
        if not whole or float(t).is_integer():
            out.append(f'<text x="{px(t):.1f}" y="{H - 12}" text-anchor="middle">{_tick_label(t)}</text>')
    for i, ys in enumerate(series.values(), start=1):
        points = [f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, ys) if math.isfinite(b)]
        if len(points) == 1:
            cx, cy = points[0].split(",")
            out.append(f'<circle class="dot s{i}" cx="{cx}" cy="{cy}" r="4"/>')
        out.append(f'<polyline class="line s{i}" points="{" ".join(points)}"/>')
    if mark is not None:
        anchor, shift = ("end", -6) if px(mark) > W * 0.6 else ("start", 6)
        out.append(f'<line class="mark" x1="{px(mark):.1f}" x2="{px(mark):.1f}" y1="{TOP}" y2="{H - BOTTOM}"/><text x="{px(mark) + shift:.1f}" y="{H - BOTTOM - 6}" text-anchor="{anchor}">{html.escape(mark_name)}</text>')
    step = (W - LEFT - RIGHT) / max(1, len(x) - 1)
    for k, a in enumerate(x):
        tip = f"{x_name} {_tick_label(a)}" + "".join(f"\n{n}: {ys[k]:.{digits}f}" for n, ys in series.items() if k < len(ys))
        out.append(f'<g class="col" data-tip="{html.escape(tip)}"><rect x="{px(a) - step / 2:.1f}" y="{TOP}" width="{step:.1f}" height="{H - TOP - BOTTOM}"/><line x1="{px(a):.1f}" x2="{px(a):.1f}" y1="{TOP}" y2="{H - BOTTOM}"/></g>')
    out.append("</svg>")
    return (legend(list(series)) if len(series) > 1 else "") + "".join(out)


def legend(names: Sequence[str]) -> str:
    return '<p class="legend">' + "".join(f'<span><i class="s{i}"></i>{html.escape(n)}</span>' for i, n in enumerate(names, start=1)) + "</p>"


def share_bar(parts: Dict[str, float], unit: str = "s") -> str:
    """One whole split into parts, with the legend carrying the numbers."""
    total = sum(parts.values())
    if total <= 0:
        return ""
    blocks = "".join(f'<b class="s{i}" style="flex-grow:{v / total:.4f}" data-tip="{html.escape(n)}: {v:.1f} {unit} ({v / total:.0%})"></b>' for i, (n, v) in enumerate(parts.items(), start=1) if v > 0)
    names = "".join(f'<span><i class="s{i}"></i>{html.escape(n)} {v:.1f} {unit}, {v / total:.0%}</span>' for i, (n, v) in enumerate(parts.items(), start=1))
    return f'<div class="share">{blocks}</div><p class="legend">{names}</p>'


def confusion_table(matrix, classes: Sequence[str]) -> str:
    """Rows are the true class; the shade is the share of that class."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in classes)
    rows = []
    for i, name in enumerate(classes):
        total = max(1, int(matrix[i].sum()))
        cells = "".join(
            f'<td class="cell{" dark" if matrix[i][j] / total > 0.55 else ""}" style="--v:{matrix[i][j] / total:.3f}">{int(matrix[i][j]):,}<small>{matrix[i][j] / total:.1%}</small></td>'
            for j in range(len(classes))
        )
        rows.append(f"<tr><th>{html.escape(name)}</th>{cells}</tr>")
    return f'<div class="scroll"><table class="cm"><thead><tr><th>true \\ answer</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
