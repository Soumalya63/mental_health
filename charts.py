"""Zero-dependency interactive SVG charts for MindPulse Streamlit UI.

Works cleanly offline and without PyArrow, with live mouseover tooltips,
responsive layouts, and styling matched to the teal/slate dashboard theme.
"""

from __future__ import annotations

import html
import json
import uuid

import numpy as np
import pandas as pd
import streamlit.components.v1 as components

_BASE_STYLE = """
<style>
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
  .wrap { position: relative; width: 100%; }
  svg { width: 100%; height: auto; display: block; overflow: visible; }
  .tip {
    position: fixed;
    pointer-events: none;
    background: rgba(15, 23, 42, 0.94);
    color: #F8FAFC;
    padding: 7px 10px;
    border-radius: 8px;
    font-size: 11.5px;
    line-height: 1.4;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.24);
    opacity: 0;
    transition: opacity 0.1s ease;
    z-index: 9999;
    max-width: 240px;
    white-space: nowrap;
  }
  .hv { transition: opacity 0.12s ease, filter 0.12s ease; cursor: crosshair; }
  .hv:hover { opacity: 1 !important; filter: brightness(1.06); }
</style>
"""

_TIP_JS = """
<script>
(function() {
  const tip = document.getElementById("tip_{uid}");
  document.querySelectorAll("[data-tip]").forEach(el => {
    el.addEventListener("mouseenter", e => {
      tip.innerHTML = el.getAttribute("data-tip");
      tip.style.opacity = "1";
    });
    el.addEventListener("mousemove", e => {
      const pad = 12;
      let left = e.clientX + pad;
      let top = e.clientY + pad;
      const rect = tip.getBoundingClientRect();
      if (left + rect.width > window.innerWidth - 6) left = e.clientX - rect.width - pad;
      if (top + rect.height > window.innerHeight - 6) top = e.clientY - rect.height - pad;
      tip.style.left = left + "px";
      tip.style.top = top + "px";
    });
    el.addEventListener("mouseleave", () => { tip.style.opacity = "0"; });
  });
})();
</script>
"""


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _render(svg: str, height: int) -> None:
    uid = uuid.uuid4().hex[:8]
    doc = (
        f"<!doctype html><html><head><meta charset='utf-8'>{_BASE_STYLE}</head>"
        f"<body><div class='wrap'>{svg}</div>"
        f"<div id='tip_{uid}' class='tip'></div>"
        f"{_TIP_JS.replace('{uid}', uid)}</body></html>"
    )
    components.html(doc, height=height + 6, scrolling=False)


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if np.isclose(vmin, vmax):
        return [vmin]
    step = (vmax - vmin) / max(1, count - 1)
    return [vmin + i * step for i in range(count)]


def diverging_bar_chart(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    pred_col: str | None = None,
    height: int = 285,
) -> None:
    if df.empty:
        return
    w = 780
    pad_l, pad_r, pad_t, pad_b = 152, 56, 18, 34
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    vals = df[value_col].astype(float).to_numpy()
    max_abs = max(0.05, float(np.max(np.abs(vals))) * 1.15)
    x_min, x_max = -max_abs, max_abs

    def sx(v: float) -> float:
        return pad_l + (v - x_min) / (x_max - x_min) * plot_w

    zero_x = sx(0.0)
    n = len(df)
    row_h = plot_h / max(1, n)
    bar_h = min(22.0, row_h * 0.64)

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for t in _nice_ticks(x_min, x_max, 5):
        tx = sx(t)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{pad_t + plot_h}" '
            f'stroke="#E2E8F0" stroke-dasharray="3,3" />'
            f'<text x="{tx:.1f}" y="{height - 10}" text-anchor="middle" font-size="11" fill="#64748B">{t:+.2f}</text>'
        )

    parts.append(
        f'<line x1="{zero_x:.1f}" y1="{pad_t - 4}" x2="{zero_x:.1f}" y2="{pad_t + plot_h}" '
        f'stroke="#475569" stroke-width="1.6" />'
    )

    for i, row in df.reset_index(drop=True).iterrows():
        lbl = str(row[label_col])
        val = float(row[value_col])
        cy = pad_t + (i + 0.5) * row_h
        y = cy - bar_h / 2
        bx = zero_x if val >= 0 else sx(val)
        bw = max(2.0, abs(sx(val) - zero_x))
        color = "#0D9488" if val >= 0 else "#EF4444"
        tip = f"<b>{_esc(lbl)}</b><br/>Δ Score: {val:+.3f}"
        if pred_col and pred_col in df.columns:
            tip += f"<br/>New Score: {float(row[pred_col]):.2f} / 10"
        val_x = sx(val) + (6 if val >= 0 else -6)
        anchor = "start" if val >= 0 else "end"

        parts.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1E293B">{_esc(lbl)}</text>'
            f'<rect class="hv" x="{bx:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}" opacity="0.92" data-tip="{_esc(tip)}" />'
            f'<text x="{val_x:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" font-size="11" font-weight="700" fill="{color}">{val:+.2f}</text>'
        )

    parts.append("</svg>")
    _render("".join(parts), height)


def histogram_chart(
    values: np.ndarray | list[float],
    bins: int = 22,
    color: str = "#0D9488",
    ref_line: float | None = None,
    ref_label: str = "Mean",
    x_label: str = "",
    y_label: str = "Count",
    height: int = 265,
) -> None:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return
    counts, edges = np.histogram(arr, bins=bins)
    w = 560
    pad_l, pad_r, pad_t, pad_b = 46, 16, 20, 40
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_min, x_max = float(edges[0]), float(edges[-1])
    y_max = max(1, int(counts.max())) * 1.12

    def sx(v: float) -> float:
        return pad_l + (v - x_min) / max(1e-9, x_max - x_min) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - (v / y_max) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for t in _nice_ticks(0, y_max, 5):
        ty = sy(t)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" stroke="#E2E8F0" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748B">{int(round(t))}</text>'
        )

    for i, c in enumerate(counts):
        x0, x1 = sx(float(edges[i])), sx(float(edges[i + 1]))
        bw = max(1.5, x1 - x0 - 1.5)
        y = sy(float(c))
        bh = pad_t + plot_h - y
        tip = f"Range: <b>{edges[i]:.2f} – {edges[i + 1]:.2f}</b><br/>Count: <b>{int(c):,}</b>"
        parts.append(
            f'<rect class="hv" x="{x0 + 0.75:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(0.0, bh):.1f}" '
            f'rx="2.5" fill="{color}" opacity="0.86" data-tip="{_esc(tip)}" />'
        )

    for t in _nice_ticks(x_min, x_max, 6):
        tx = sx(t)
        parts.append(
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-size="10.5" fill="#64748B">{t:.2f}</text>'
        )

    if ref_line is not None and x_min <= ref_line <= x_max:
        rx = sx(ref_line)
        parts.append(
            f'<line x1="{rx:.1f}" y1="{pad_t}" x2="{rx:.1f}" y2="{pad_t + plot_h}" stroke="#0F172A" stroke-width="2" stroke-dasharray="5,4" />'
            f'<text x="{rx + 5:.1f}" y="{pad_t + 11}" font-size="10.5" font-weight="700" fill="#0F172A">{_esc(ref_label)}: {ref_line:.2f}</text>'
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">{_esc(x_label)}</text>'
    )
    parts.append("</svg>")
    _render("".join(parts), height)


def boxplot_chart(
    df: pd.DataFrame,
    cat_col: str,
    val_col: str,
    order: list[str],
    colors: dict[str, str],
    height: int = 265,
) -> None:
    if df.empty:
        return
    present = [c for c in order if c in set(df[cat_col].unique())]
    if not present:
        return
    w = 560
    pad_l, pad_r, pad_t, pad_b = 44, 16, 18, 36
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    y_min = float(df[val_col].min()) - 0.25
    y_max = float(df[val_col].max()) + 0.25

    def sy(v: float) -> float:
        return pad_t + plot_h - (v - y_min) / max(1e-9, y_max - y_min) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for t in _nice_ticks(y_min, y_max, 5):
        ty = sy(t)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" stroke="#E2E8F0" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748B">{t:.1f}</text>'
        )

    slot = plot_w / len(present)
    box_w = min(64.0, slot * 0.5)
    for i, cat in enumerate(present):
        s = df.loc[df[cat_col] == cat, val_col].dropna().astype(float)
        if s.empty:
            continue
        vmin, q1, med, q3, vmax = (
            float(s.min()),
            float(s.quantile(0.25)),
            float(s.median()),
            float(s.quantile(0.75)),
            float(s.max()),
        )
        cx = pad_l + (i + 0.5) * slot
        col = colors.get(cat, "#0D9488")
        tip = (
            f"<b>{_esc(cat)}</b> (n={len(s):,})<br/>"
            f"Median: <b>{med:.2f}</b> · IQR: {q1:.2f}–{q3:.2f}<br/>"
            f"Min–Max: {vmin:.2f}–{vmax:.2f}"
        )
        parts.append(
            f'<line x1="{cx:.1f}" y1="{sy(vmin):.1f}" x2="{cx:.1f}" y2="{sy(vmax):.1f}" stroke="{col}" stroke-width="2" />'
            f'<line x1="{cx - box_w * 0.3:.1f}" y1="{sy(vmin):.1f}" x2="{cx + box_w * 0.3:.1f}" y2="{sy(vmin):.1f}" stroke="{col}" stroke-width="2" />'
            f'<line x1="{cx - box_w * 0.3:.1f}" y1="{sy(vmax):.1f}" x2="{cx + box_w * 0.3:.1f}" y2="{sy(vmax):.1f}" stroke="{col}" stroke-width="2" />'
            f'<rect class="hv" x="{cx - box_w / 2:.1f}" y="{sy(q3):.1f}" width="{box_w:.1f}" height="{max(2.0, sy(q1) - sy(q3)):.1f}" '
            f'rx="5" fill="{col}" fill-opacity="0.72" stroke="{col}" stroke-width="1.6" data-tip="{_esc(tip)}" />'
            f'<line x1="{cx - box_w / 2:.1f}" y1="{sy(med):.1f}" x2="{cx + box_w / 2:.1f}" y2="{sy(med):.1f}" stroke="#0F172A" stroke-width="2.4" />'
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{_esc(cat)}</text>'
        )

    parts.append("</svg>")
    _render("".join(parts), height)


def scatter_trend_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    color_map: dict[str, str] | None = None,
    x_label: str = "",
    y_label: str = "",
    diag_line: bool = False,
    show_trend: bool = True,
    max_points: int = 450,
    height: int = 285,
) -> None:
    if df.empty:
        return
    plot_df = df.sample(min(max_points, len(df)), random_state=42) if len(df) > max_points else df
    w = 560
    pad_l, pad_r, pad_t, pad_b = 46, 18, 22, 42
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = plot_df[x_col].astype(float).to_numpy()
    ys = plot_df[y_col].astype(float).to_numpy()
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    if diag_line:
        lo = min(x_min, y_min) - 0.15
        hi = max(x_max, y_max) + 0.15
        x_min = y_min = lo
        x_max = y_max = hi
    else:
        dx = max(0.2, (x_max - x_min) * 0.05)
        dy = max(0.2, (y_max - y_min) * 0.06)
        x_min, x_max = x_min - dx, x_max + dx
        y_min, y_max = y_min - dy, y_max + dy

    def sx(v: float) -> float:
        return pad_l + (v - x_min) / max(1e-9, x_max - x_min) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - (v - y_min) / max(1e-9, y_max - y_min) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for t in _nice_ticks(y_min, y_max, 5):
        ty = sy(t)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" stroke="#E2E8F0" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748B">{t:.1f}</text>'
        )
    for t in _nice_ticks(x_min, x_max, 5):
        tx = sx(t)
        parts.append(
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-size="10.5" fill="#64748B">{t:.1f}</text>'
        )

    for _, row in plot_df.iterrows():
        xv = float(row[x_col])
        yv = float(row[y_col])
        col = "#0D9488"
        extra = ""
        if color_col and color_map:
            cat = str(row[color_col])
            col = color_map.get(cat, "#0D9488")
            extra = f"<br/>{_esc(color_col.replace('_', ' '))}: <b>{_esc(cat)}</b>"
        tip = f"{_esc(x_label or x_col)}: <b>{xv:.2f}</b><br/>{_esc(y_label or y_col)}: <b>{yv:.2f}</b>{extra}"
        parts.append(
            f'<circle class="hv" cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="3.6" fill="{col}" opacity="0.58" data-tip="{_esc(tip)}" />'
        )

    if diag_line:
        parts.append(
            f'<line x1="{sx(x_min):.1f}" y1="{sy(y_min):.1f}" x2="{sx(x_max):.1f}" y2="{sy(y_max):.1f}" '
            f'stroke="#0F172A" stroke-width="2" stroke-dasharray="6,4" />'
        )
    elif show_trend and len(xs) >= 3:
        slope, intercept = np.polyfit(xs, ys, 1)
        tx0, tx1 = x_min, x_max
        parts.append(
            f'<line x1="{sx(tx0):.1f}" y1="{sy(slope * tx0 + intercept):.1f}" '
            f'x2="{sx(tx1):.1f}" y2="{sy(slope * tx1 + intercept):.1f}" '
            f'stroke="#0F172A" stroke-width="2.2" />'
        )

    # Legend for color categories
    if color_col and color_map:
        lx = pad_l
        for label, col in color_map.items():
            parts.append(
                f'<circle cx="{lx + 5}" cy="9" r="4" fill="{col}" />'
                f'<text x="{lx + 13}" y="13" font-size="10.5" fill="#475569" font-weight="600">{_esc(label)}</text>'
            )
            lx += max(58, len(label) * 6.8 + 26)

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">{_esc(x_label)}</text>'
    )
    parts.append("</svg>")
    _render("".join(parts), height)


def horizontal_bar_chart(
    labels: list[str],
    values: list[float],
    tooltips: list[str] | None = None,
    color: str = "#0D9488",
    value_fmt: str = ".2f",
    height: int = 310,
) -> None:
    if not labels:
        return
    w = 600
    max_lbl_len = max(len(str(l)) for l in labels)
    pad_l = min(210, max(98, int(max_lbl_len * 6.8 + 16)))
    pad_r, pad_t, pad_b = 54, 14, 18
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    vmax = max(1e-6, max(values) * 1.14)
    n = len(labels)
    row_h = plot_h / n
    bar_h = min(20.0, row_h * 0.66)

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for i, (lbl, val) in enumerate(zip(labels, values)):
        cy = pad_t + (i + 0.5) * row_h
        bw = max(2.0, (val / vmax) * plot_w)
        tip = tooltips[i] if tooltips else f"<b>{_esc(lbl)}</b><br/>{format(val, value_fmt)}"
        disp_lbl = lbl if len(lbl) <= 28 else lbl[:26] + "…"
        parts.append(
            f'<text x="{pad_l - 8}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#1E293B">{_esc(disp_lbl)}</text>'
            f'<rect class="hv" x="{pad_l}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}" opacity="0.9" data-tip="{_esc(tip)}" />'
            f'<text x="{pad_l + bw + 6:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="700" fill="#334155">{format(val, value_fmt)}</text>'
        )
    parts.append("</svg>")
    _render("".join(parts), height)


def grouped_bar_chart(
    categories: list[str],
    series: dict[str, tuple[list[float], str]],
    y_min: float = 0.6,
    y_max: float = 1.02,
    height: int = 235,
) -> None:
    w = 560
    pad_l, pad_r, pad_t, pad_b = 46, 16, 26, 40
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sy(v: float) -> float:
        return pad_t + plot_h - (v - y_min) / max(1e-9, y_max - y_min) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for t in _nice_ticks(y_min, 1.0, 5):
        ty = sy(t)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" stroke="#E2E8F0" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748B">{t:.2f}</text>'
        )

    lx = pad_l
    for s_name, (_, s_col) in series.items():
        parts.append(
            f'<rect x="{lx}" y="4" width="10" height="10" rx="2" fill="{s_col}" />'
            f'<text x="{lx + 15}" y="13" font-size="11" font-weight="600" fill="#334155">{_esc(s_name)}</text>'
        )
        lx += len(s_name) * 7.2 + 34

    n_cat = len(categories)
    n_ser = len(series)
    slot = plot_w / max(1, n_cat)
    bar_w = min(38.0, (slot * 0.66) / max(1, n_ser))
    group_w = bar_w * n_ser + 6 * (n_ser - 1)

    for ci, cat in enumerate(categories):
        gx = pad_l + (ci + 0.5) * slot - group_w / 2
        for si, (s_name, (vals, s_col)) in enumerate(series.items()):
            v = float(vals[ci])
            bx = gx + si * (bar_w + 6)
            by = sy(v)
            bh = max(2.0, pad_t + plot_h - by)
            tip = f"<b>{_esc(cat)}</b><br/>{_esc(s_name)}: <b>{v:.4f}</b>"
            parts.append(
                f'<rect class="hv" x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{s_col}" opacity="0.92" data-tip="{_esc(tip)}" />'
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#334155">{v:.3f}</text>'
            )
        short = cat.replace("Random Forest ", "RF ")
        parts.append(
            f'<text x="{pad_l + (ci + 0.5) * slot:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">{_esc(short)}</text>'
        )

    parts.append("</svg>")
    _render("".join(parts), height)


def vertical_bar_chart(
    labels: list[str],
    values: list[int],
    colors: list[str],
    height: int = 215,
) -> None:
    w = 620
    pad_l, pad_r, pad_t, pad_b = 42, 16, 20, 34
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    vmax = max(1, max(values)) * 1.18

    def sy(v: float) -> float:
        return pad_t + plot_h - (v / vmax) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for t in _nice_ticks(0, vmax, 4):
        ty = sy(t)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{w - pad_r}" y2="{ty:.1f}" stroke="#E2E8F0" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748B">{int(round(t))}</text>'
        )

    slot = plot_w / max(1, len(labels))
    bw = min(72.0, slot * 0.56)
    for i, (lbl, val, col) in enumerate(zip(labels, values, colors)):
        cx = pad_l + (i + 0.5) * slot
        by = sy(val)
        bh = max(2.0, pad_t + plot_h - by)
        tip = f"<b>{_esc(lbl)}</b><br/>Students: <b>{val:,}</b>"
        parts.append(
            f'<rect class="hv" x="{cx - bw / 2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{col}" opacity="0.92" data-tip="{_esc(tip)}" />'
            f'<text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">{val:,}</text>'
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{_esc(lbl)}</text>'
        )
    parts.append("</svg>")
    _render("".join(parts), height)


def _interp_color(val: float) -> str:
    v = max(-1.0, min(1.0, val))
    if v >= 0:
        # White (#F8FAFC) -> Teal (#0D9488)
        r = int(248 + (13 - 248) * v)
        g = int(250 + (148 - 250) * v)
        b = int(252 + (136 - 252) * v)
    else:
        t = -v
        # White (#F8FAFC) -> Red (#DC2626)
        r = int(248 + (220 - 248) * t)
        g = int(250 + (38 - 250) * t)
        b = int(252 + (38 - 252) * t)
    return f"rgb({r},{g},{b})"


def heatmap_chart(
    corr_mat: pd.DataFrame,
    labels: list[str],
    height: int = 330,
) -> None:
    n = len(labels)
    w = 560
    pad_l, pad_r, pad_t, pad_b = 92, 16, 12, 52
    plot_w = w - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    cw = plot_w / n
    ch = plot_h / n

    parts = [f'<svg viewBox="0 0 {w} {height}">']
    for r in range(n):
        parts.append(
            f'<text x="{pad_l - 8}" y="{pad_t + (r + 0.5) * ch + 4:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#334155">{_esc(labels[r])}</text>'
        )
        for c in range(n):
            val = float(corr_mat.iloc[r, c])
            bg = _interp_color(val)
            fg = "#FFFFFF" if abs(val) >= 0.52 else "#0F172A"
            x = pad_l + c * cw
            y = pad_t + r * ch
            tip = f"<b>{_esc(labels[r])} × {_esc(labels[c])}</b><br/>Pearson r = <b>{val:+.3f}</b>"
            parts.append(
                f'<rect class="hv" x="{x + 1.5:.1f}" y="{y + 1.5:.1f}" width="{cw - 3:.1f}" height="{ch - 3:.1f}" rx="4" fill="{bg}" data-tip="{_esc(tip)}" />'
                f'<text x="{x + cw / 2:.1f}" y="{y + ch / 2 + 4:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{fg}" pointer-events="none">{val:.2f}</text>'
            )

    for c in range(n):
        tx = pad_l + (c + 0.5) * cw
        parts.append(
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#334155">{_esc(labels[c])}</text>'
        )
    parts.append("</svg>")
    _render("".join(parts), height)
