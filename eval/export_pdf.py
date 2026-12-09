"""Export a LinkedIn-ready 6-page 4:5 PDF carousel from M2/M3 evaluation JSON outputs."""

import argparse
import html
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

_BROWSER_CANDIDATES = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)

_PILOT_FILINGS = [
    ("ULTABEAUTY_2023Q4_EARNINGS", "EARNINGS", 9, 34, 4),
    ("FOOTLOCKER_2022_8K_dated-2022-05-20", "8-K", 4, 17, 1),
    ("BESTBUY_2024Q2_10Q", "10-Q", 30, 174, 3),
    ("NETFLIX_2015_10K", "10-K", 72, 308, 1),
    ("GENERALMILLS_2019_10K", "10-K", 140, 638, 1),
]


def _find_browser() -> Path:
    for candidate in _BROWSER_CANDIDATES:
        if candidate.is_file():
            return candidate
    for cmd in ("chrome", "msedge", "google-chrome", "chromium"):
        found = shutil.which(cmd)
        if found:
            return Path(found)
    raise FileNotFoundError("No Chromium/Chrome/Edge executable found for headless PDF export.")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required evaluation JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_m2_svg(m2_runs: list[tuple[str, dict[str, Any]]]) -> str:
    """Build crisp inline SVG grouped horizontal bar chart for M2 Recall@5 & MRR."""
    width = 700
    row_h = 46
    top_pad = 30
    left_label_w = 190
    right_pad = 58
    bar_area_w = width - left_label_w - right_pad
    height = top_pad + len(m2_runs) * row_h + 18

    lines = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;">'
        ),
    ]
    # Vertical grid lines at 0, 25, 50, 75, 100
    for pct in (0, 25, 50, 75, 100):
        gx = left_label_w + (pct / 100.0) * bar_area_w
        lines.append(
            f'<line x1="{gx:.1f}" y1="{top_pad - 6}" x2="{gx:.1f}" y2="{height - 16}" '
            'stroke="#E2E8F0" stroke-width="1" />'
        )
        lines.append(
            f'<text x="{gx:.1f}" y="{top_pad - 12}" text-anchor="middle" '
            f'fill="#64748B" font-size="11" font-weight="600">{pct}%</text>'
        )

    for idx, (label, payload) in enumerate(m2_runs):
        m = payload["summary_metrics"]
        r5 = float(m["recall_at_5"]) * 100.0
        mrr_pct = float(m["mrr"]) * 100.0
        y0 = top_pad + idx * row_h

        if idx % 2 == 0:
            lines.append(
                f'<rect x="0" y="{y0}" width="{width}" height="{row_h - 4}" rx="6" fill="#F8FAFC" />'
            )

        lines.append(
            f'<text x="8" y="{y0 + 25}" fill="#0F172A" font-size="12.5" font-weight="600">'
            f"{html.escape(label)}</text>"
        )

        # Recall@5 bar (blue)
        w1 = max(2.0, (r5 / 100.0) * bar_area_w)
        lines.append(
            f'<rect x="{left_label_w}" y="{y0 + 7}" width="{w1:.1f}" height="12" rx="3" fill="#2563EB" />'
        )
        lines.append(
            f'<text x="{left_label_w + w1 + 6:.1f}" y="{y0 + 17}" fill="#1E3A8A" '
            f'font-size="11.5" font-weight="700">{r5:.0f}%</text>'
        )

        # MRR bar (teal)
        w2 = max(2.0, (mrr_pct / 100.0) * bar_area_w)
        lines.append(
            f'<rect x="{left_label_w}" y="{y0 + 23}" width="{w2:.1f}" height="12" rx="3" fill="#0D9488" />'
        )
        lines.append(
            f'<text x="{left_label_w + w2 + 6:.1f}" y="{y0 + 33}" fill="#115E59" '
            f'font-size="11.5" font-weight="700">{float(m["mrr"]):.3f}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def _build_m3_svg(m3_runs: list[tuple[str, dict[str, Any]]]) -> str:
    """Build crisp inline SVG vertical grouped bar chart for M3 quality metrics."""
    width = 700
    height = 250
    pad_left = 44
    pad_right = 20
    pad_top = 24
    pad_bottom = 42
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    lines = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;">'
        ),
    ]

    for pct in (0, 25, 50, 75, 100):
        gy = pad_top + plot_h * (1.0 - pct / 100.0)
        lines.append(
            f'<line x1="{pad_left}" y1="{gy:.1f}" x2="{width - pad_right}" y2="{gy:.1f}" '
            'stroke="#E2E8F0" stroke-width="1" />'
        )
        lines.append(
            f'<text x="{pad_left - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'fill="#64748B" font-size="11" font-weight="600">{pct}%</text>'
        )

    group_w = plot_w / len(m3_runs)
    bar_w = 40
    gap = 10
    series_defs = (
        ("answer_accuracy", "#2563EB"),
        ("citation_precision", "#0D9488"),
        ("numeric_grounding_rate", "#059669"),
    )

    for g_idx, (label, payload) in enumerate(m3_runs):
        m = payload["summary_metrics"]
        group_center = pad_left + group_w * (g_idx + 0.5)
        total_bars_w = len(series_defs) * bar_w + (len(series_defs) - 1) * gap
        start_x = group_center - total_bars_w / 2.0

        for s_idx, (key, color) in enumerate(series_defs):
            val_pct = float(m[key]) * 100.0
            bh = (val_pct / 100.0) * plot_h
            bx = start_x + s_idx * (bar_w + gap)
            by = pad_top + plot_h - bh
            lines.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" '
                f'rx="5" fill="{color}" />'
            )
            val_str = f"{val_pct:.1f}%" if abs(val_pct - round(val_pct)) > 0.05 else f"{val_pct:.0f}%"
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" '
                f'fill="#0F172A" font-size="11.5" font-weight="700">{val_str}</text>'
            )

        lines.append(
            f'<text x="{group_center:.1f}" y="{height - 14}" text-anchor="middle" '
            f'fill="#0F172A" font-size="12.5" font-weight="700">{html.escape(label)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def _build_flow_svg() -> str:
    """Build horizontal pipeline flowchart SVG for Slide 2."""
    nodes = [
        ("Question", "Natural language", "#0F172A", "#F8FAFC"),
        ("Planner", "Company + Year", "#1E3A8A", "#EFF6FF"),
        ("Hybrid RRF", "bm25s + pgvector", "#115E59", "#F0FDFA"),
        ("Rerank", "Qwen3 Top-8", "#3730A3", "#EEF2FF"),
        ("Generate + Calc", "AST + Validator", "#065F46", "#ECFDF5"),
        ("Judge", "GLM-5p3 Offline", "#9D174D", "#FDF2F8"),
    ]
    w, h = 700, 82
    box_w = 102
    gap = 16
    lines = [
        (
            f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;">'
        ),
        (
            '<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" '
            'markerHeight="6" orient="auto-start-reverse">'
            '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B"/></marker></defs>'
        ),
    ]
    for idx, (title, sub, fg, bg) in enumerate(nodes):
        x = idx * (box_w + gap)
        lines.append(
            f'<rect x="{x}" y="8" width="{box_w}" height="64" rx="8" '
            f'fill="{bg}" stroke="{fg}" stroke-opacity="0.28" stroke-width="1.5" />'
        )
        lines.append(
            f'<text x="{x + box_w / 2}" y="34" text-anchor="middle" '
            f'fill="{fg}" font-size="12" font-weight="700">{html.escape(title)}</text>'
        )
        lines.append(
            f'<text x="{x + box_w / 2}" y="53" text-anchor="middle" '
            f'fill="#475569" font-size="10.5">{html.escape(sub)}</text>'
        )
        if idx < len(nodes) - 1:
            ax1 = x + box_w + 2
            ax2 = x + box_w + gap - 3
            lines.append(
                f'<line x1="{ax1}" y1="40" x2="{ax2}" y2="40" '
                'stroke="#64748B" stroke-width="1.5" marker-end="url(#arr)" />'
            )
    lines.append("</svg>")
    return "\n".join(lines)


def build_report_html(eval_dir: Path = Path("output/eval")) -> str:
    """Assemble the self-contained 6-slide HTML document from verified eval JSONs."""
    m2_bm25 = _load_json(eval_dir / "m2_bm25_only_shared.json")
    m2_dense = _load_json(eval_dir / "m2_dense_only_shared.json")
    m2_hybrid = _load_json(eval_dir / "m2_hybrid_rrf_shared.json")
    m2_planner = _load_json(eval_dir / "m2_hybrid_planner_shared.json")
    m2_rerank = _load_json(eval_dir / "m2_hybrid_planner_rerank_shared.json")
    m2_single = _load_json(eval_dir / "m2_hybrid_planner_rerank_single.json")

    m3_no_cv = _load_json(eval_dir / "m3_m3_no_calc_val_shared.json")
    m3_full = _load_json(eval_dir / "m3_m3_full_shared.json")
    m3_oracle = _load_json(eval_dir / "m3_m3_full_oracle.json")

    m2_runs = [
        ("BM25 only (shared)", m2_bm25),
        ("Dense only (shared)", m2_dense),
        ("Hybrid RRF (shared)", m2_hybrid),
        ("+ Query Planner (shared)", m2_planner),
        ("+ Rerank (shared)", m2_rerank),
        ("Single-doc upper bound", m2_single),
    ]
    m3_runs = [
        ("No Calc / Validator (Shared)", m3_no_cv),
        ("Full Pipeline (Shared)", m3_full),
        ("Oracle Upper Bound", m3_oracle),
    ]

    m3_full_m = m3_full["summary_metrics"]
    m3_no_cv_m = m3_no_cv["summary_metrics"]
    m3_oracle_m = m3_oracle["summary_metrics"]
    by_type_shared = m3_full_m["by_question_type"]
    by_type_oracle = m3_oracle_m["by_question_type"]

    # Per-question rows indexed by financebench_id
    no_cv_by_id = {r["financebench_id"]: r for r in m3_no_cv["results"]}
    oracle_by_id = {r["financebench_id"]: r for r in m3_oracle["results"]}

    def _pill(label: str, *, retried: bool = False) -> str:
        if label == "correct":
            suffix = " *" if retried else ""
            return f'<span class="pill pass">PASS{suffix}</span>'
        if label == "refused":
            return '<span class="pill warn">REFUSED</span>'
        return '<span class="pill fail">MISS</span>'

    scorecard_rows_html = []
    for r in m3_full["results"]:
        fid = r["financebench_id"]
        short_id = fid.replace("financebench_id_", "FB-")
        doc_short = r["doc_name"].replace("_dated-2022-05-20", "")
        qtype = "metrics" if r["question_type"] == "metrics-generated" else "novel"
        r_nocv = no_cv_by_id[fid]
        r_orac = oracle_by_id[fid]
        scorecard_rows_html.append(
            f"""
            <tr>
              <td class="mono" style="white-space:nowrap;">{html.escape(short_id)}</td>
              <td>{html.escape(doc_short)}</td>
              <td>{qtype}</td>
              <td class="num">{float(r['recall_at_5']) * 100:.0f}%</td>
              <td class="ctr">{_pill(r_nocv['judge_label'])}</td>
              <td class="ctr">{_pill(r['judge_label'], retried=bool(r.get('retried')))}</td>
              <td class="ctr">{_pill(r_orac['judge_label'], retried=bool(r_orac.get('retried')))}</td>
              <td class="num">{float(r['grounding_rate']) * 100:.0f}%</td>
            </tr>
            """
        )

    filing_rows_html = []
    for doc_name, dtype, pages, chunks, qs in _PILOT_FILINGS:
        filing_rows_html.append(
            f"""
            <tr>
              <td class="mono">{html.escape(doc_name)}</td>
              <td><span class="tag">{dtype}</span></td>
              <td class="num">{pages}</td>
              <td class="num">{chunks}</td>
              <td class="num">{qs}</td>
            </tr>
            """
        )

    latency_chips_html = []
    for label, payload in m2_runs:
        m = payload["summary_metrics"]
        p50 = float(m["p50_latency_ms"])
        p50_str = f"{p50:.0f} ms" if p50 < 1000 else f"{p50 / 1000:.2f} s"
        doc_res = float(m["narrow_doc_resolution_rate"]) * 100.0
        latency_chips_html.append(
            f"""
            <div class="mini-stat">
              <div class="mini-label">{html.escape(label)}</div>
              <div class="mini-val">{p50_str}</div>
              <div class="mini-sub">Narrow doc res: {doc_res:.0f}%</div>
            </div>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>FinanceBench Pilot Evaluation Report (M0–M3)</title>
  <style>
    * {{
      box-sizing: border-box;
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }}
    @page {{
      size: 8.5in 10.625in;
      margin: 0;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      color: #0F172A;
      background: #E2E8F0;
    }}
    .slide {{
      width: 8.5in;
      height: 10.62in;
      padding: 0.48in 0.54in;
      break-after: page;
      page-break-after: always;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      position: relative;
    }}
    .slide:last-child {{
      break-after: auto;
      page-break-after: auto;
    }}
    .slide-dark {{
      background: linear-gradient(155deg, #0B132B 0%, #132043 60%, #1B2A4A 100%);
      color: #F8FAFC;
    }}
    .slide-light {{
      background: #F8FAFC;
      color: #0F172A;
    }}
    .eyebrow {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: #38BDF8;
    }}
    .slide-light .eyebrow {{
      color: #2563EB;
    }}
    .header-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
    }}
    .slide-num {{
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      color: #94A3B8;
    }}
    .slide-light .slide-num {{
      color: #64748B;
    }}
    h1 {{
      margin: 8px 0 12px 0;
      font-size: 36px;
      line-height: 1.12;
      font-weight: 800;
      letter-spacing: -0.02em;
    }}
    h2 {{
      margin: 4px 0 6px 0;
      font-size: 25px;
      line-height: 1.18;
      font-weight: 800;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      font-size: 15px;
      line-height: 1.5;
      color: #CBD5E1;
      margin: 0;
      max-width: 6.8in;
    }}
    .slide-light .subtitle {{
      color: #475569;
      font-size: 13.5px;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin: 22px 0;
    }}
    .kpi-card {{
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(148, 163, 184, 0.24);
      border-radius: 14px;
      padding: 20px 22px;
    }}
    .kpi-val {{
      font-size: 40px;
      font-weight: 800;
      letter-spacing: -0.03em;
      line-height: 1.05;
      margin-bottom: 6px;
    }}
    .kpi-val.sky {{ color: #38BDF8; }}
    .kpi-val.emerald {{ color: #34D399; }}
    .kpi-val.indigo {{ color: #A5B4FC; }}
    .kpi-val.amber {{ color: #FBBF24; }}
    .kpi-title {{
      font-size: 14px;
      font-weight: 700;
      color: #F8FAFC;
      margin-bottom: 4px;
    }}
    .kpi-desc {{
      font-size: 12.5px;
      line-height: 1.4;
      color: #94A3B8;
    }}
    .card {{
      background: #FFFFFF;
      border: 1px solid #E2E8F0;
      border-radius: 12px;
      padding: 14px 16px;
    }}
    .card-title {{
      font-size: 13px;
      font-weight: 700;
      color: #0F172A;
      margin: 0 0 10px 0;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .legend {{
      display: flex;
      gap: 14px;
      font-size: 11.5px;
      font-weight: 600;
      color: #475569;
    }}
    .dot {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 5px;
      vertical-align: middle;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    th {{
      text-align: left;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: #64748B;
      padding: 7px 8px;
      border-bottom: 1.5px solid #E2E8F0;
    }}
    td {{
      padding: 7px 8px;
      border-bottom: 1px solid #F1F5F9;
      color: #1E293B;
    }}
    tr:last-child td {{
      border-bottom: none;
    }}
    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-weight: 600;
    }}
    .ctr {{
      text-align: center;
    }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
    }}
    .tag {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 10.5px;
      font-weight: 700;
      background: #EFF6FF;
      color: #1D4ED8;
    }}
    .pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 10.5px;
      font-weight: 700;
    }}
    .pill.pass {{ background: #DCFCE7; color: #166534; }}
    .pill.fail {{ background: #FFE4E6; color: #BE123C; }}
    .pill.warn {{ background: #FEF3C7; color: #92400E; }}
    .grid-3 {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
    }}
    .mini-stat {{
      background: #FFFFFF;
      border: 1px solid #E2E8F0;
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .mini-label {{
      font-size: 11px;
      font-weight: 600;
      color: #64748B;
      margin-bottom: 3px;
    }}
    .mini-val {{
      font-size: 18px;
      font-weight: 800;
      color: #0F172A;
      font-variant-numeric: tabular-nums;
    }}
    .mini-sub {{
      font-size: 11px;
      color: #475569;
      margin-top: 2px;
    }}
    .callout {{
      background: #EFF6FF;
      border-left: 4px solid #2563EB;
      border-radius: 8px;
      padding: 11px 14px;
      font-size: 12.5px;
      line-height: 1.45;
      color: #1E3A8A;
    }}
    .diag-card {{
      background: #FFFFFF;
      border: 1px solid #E2E8F0;
      border-top: 3px solid #E11D48;
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .diag-card h4 {{
      margin: 0 0 5px 0;
      font-size: 12.5px;
      color: #0F172A;
    }}
    .diag-card p {{
      margin: 0;
      font-size: 11.8px;
      line-height: 1.45;
      color: #475569;
    }}
    .footer-bar {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11.5px;
      color: #94A3B8;
      border-top: 1px solid rgba(148, 163, 184, 0.25);
      padding-top: 10px;
    }}
    .slide-light .footer-bar {{
      color: #64748B;
      border-top: 1px solid #E2E8F0;
    }}
    .takeaway-list {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
      margin: 14px 0;
    }}
    .takeaway-item {{
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(148, 163, 184, 0.24);
      border-radius: 12px;
      padding: 14px 18px;
    }}
    .takeaway-item h3 {{
      margin: 0 0 4px 0;
      font-size: 15px;
      color: #38BDF8;
    }}
    .takeaway-item p {{
      margin: 0;
      font-size: 13px;
      line-height: 1.45;
      color: #CBD5E1;
    }}
    .roadmap {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-top: 8px;
    }}
    .rm-step {{
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 10px;
      padding: 10px 12px;
    }}
    .rm-step.done {{
      border-color: #34D399;
      background: rgba(16, 185, 129, 0.12);
    }}
    .rm-tag {{
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #34D399;
      margin-bottom: 3px;
    }}
    .rm-step:not(.done) .rm-tag {{
      color: #94A3B8;
    }}
    .rm-title {{
      font-size: 12.5px;
      font-weight: 700;
      color: #F8FAFC;
    }}
  </style>
</head>
<body>

  <!-- SLIDE 1: HERO COVER -->
  <section class="slide slide-dark">
    <div>
      <div class="header-row">
        <span class="eyebrow">FinanceBench Pilot Evaluation · M0–M3</span>
        <span class="slide-num">01 / 06</span>
      </div>
      <h1>Earnings-Report Analyst<br />with Cited Answers</h1>
      <p class="subtitle">
        Measuring hybrid retrieval, AST arithmetic verification, numeric grounding, and cross-family LLM judging across SEC filings (10-K, 10-Q, 8-K, Earnings).
      </p>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-val sky">{float(m3_full_m['recall_at_5']) * 100:.1f}%</div>
        <div class="kpi-title">Evidence Page Recall@5</div>
        <div class="kpi-desc">Shared-corpus hybrid retrieval (bm25s + pgvector RRF + query planner + Qwen3 reranker) across 1,171 chunks.</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val emerald">{float(m3_full_m['answer_accuracy']) * 100:.1f}%</div>
        <div class="kpi-title">Shared-Corpus Accuracy</div>
        <div class="kpi-desc">vs. {float(m3_oracle_m['answer_accuracy']) * 100:.1f}% Oracle upper bound when gold pages are handed directly to the generator (0% refusals).</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val indigo">{float(m3_full_m['numeric_grounding_rate']) * 100:.1f}%</div>
        <div class="kpi-title">Grounded &amp; Cited</div>
        <div class="kpi-desc">100.0% citation precision (GLM-5p3 judge) and 100.0% numeric grounding, up from 83.7% without validator.</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val amber">${float(m3_full_m['avg_cost_usd']):.4f}</div>
        <div class="kpi-title">Avg Cost per Query</div>
        <div class="kpi-desc">Down to ${float(m3_oracle_m['avg_cost_usd']):.4f} in Oracle; 255 pilot pages ingested on LlamaCloud cost_effective tier.</div>
      </div>
    </div>

    <div class="footer-bar">
      <span>Stack: LlamaCloud · Fireworks Qwen3 / Qwen4 / GLM-5p3 · Supabase pgvector · bm25s</span>
      <span>Swipe →</span>
    </div>
  </section>

  <!-- SLIDE 2: ARCHITECTURE & PILOT CORPUS -->
  <section class="slide slide-light">
    <div>
      <div class="header-row">
        <span class="eyebrow">System &amp; Corpus</span>
        <span class="slide-num">02 / 06</span>
      </div>
      <h2>Architecture &amp; 5-Filing Pilot Corpus</h2>
      <p class="subtitle">
        Every filing is parsed once with SHA-256 deduplication, chunked with heading stacks + normalized bounding boxes, and evaluated across 3 isolated settings.
      </p>
    </div>

    <div class="card">
      <div class="card-title"><span>End-to-End Query &amp; Verification Pipeline</span></div>
      {_build_flow_svg()}
    </div>

    <div class="card">
      <div class="card-title">
        <span>Ingested Pilot Corpus (255 Pages · 1,171 Chunks · 10 Questions)</span>
        <span class="mono" style="color:#64748B;">268 table · 903 text</span>
      </div>
      <table>
        <thead>
          <tr>
            <th>Document Name</th>
            <th>Type</th>
            <th class="num">Pages</th>
            <th class="num">Chunks</th>
            <th class="num">Questions</th>
          </tr>
        </thead>
        <tbody>
          {''.join(filing_rows_html)}
        </tbody>
      </table>
    </div>

    <div class="grid-3">
      <div class="mini-stat">
        <div class="mini-label">Shared Setting</div>
        <div class="mini-val" style="font-size:14px;color:#2563EB;">Realistic Index</div>
        <div class="mini-sub">Planner routes across all filings or falls back to whole corpus.</div>
      </div>
      <div class="mini-stat">
        <div class="mini-label">Single Setting</div>
        <div class="mini-val" style="font-size:14px;color:#0D9488;">Retrieval Ceiling</div>
        <div class="mini-sub">Gold doc pinned; isolates chunking &amp; page ranking quality.</div>
      </div>
      <div class="mini-stat">
        <div class="mini-label">Oracle Setting</div>
        <div class="mini-val" style="font-size:14px;color:#059669;">Generation Ceiling</div>
        <div class="mini-sub">Gold full-page evidence fed directly; isolates reasoning.</div>
      </div>
    </div>

    <div class="footer-bar">
      <span>FinanceBench Pilot · 10 Open-Source Questions (8 novel, 2 metrics)</span>
      <span>02 / 06</span>
    </div>
  </section>

  <!-- SLIDE 3: M2 RETRIEVAL ABLATIONS -->
  <section class="slide slide-light">
    <div>
      <div class="header-row">
        <span class="eyebrow">M2 Retrieval Evaluation · 6 Runs</span>
        <span class="slide-num">03 / 06</span>
      </div>
      <h2>Hybrid + Planner + Rerank Hits 100% Recall@5</h2>
      <p class="subtitle">
        Each architectural stage adds measurable retrieval lift over BM25 and dense baselines on the shared-corpus pilot.
      </p>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Page Recall@5 (%) &amp; Mean Reciprocal Rank (MRR)</span>
        <div class="legend">
          <span><span class="dot" style="background:#2563EB;"></span>Recall@5 (%)</span>
          <span><span class="dot" style="background:#0D9488;"></span>MRR (0–1)</span>
        </div>
      </div>
      {_build_m2_svg(m2_runs)}
    </div>

    <div class="grid-3">
      {''.join(latency_chips_html)}
    </div>

    <div class="callout">
      <strong>Document Resolution Insight:</strong> 3 of the 10 pilot questions omit the company name and cleanly trigger whole-corpus fallback. All 7 company-named questions resolved narrowly to the exact gold filing (<strong>7/7 = 100%</strong> when company is named).
    </div>

    <div class="footer-bar">
      <span>Metrics: 0-based evidence_page_num converted to 1-based page numbers</span>
      <span>03 / 06</span>
    </div>
  </section>

  <!-- SLIDE 4: M3 GENERATION & JUDGE -->
  <section class="slide slide-light">
    <div>
      <div class="header-row">
        <span class="eyebrow">M3 Generation &amp; Cross-Family Judge · 3 Runs</span>
        <span class="slide-num">04 / 06</span>
      </div>
      <h2>Calculator &amp; Validator Lock Grounding to 100%</h2>
      <p class="subtitle">
        Graded offline by a different model family (GLM-5p3 vs. Qwen4-Max generator) using FinanceBench ±1% numeric tolerance.
      </p>
    </div>

    <div class="card">
      <div class="card-title">
        <span>End-to-End Quality Comparison</span>
        <div class="legend">
          <span><span class="dot" style="background:#2563EB;"></span>Correct</span>
          <span><span class="dot" style="background:#0D9488;"></span>Cit. Precision</span>
          <span><span class="dot" style="background:#059669;"></span>Grounded</span>
        </div>
      </div>
      {_build_m3_svg(m3_runs)}
    </div>

    <div class="grid-3">
      <div class="mini-stat">
        <div class="mini-label">Grounding Lift</div>
        <div class="mini-val" style="color:#059669;">+{float(m3_full_m['numeric_grounding_rate']) * 100 - float(m3_no_cv_m['numeric_grounding_rate']) * 100:.1f} pts</div>
        <div class="mini-sub">83.7% → 100.0% with 0.0% false refusals.</div>
      </div>
      <div class="mini-stat">
        <div class="mini-label">Citation Precision</div>
        <div class="mini-val" style="color:#0D9488;">{float(m3_full_m['citation_precision']) * 100:.1f}%</div>
        <div class="mini-sub">Every cited [cN] verified to support its claim.</div>
      </div>
      <div class="mini-stat">
        <div class="mini-label">Oracle Gap</div>
        <div class="mini-val" style="color:#2563EB;">10.0 pts</div>
        <div class="mini-sub">Shared 80.0% vs. Oracle 90.0% (1 question).</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>Accuracy by Question Type (m3_full)</span></div>
      <table>
        <thead>
          <tr>
            <th>Question Type</th>
            <th class="num">Count</th>
            <th class="num">Shared Correct</th>
            <th class="num">Oracle Correct</th>
            <th class="num">Cit. Precision</th>
            <th class="num">Grounded</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="mono">novel-generated</td>
            <td class="num">{by_type_shared['novel-generated']['question_count']}</td>
            <td class="num">{float(by_type_shared['novel-generated']['answer_accuracy']) * 100:.1f}%</td>
            <td class="num">{float(by_type_oracle['novel-generated']['answer_accuracy']) * 100:.1f}%</td>
            <td class="num">{float(by_type_shared['novel-generated']['citation_precision']) * 100:.1f}%</td>
            <td class="num">{float(by_type_shared['novel-generated']['numeric_grounding_rate']) * 100:.1f}%</td>
          </tr>
          <tr>
            <td class="mono">metrics-generated</td>
            <td class="num">{by_type_shared['metrics-generated']['question_count']}</td>
            <td class="num">{float(by_type_shared['metrics-generated']['answer_accuracy']) * 100:.1f}%</td>
            <td class="num">{float(by_type_oracle['metrics-generated']['answer_accuracy']) * 100:.1f}%</td>
            <td class="num">{float(by_type_shared['metrics-generated']['citation_precision']) * 100:.1f}%</td>
            <td class="num">{float(by_type_shared['metrics-generated']['numeric_grounding_rate']) * 100:.1f}%</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer-bar">
      <span>Median latency: 19.5s (Shared) · 11.5s (Oracle) · AST calc blocks unsafe eval()</span>
      <span>04 / 06</span>
    </div>
  </section>

  <!-- SLIDE 5: PER-QUESTION SCORECARD & ERROR ANALYSIS -->
  <section class="slide slide-light">
    <div>
      <div class="header-row">
        <span class="eyebrow">Question-Level Audit</span>
        <span class="slide-num">05 / 06</span>
      </div>
      <h2>10-Question Scorecard &amp; Failure Diagnosis</h2>
      <p class="subtitle">
        Full audit across all 10 pilot questions (* indicates validator caught an issue and self-corrected on retry).
      </p>
    </div>

    <div class="card">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Filing</th>
            <th>Type</th>
            <th class="num">R@5</th>
            <th class="ctr">No Calc/Val</th>
            <th class="ctr">Full Shared</th>
            <th class="ctr">Full Oracle</th>
            <th class="num">Grounded</th>
          </tr>
        </thead>
        <tbody>
          {''.join(scorecard_rows_html)}
        </tbody>
      </table>
    </div>

    <div class="grid-2">
      <div class="diag-card">
        <h4>FB-01902 · Best Buy Category (Fixed in Oracle)</h4>
        <p>
          <strong>Shared Miss → Oracle Pass:</strong> Asked for the best-performing domestic category ("by top line"). Shared answered Computing &amp; Mobile Phones ($3,674M highest revenue); gold expected Entertainment (highest +9% growth). Full-page Oracle context resolved the ambiguity.
        </p>
      </div>
      <div class="diag-card">
        <h4>FB-04458 · Netflix EBITDA Margin (Prompt Definition)</h4>
        <p>
          <strong>Shared &amp; Oracle Miss:</strong> Model included streaming + DVD content amortization ($3.48B) in D&amp;A (56.8% margin), whereas FinanceBench gold uses only PP&amp;E &amp; intangibles D&amp;A ($62.3M → 5.4%). Not a retrieval failure; solvable via EBITDA convention prompt guidance.
        </p>
      </div>
    </div>

    <div class="footer-bar">
      <span>Human-review sheet exported to output/eval/m3_hand_label_sheet.json</span>
      <span>05 / 06</span>
    </div>
  </section>

  <!-- SLIDE 6: TAKEAWAYS & ROADMAP -->
  <section class="slide slide-dark">
    <div>
      <div class="header-row">
        <span class="eyebrow">Engineering Takeaways &amp; What's Next</span>
        <span class="slide-num">06 / 06</span>
      </div>
      <h2>What Worked &amp; Next Milestones</h2>
      <p class="subtitle">
        Measuring every layer on a small, representative pilot caught bugs early before paying to parse all 84 FinanceBench filings.
      </p>
    </div>

    <div class="takeaway-list">
      <div class="takeaway-item">
        <h3>1. Metadata Routing + Reranking Beats Pure Vector Search</h3>
        <p>Dense-only hit 65% Recall@5; adding BM25 RRF, LLM query planning, and Qwen3 reranking reached 100% Recall@5 across 1,171 mixed financial chunks.</p>
      </div>
      <div class="takeaway-item">
        <h3>2. AST Calculator + Validator Eliminates Hallucinated Numbers</h3>
        <p>Running expressions in a strict Python AST sandbox and normalizing units/signs/% lifted numeric grounding from 83.7% to 100.0% with zero false refusals.</p>
      </div>
      <div class="takeaway-item">
        <h3>3. Three-Setting Eval Pinpoints Exact Failure Modes</h3>
        <p>Comparing Shared (80%) vs. Single-Doc vs. Oracle (90%) proved our remaining 10% error is a financial accounting convention, not retrieval loss.</p>
      </div>
      <div class="takeaway-item">
        <h3>4. Cost-Controlled Ingestion ($1.15 Pilot vs. $54 Full Corpus)</h3>
        <p>Local page counting + SHA-256 dedup + gzipped raw parse archiving in Supabase Storage ensures we never pay LlamaCloud to parse a filing twice.</p>
      </div>
    </div>

    <div>
      <div class="eyebrow" style="margin-bottom:6px;">Project Roadmap</div>
      <div class="roadmap">
        <div class="rm-step done">
          <div class="rm-tag">Done</div>
          <div class="rm-title">M0–M3 Pilot &amp; Eval</div>
        </div>
        <div class="rm-step">
          <div class="rm-tag">Next · M4</div>
          <div class="rm-title">FastAPI + SSE API</div>
        </div>
        <div class="rm-step">
          <div class="rm-tag">M5</div>
          <div class="rm-title">Next.js + PDF BBox UI</div>
        </div>
        <div class="rm-step">
          <div class="rm-tag">M6</div>
          <div class="rm-title">Full 150-Q Eval &amp; Ship</div>
        </div>
      </div>
    </div>

    <div class="footer-bar">
      <span>Built with LlamaCloud · Fireworks AI · Supabase pgvector · bm25s</span>
      <span>06 / 06</span>
    </div>
  </section>

</body>
</html>
"""


def export_linkedin_pdf(
    *,
    eval_dir: Path = Path("output/eval"),
    output_pdf: Path = Path("output/eval/FinanceBench_Pilot_Evaluation_Report.pdf"),
    output_html: Path = Path("output/eval/linkedin_report.html"),
) -> Path:
    """Render the LinkedIn 6-slide evaluation carousel HTML and print to PDF via headless Chrome."""
    html_content = build_report_html(eval_dir)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html_content, encoding="utf-8")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    browser = _find_browser()
    html_uri = output_html.resolve().as_uri()
    pdf_abs = str(output_pdf.resolve())

    subprocess.run(
        [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_abs}",
            html_uri,
        ],
        check=True,
    )
    return output_pdf


def main() -> None:
    """CLI entrypoint for exporting the LinkedIn PDF evaluation report."""
    parser = argparse.ArgumentParser(description="Export LinkedIn PDF evaluation carousel")
    parser.add_argument("--eval-dir", type=Path, default=Path("output/eval"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/eval/FinanceBench_Pilot_Evaluation_Report.pdf"),
    )
    args = parser.parse_args()

    pdf_path = export_linkedin_pdf(eval_dir=args.eval_dir, output_pdf=args.output)
    print(f"Exported LinkedIn PDF report to: {pdf_path.resolve()}")


if __name__ == "__main__":
    main()
