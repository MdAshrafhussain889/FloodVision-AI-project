"""Reusable UI helper functions for the FloodGuard AI dashboard.
Enterprise-grade components with no decorative elements.
"""
from PIL import Image
import base64
from io import BytesIO
import time
import numpy as np
import plotly.graph_objects as go
import plotly.express as px


def img_to_base64(img):
    """Convert PIL Image to base64-encoded PNG string for embedding in HTML."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def bar_chart(labels, values, title, color="#2563eb"):
    """Create a professional bar chart using Plotly."""
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=color,
        text=values,
        textposition="outside",
        textfont={"size": 11, "weight": 600, "color": "#475569"},
    ))
    fig.update_layout(
        title={"text": title, "font": {"size": 13, "color": "#1e293b", "weight": 600}},
        height=220,
        margin=dict(l=10, r=10, t=35, b=25),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#64748b", "family": "Inter, system-ui, sans-serif"},
        xaxis={"showgrid": False, "tickfont": {"size": 11}},
        yaxis={"showgrid": True, "gridcolor": "#f1f5f9", "tickfont": {"size": 11}},
        hovermode="x unified",
    )
    return fig


def histogram_chart(values, title, nbins=10, color="#2563eb"):
    """Create a professional histogram using Plotly."""
    fig = go.Figure(go.Histogram(
        x=values, nbinsx=nbins,
        marker_color=color,
        marker_line_color="white",
        marker_line_width=1,
    ))
    fig.update_layout(
        title={"text": title, "font": {"size": 13, "color": "#1e293b", "weight": 600}},
        height=220,
        margin=dict(l=10, r=10, t=35, b=25),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#64748b", "family": "Inter, system-ui, sans-serif"},
        xaxis={"showgrid": False, "tickfont": {"size": 11}},
        yaxis={"showgrid": True, "gridcolor": "#f1f5f9", "tickfont": {"size": 11}},
        bargap=0.08,
        hovermode="x unified",
    )
    return fig


def pie_chart(labels, values, title, colors=None):
    """Create a professional pie / donut chart."""
    if colors is None:
        colors = ["#2563eb", "#f59e0b", "#16a34a", "#dc2626", "#8b5cf6"]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker_colors=colors[:len(labels)],
        textinfo="label+percent",
        textfont={"size": 12, "color": "#1e293b"},
        hole=0.5,
        hoverinfo="label+value+percent",
    ))
    fig.update_layout(
        title={"text": title, "font": {"size": 13, "color": "#1e293b", "weight": 600}},
        height=220,
        margin=dict(l=10, r=10, t=35, b=10),
        paper_bgcolor="white",
        font={"color": "#64748b", "family": "Inter, system-ui, sans-serif"},
        showlegend=True,
        legend={"font": {"size": 11}, "orientation": "h", "y": -0.15},
    )
    return fig


def generate_html_report(image, flood_prob, is_flood, water_pct, n_detections, n_victims, victims_data, times, all_detections_data=None):
    """Generate a professional HTML rescue report with embedded data."""
    from utils.prioritization import VictimFactors, compute_risk_score, priority_level, priority_color

    img_b64 = img_to_base64(image)
    status = "FLOOD DETECTED" if is_flood else "NON-FLOOD"
    status_color = "#dc2626" if is_flood else "#16a34a"

    victim_rows = ""
    data_list = all_detections_data if all_detections_data else victims_data
    for i, v in enumerate(data_list):
        if all_detections_data:
            f = v["factors"]
            score = v["risk_score"]
            level = v["priority"]
        else:
            f = VictimFactors(0, v.get("water_ratio", 0), v.get("confidence", 0), flood_prob, 0)
            score = compute_risk_score(f)
            level = priority_level(score)
        color = priority_color(level)
        victim_rows += f"""
        <tr>
            <td>{i+1}</td>
            <td>{f.detector_confidence:.2f}</td>
            <td>{f.water_overlap:.1%}</td>
            <td style="color:{color};font-weight:600">{level}</td>
            <td style="font-size:0.75rem;">Score: {score:.0f}</td>
        </tr>"""

    victim_table = (
        f"""
        <table>
            <thead><tr><th>#</th><th>Det. Conf.</th><th>Water Overlap</th><th>Priority</th><th>Risk Score</th></tr></thead>
            <tbody>{victim_rows}</tbody>
        </table>""" if victim_rows else "<p>No victims detected.</p>"
    )

    perf_rows = "".join(
        f"<tr><td>{k.title()}</td><td>{v*1000:.0f} ms</td></tr>" for k, v in times.items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>FloodVision AI - Rescue Report</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Inter', system-ui, sans-serif; background: #f8fafc; padding: 2rem; color: #1e293b; }}
        .report {{ max-width: 840px; margin: 0 auto; background: white; border-radius: 12px; padding: 2.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
        h1 {{ font-size: 1.5rem; font-weight: 700; color: #0f172a; margin-bottom: 0.25rem; }}
        .subtitle {{ color: #64748b; font-size: 0.85rem; margin-bottom: 1.5rem; }}
        .status {{ display: inline-block; padding: 0.4rem 1.25rem; border-radius: 6px; font-weight: 600; font-size: 0.95rem; color: white; background: {status_color}; margin-bottom: 1.5rem; }}
        img {{ width: 100%; border-radius: 8px; border: 1px solid #e5e7eb; margin: 1rem 0; }}
        .metrics {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.5rem 0; }}
        .metric {{ background: #f8fafc; padding: 1rem; border-radius: 8px; border: 1px solid #e5e7eb; }}
        .metric .val {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; }}
        .metric .lbl {{ font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.3px; margin-top: 0.25rem; }}
        h2 {{ font-size: 1.1rem; font-weight: 600; color: #0f172a; margin: 1.5rem 0 0.75rem 0; }}
        table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0; }}
        thead th {{ background: #f1f5f9; color: #475569; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.3px; padding: 0.6rem 0.75rem; text-align: left; font-weight: 600; }}
        tbody td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid #f1f5f9; font-size: 0.85rem; }}
        .footer {{ text-align: center; color: #94a3b8; font-size: 0.75rem; margin-top: 2rem; padding-top: 1.25rem; border-top: 1px solid #e5e7eb; }}
        .footer span {{ margin: 0 0.5rem; }}
        @media (max-width: 600px) {{ .metrics {{ grid-template-columns: repeat(2, 1fr); }} body {{ padding: 1rem; }} .report {{ padding: 1.5rem; }} }}
    </style>
</head>
<body>
    <div class="report">
        <h1>FloodVision AI</h1>
        <div class="subtitle">Rescue Report — {time.strftime('%Y-%m-%d %H:%M:%S')}</div>
        <div class="status">{status}</div>
        <img src="data:image/png;base64,{img_b64}" alt="Analysis Image">
        <div class="metrics">
            <div class="metric"><div class="val">{flood_prob:.1%}</div><div class="lbl">Flood Probability</div></div>
            <div class="metric"><div class="val">{water_pct:.1f}%</div><div class="lbl">Water Coverage</div></div>
            <div class="metric"><div class="val">{n_detections}</div><div class="lbl">People Detected</div></div>
            <div class="metric"><div class="val">{n_victims}</div><div class="lbl">Stranded Victims</div></div>
        </div>
        <h2>Victim Priority</h2>
        {victim_table}
        <h2>Performance</h2>
        <table>
            <thead><tr><th>Stage</th><th>Duration</th></tr></thead>
            <tbody>{perf_rows}</tbody>
        </table>
        <div class="footer">
            <span>FloodVision AI</span>|<span>Research Prototype</span>|<span>Not for operational use</span>
        </div>
    </div>
</body>
</html>"""
    return html
