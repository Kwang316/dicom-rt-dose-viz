"""
dashboard.py — Interactive RT Dose Visualisation Dashboard.
Loads RTDOSE + RTSTRUCT DICOM, computes DVH per structure,
checks clinical dose constraints, and renders everything in Dash.

Usage:
    python generate_synthetic_rt.py --out ./synthetic_rt
    python dashboard.py --rtdose ./synthetic_rt/RTDOSE.dcm \
                        --rtstruct ./synthetic_rt/RTSTRUCT.dcm
    # Open http://localhost:8050
"""
import argparse
import json
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, dash_table
from dvh_compute import load_dose_grid, rtstruct_to_mask, compute_dvh, check_constraints, CONSTRAINTS


STRUCTURE_COLORS = {
    "PTV":         "#0ea5e9",
    "PAROTID_L":   "#22c55e",
    "PAROTID_R":   "#a3e635",
    "SPINAL_CORD": "#ef4444",
    "MANDIBLE":    "#f97316",
    "BRAINSTEM":   "#a855f7",
}
DEFAULT_COLOR = "#94a3b8"


def build_dvh_figure(dvh_data: dict) -> go.Figure:
    fig = go.Figure()
    for name, data in dvh_data.items():
        color = STRUCTURE_COLORS.get(name, DEFAULT_COLOR)
        fig.add_trace(go.Scatter(
            x=data["dvh_dose_gy"],
            y=[v * 100 for v in data["dvh_volume_frac"]],
            mode="lines",
            name=name.replace("_", " ").title(),
            line=dict(color=color, width=2.5),
            hovertemplate=(
                f"<b>{name}</b><br>"
                "Dose: %{x:.1f} Gy<br>"
                "Volume: %{y:.1f}%<extra></extra>"
            ),
        ))
    fig.add_vline(x=45, line_dash="dash", line_color="#ef4444", line_width=1,
                  annotation_text="Cord Dmax 45 Gy", annotation_font_color="#ef4444",
                  annotation_position="top right")
    fig.add_vline(x=26, line_dash="dash", line_color="#22c55e", line_width=1,
                  annotation_text="Parotid Dmean 26 Gy", annotation_font_color="#22c55e",
                  annotation_position="top left")
    fig.update_layout(
        title="Dose-Volume Histogram (DVH)",
        xaxis_title="Dose (Gy)",
        yaxis_title="Volume (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font=dict(color="#cbd5e1"),
        legend=dict(bgcolor="#1e293b", bordercolor="#334155", borderwidth=1),
        hovermode="x unified",
    )
    return fig


def build_dose_slice_figure(dose_gy: np.ndarray, masks: dict, slice_idx: int = None) -> go.Figure:
    if slice_idx is None:
        slice_idx = dose_gy.shape[0] // 2
    dose_slice = dose_gy[slice_idx]

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=dose_slice,
        colorscale=[
            [0.0,  "rgb(15,23,42)"],
            [0.2,  "rgb(30,58,138)"],
            [0.4,  "rgb(37,99,235)"],
            [0.6,  "rgb(234,179,8)"],
            [0.8,  "rgb(239,68,68)"],
            [1.0,  "rgb(255,255,255)"],
        ],
        colorbar=dict(title="Dose (Gy)", tickfont=dict(color="#cbd5e1"),
                      titlefont=dict(color="#cbd5e1")),
        zmin=0, zmax=dose_gy.max(),
        hovertemplate="x: %{x}<br>y: %{y}<br>Dose: %{z:.1f} Gy<extra></extra>",
    ))

    # Overlay structure contours
    for name, mask in masks.items():
        layer = mask[slice_idx].astype(float)
        if not layer.any():
            continue
        color = STRUCTURE_COLORS.get(name, DEFAULT_COLOR)
        fig.add_trace(go.Contour(
            z=layer,
            contours=dict(start=0.5, end=0.5, coloring="none"),
            line=dict(color=color, width=2),
            name=name.replace("_", " ").title(),
            showscale=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        title=f"Dose Distribution — Axial Slice {slice_idx}",
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        font=dict(color="#cbd5e1"),
        yaxis=dict(scaleanchor="x"),
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def build_constraint_table(dvh_data: dict) -> list[dict]:
    rows = []
    for name, data in dvh_data.items():
        c = data.get("constraints", {})
        rows.append({
            "Structure":   name.replace("_", " ").title(),
            "Dmean (Gy)":  f"{data['Dmean_Gy']:.1f}",
            "Dmax (Gy)":   f"{data['Dmax_Gy']:.1f}",
            "Constraint":  c.get("constraint", "—"),
            "Status":      "✅ PASS" if c.get("passed") is True
                           else ("❌ FAIL" if c.get("passed") is False else "—"),
        })
    return rows


def run_dashboard(rtdose_path: str, rtstruct_path: str, port: int = 8050):
    print("Loading RTDOSE...")
    dose_gy, origin, spacing = load_dose_grid(rtdose_path)

    print("Parsing RTSTRUCT...")
    masks = rtstruct_to_mask(rtstruct_path, dose_gy.shape, origin, spacing)

    print("Computing DVH...")
    dvh_data = {}
    for name, mask in masks.items():
        bins, cum     = compute_dvh(dose_gy, mask)
        dose_in       = dose_gy[mask > 0]
        dvh_data[name] = {
            "dvh_dose_gy":     bins.tolist(),
            "dvh_volume_frac": cum.tolist(),
            "Dmean_Gy":        round(float(dose_in.mean()), 2) if dose_in.size else 0,
            "Dmax_Gy":         round(float(dose_in.max()),  2) if dose_in.size else 0,
            "constraints":     check_constraints(name, dose_in),
        }

    n_slices   = dose_gy.shape[0]
    table_rows = build_constraint_table(dvh_data)

    app = Dash(__name__, title="RT Dose Visualiser")
    app.layout = html.Div(style={"backgroundColor": "#0f172a", "minHeight": "100vh",
                                  "fontFamily": "Inter, sans-serif", "color": "#cbd5e1",
                                  "padding": "32px 48px"}, children=[

        html.P("Medical Imaging Portfolio", style={"color": "#0ea5e9", "fontSize": "12px",
                                                    "letterSpacing": "3px", "textTransform": "uppercase"}),
        html.H1("DICOM-RT Dose Visualiser", style={"color": "white", "fontSize": "32px", "margin": "8px 0"}),
        html.P("Head-neck RT plan — DVH analysis with Fleischner dose constraints",
               style={"color": "#64748b", "marginBottom": "32px"}),

        # KPI row
        html.Div(style={"display": "flex", "gap": "16px", "marginBottom": "24px",
                         "flexWrap": "wrap"}, children=[
            _kpi("Structures",   str(len(dvh_data)),                       "#0ea5e9"),
            _kpi("Peak Dose",    f"{dose_gy.max():.1f} Gy",                "#f97316"),
            _kpi("Constraints",  f"{sum(1 for r in table_rows if '✅' in r['Status'])}/"
                                 f"{sum(1 for r in table_rows if r['Status'] != '—')} pass", "#22c55e"),
        ]),

        # DVH + dose slice side by side
        html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                         "gap": "16px", "marginBottom": "16px"}, children=[
            dcc.Graph(id="dvh-chart", figure=build_dvh_figure(dvh_data), style=_card()),
            html.Div(style=_card(), children=[
                dcc.Graph(id="dose-slice", figure=build_dose_slice_figure(dose_gy, masks)),
                html.Div(style={"padding": "0 16px 12px"}, children=[
                    html.Label("Axial slice:", style={"color": "#94a3b8", "fontSize": "12px"}),
                    dcc.Slider(id="slice-slider", min=0, max=n_slices - 1,
                               value=n_slices // 2, step=1,
                               marks={0: "0", n_slices // 2: str(n_slices // 2),
                                      n_slices - 1: str(n_slices - 1)},
                               tooltip={"placement": "bottom"}),
                ]),
            ]),
        ]),

        # Constraint table
        html.H3("Dose Constraints — Head-Neck Protocol",
                style={"color": "white", "marginBottom": "12px"}),
        dash_table.DataTable(
            data=table_rows,
            columns=[{"name": c, "id": c} for c in table_rows[0].keys()],
            style_table={"overflowX": "auto", "marginBottom": "32px"},
            style_cell={"backgroundColor": "#1e293b", "color": "#cbd5e1",
                         "border": "1px solid #334155", "padding": "10px 14px",
                         "fontFamily": "JetBrains Mono, monospace", "fontSize": "12px"},
            style_header={"backgroundColor": "#0f172a", "color": "#0ea5e9",
                           "fontWeight": "600", "border": "1px solid #334155"},
            style_data_conditional=[
                {"if": {"filter_query": '{Status} contains "PASS"'},
                 "backgroundColor": "rgba(34,197,94,0.10)", "color": "#22c55e"},
                {"if": {"filter_query": '{Status} contains "FAIL"'},
                 "backgroundColor": "rgba(239,68,68,0.10)", "color": "#ef4444"},
            ],
        ),
    ])

    @app.callback(Output("dose-slice", "figure"), Input("slice-slider", "value"))
    def update_slice(idx):
        return build_dose_slice_figure(dose_gy, masks, idx)

    print(f"\n[RT-Dose-Viz] Dashboard running at http://localhost:{port}")
    app.run(debug=False, port=port)


def _kpi(label, value, color):
    return html.Div(style={"backgroundColor": "#1e293b", "border": f"1px solid {color}30",
                             "borderRadius": "12px", "padding": "16px 24px", "minWidth": "160px"}, children=[
        html.P(label, style={"color": "#64748b", "fontSize": "11px", "textTransform": "uppercase",
                              "letterSpacing": "2px", "margin": "0 0 4px"}),
        html.P(value, style={"color": color, "fontSize": "22px", "fontWeight": "700", "margin": "0"}),
    ])


def _card():
    return {"backgroundColor": "#1e293b", "borderRadius": "12px",
            "border": "1px solid #334155", "padding": "8px"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtdose",   required=True)
    parser.add_argument("--rtstruct", required=True)
    parser.add_argument("--port",     type=int, default=8050)
    args = parser.parse_args()
    run_dashboard(args.rtdose, args.rtstruct, args.port)
