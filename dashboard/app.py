"""ANPR Parking Intelligence Dashboard.

Streamlit-based control panel providing:
  - Training progress visualisation from JSONL logs
  - Dataset integrity reports (annotation status)
  - Interactive single-image inference via the /predict API
  - Zone occupancy donut chart
  - Plate history table with duplicate highlighting
  - Real-time API latency and model drift gauges
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image

# ── Page-level configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="ANPR Parking Intelligence",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom theme styling ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500&display=swap');

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

    .stApp {
        background:
            radial-gradient(900px 500px at 8% 2%, rgba(255, 185, 92, 0.22), transparent 55%),
            radial-gradient(900px 500px at 92% 0%, rgba(29, 78, 216, 0.16), transparent 50%),
            linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
        color: #0f172a;
    }

    .hero {
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 20px;
        background: linear-gradient(130deg, rgba(255,255,255,0.95), rgba(255,243,224,0.92));
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }

    .hero h1 {
        margin: 0;
        font-size: 1.8rem;
        letter-spacing: -0.02em;
        color: #0b1324;
    }

    .hero p {
        margin: 0.35rem 0 0;
        color: #475569;
        font-size: 0.95rem;
    }

    .mono-note {
        font-family: 'IBM Plex Mono', monospace;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.72rem;
        color: #0f766e;
    }

    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #fff8ec 100%);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.06);
    }
    .metric-card h3 { color: #64748b; font-size: 0.76rem; text-transform: uppercase;
                       letter-spacing: 0.1em; margin: 0; }
    .metric-card p  { color: #0f172a; font-size: 2rem; font-weight: 700;
                       margin: 0.25rem 0 0; }

    .plate-tag {
        display: inline-block;
        background: #0f172a;
        color: #f8fafc;
        border-radius: 6px;
        padding: 2px 8px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .dup-tag { background: #b91c1c; }

    .section-title {
        margin: 0.2rem 0 0.6rem;
        color: #0f172a;
        letter-spacing: -0.02em;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fff7ed 0%, #ffedd5 100%);
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }

    div[data-testid="stSidebar"] * {
        color: #0f172a;
    }

    div[data-testid="stButton"] > button {
        border-radius: 10px;
        border: 1px solid rgba(15, 23, 42, 0.14);
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        color: #ffffff;
        font-weight: 600;
    }

    div[data-testid="stButton"] > button:hover {
        border-color: rgba(15, 23, 42, 0.3);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar navigation and API settings ──────────────────────────────
with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/000000/car.png",
        width=60,
    )
    st.title("ANPR Dashboard")
    st.caption("CV + CNN + Transformer System")
    st.divider()

    api_base_url = st.text_input("FastAPI Base URL", value="http://localhost:8000")
    st.divider()
    st.markdown("**Navigation**")
    active_page = st.radio(
        "Go to",
        ["📊 Training Metrics", "🖼 Live Inference", "🅿️ Parking Analytics", "📡 Monitoring"],
        label_visibility="collapsed",
    )

# ── Helper paths and utilities ───────────────────────────────────────
TRAINING_LOG = Path("artifacts/logs/train_metrics.jsonl")
METADATA_FILE = Path("artifacts/metadata.csv")
DETECTION_LOG = Path("artifacts/plate_log.csv")


def _read_training_log() -> pd.DataFrame | None:
    """Parse the JSONL training log into a DataFrame."""
    if not TRAINING_LOG.exists():
        return None

    entries = []
    for line in TRAINING_LOG.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    return pd.DataFrame(entries) if entries else None


def _fetch_api(endpoint: str) -> dict | None:
    """GET a JSON response from the ANPR API or return None on failure."""
    try:
        resp = requests.get(f"{api_base_url}{endpoint}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        st.warning(f"API unavailable: {exc}")
        return None


def _render_metric_card(heading: str, figure: str) -> str:
    return (
        f'<div class="metric-card"><h3>{heading}</h3><p>{figure}</p></div>'
    )


def _render_hero_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="mono-note">ANPR Control Surface</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════
# VIEW: Training Metrics
# ═══════════════════════════════════════════════════════════════════════
if active_page == "📊 Training Metrics":
    _render_hero_banner(
        "Training Metrics",
        "Track model fitness, training stability, and data quality in one view.",
    )

    log_df = _read_training_log()

    if log_df is None or log_df.empty:
        st.info("No training logs found. Run `python scripts/train.py` first.")
    else:
        # Summary KPI cards
        latest = log_df.iloc[-1]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(_render_metric_card("Epochs Trained", str(int(latest["epoch"]))), unsafe_allow_html=True)
        with k2:
            st.markdown(_render_metric_card("Best Full Acc", f"{latest['best_val_full_acc']:.2%}"), unsafe_allow_html=True)
        with k3:
            st.markdown(_render_metric_card("Last Char Acc", f"{latest['val_char_acc']:.2%}"), unsafe_allow_html=True)
        with k4:
            lr_value = latest.get("lr", "—")
            st.markdown(_render_metric_card("Last LR", f"{lr_value:.2e}" if isinstance(lr_value, float) else str(lr_value)), unsafe_allow_html=True)

        st.divider()

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown('<h3 class="section-title">Accuracy Over Epochs</h3>', unsafe_allow_html=True)
            accuracy_fig = px.line(
                log_df,
                x="epoch",
                y=["val_char_acc", "val_full_acc", "best_val_full_acc"],
                markers=True,
                labels={"value": "Accuracy", "epoch": "Epoch", "variable": "Metric"},
                color_discrete_sequence=["#60a5fa", "#34d399", "#f472b6"],
                template="plotly_white",
            )
            accuracy_fig.update_layout(legend_title_text="", margin=dict(t=20))
            st.plotly_chart(accuracy_fig, width="stretch")

        with right_col:
            st.markdown('<h3 class="section-title">Training Loss</h3>', unsafe_allow_html=True)
            loss_fig = px.area(
                log_df,
                x="epoch",
                y="train_loss",
                labels={"train_loss": "CE Loss", "epoch": "Epoch"},
                color_discrete_sequence=["#f87171"],
                template="plotly_white",
            )
            loss_fig.update_layout(margin=dict(t=20))
            st.plotly_chart(loss_fig, width="stretch")

        st.markdown('<h3 class="section-title">Full Log</h3>', unsafe_allow_html=True)
        st.dataframe(log_df.sort_values("epoch", ascending=False), width="stretch", height=280)

    st.divider()
    st.markdown('<h3 class="section-title">Dataset Health</h3>', unsafe_allow_html=True)
    if METADATA_FILE.exists():
        meta_df = pd.read_csv(METADATA_FILE)
        status_counts = meta_df["status"].value_counts().reset_index()
        status_counts.columns = ["status", "count"]
        health_fig = px.bar(
            status_counts,
            x="status",
            y="count",
            color="status",
            text="count",
            color_discrete_sequence=["#34d399", "#f87171", "#fbbf24"],
            template="plotly_white",
        )
        health_fig.update_layout(showlegend=False, margin=dict(t=20))
        st.plotly_chart(health_fig, width="stretch")
        st.dataframe(meta_df.head(30), width="stretch")
    else:
        st.info("Run `python scripts/prepare_dataset.py` to generate metadata.")


# ═══════════════════════════════════════════════════════════════════════
# VIEW: Live Inference
# ═══════════════════════════════════════════════════════════════════════
elif active_page == "🖼 Live Inference":
    _render_hero_banner(
        "Live Inference",
        "Upload an image and get plate text, confidence, and zone classification instantly.",
    )
    st.markdown("Upload a vehicle image and the system will locate and read the number plate.")

    upload_col, result_col = st.columns([1, 1])

    with upload_col:
        uploaded_file = st.file_uploader(
            "Drop an image here",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
        )
        if uploaded_file:
            pil_img = Image.open(uploaded_file)
            st.image(pil_img, caption="Uploaded image", width="stretch")

    with result_col:
        if uploaded_file:
            if st.button("🔍 Run ANPR", type="primary", width="stretch"):
                with st.spinner("Running inference…"):
                    try:
                        buffer = io.BytesIO()
                        rgb_img = pil_img.convert("RGB") if pil_img.mode not in ("RGB", "L") else pil_img
                        rgb_img.save(buffer, format="JPEG")
                        buffer.seek(0)
                        api_resp = requests.post(
                            f"{api_base_url}/predict",
                            files={"file": ("image.jpg", buffer, "image/jpeg")},
                            timeout=30,
                        )
                        api_resp.raise_for_status()
                        payload = api_resp.json()

                        st.success("Plate recognised!")
                        plate_str = payload.get("plate_text", "—")
                        conf_val = payload.get("confidence", None)
                        zone_str = payload.get("zone", "—")

                        st.markdown(
                            f'<div style="text-align:center;padding:1rem;">'
                            f'<span class="plate-tag" style="font-size:2.5rem;padding:0.5rem 1.5rem;">'
                            f'{plate_str}</span></div>',
                            unsafe_allow_html=True,
                        )
                        stat_a, stat_b = st.columns(2)
                        stat_a.metric("Confidence", f"{conf_val:.2%}" if conf_val else "—")
                        stat_b.metric("Zone", zone_str)

                        with st.expander("Raw API response"):
                            st.json(payload)

                        # Persist to plate log
                        new_row = {"plate": plate_str, "confidence": conf_val, "zone": zone_str}
                        if DETECTION_LOG.exists():
                            history_df = pd.read_csv(DETECTION_LOG)
                        else:
                            history_df = pd.DataFrame(columns=["plate", "confidence", "zone"])
                        history_df = pd.concat([history_df, pd.DataFrame([new_row])], ignore_index=True)
                        DETECTION_LOG.parent.mkdir(parents=True, exist_ok=True)
                        history_df.to_csv(DETECTION_LOG, index=False)

                    except requests.exceptions.ConnectionError:
                        st.error(
                            "Cannot reach the API server. "
                            "Start it with `uvicorn anpr.api.main:app --reload` "
                            "then try again."
                        )
                    except Exception as exc:
                        st.error(f"Error: {exc}")
        else:
            st.info("Upload an image on the left to get started.")


# ═══════════════════════════════════════════════════════════════════════
# VIEW: Parking Analytics
# ═══════════════════════════════════════════════════════════════════════
elif active_page == "🅿️ Parking Analytics":
    _render_hero_banner(
        "Parking Analytics",
        "Observe occupancy patterns and identify duplicate plate detections.",
    )

    # Zone occupancy donut
    occ_response = _fetch_api("/analytics/occupancy")
    if occ_response and "occupancy" in occ_response:
        zone_data = occ_response["occupancy"]
        if zone_data:
            st.subheader("Zone Occupancy")
            occ_df = pd.DataFrame(list(zone_data.items()), columns=["Zone", "Count"])
            grand_total = occ_df["Count"].sum()

            donut_col, table_col = st.columns([1, 1])
            with donut_col:
                donut_fig = px.pie(
                    occ_df,
                    names="Zone",
                    values="Count",
                    hole=0.55,
                    color_discrete_sequence=px.colors.sequential.Blues_r,
                    template="plotly_white",
                )
                donut_fig.update_traces(textinfo="label+percent")
                donut_fig.update_layout(
                    showlegend=False,
                    annotations=[dict(text=f"<b>{grand_total}</b><br>vehicles", x=0.5, y=0.5,
                                      font_size=16, showarrow=False, font_color="#0f172a")],
                )
                st.plotly_chart(donut_fig, width="stretch")

            with table_col:
                st.dataframe(occ_df, width="stretch", height=250)
        else:
            st.info("No occupancy data yet — start sending predictions.")
    else:
        st.info("API unavailable or no occupancy data.")

    st.divider()

    # Plate detection history
    st.subheader("Plate Detection Log")
    if DETECTION_LOG.exists():
        detection_df = pd.read_csv(DETECTION_LOG)

        is_dup = detection_df.duplicated(subset=["plate"], keep=False)

        def _highlight_duplicates(row: pd.Series) -> list[str]:
            if is_dup.iloc[row.name]:  # type: ignore[attr-defined]
                return ["background-color: #450a0a; color: #fca5a5"] * len(row)
            return [""] * len(row)

        styled_table = detection_df.style.apply(_highlight_duplicates, axis=1)  # type: ignore[arg-type]
        st.dataframe(styled_table, width="stretch", height=320)

        num_dups = int(is_dup.sum())
        if num_dups:
            st.warning(f"{num_dups} rows flagged as duplicates (highlighted in red).")
    else:
        st.info("No plate log yet — run some predictions in Live Inference.")


# ═══════════════════════════════════════════════════════════════════════
# VIEW: Monitoring
# ═══════════════════════════════════════════════════════════════════════
elif active_page == "📡 Monitoring":
    _render_hero_banner(
        "API And Model Monitoring",
        "Track operational latency and drift indicators for production confidence.",
    )

    latency_col, drift_col = st.columns(2)

    # Latency panel
    with latency_col:
        st.subheader("API Latency")
        lat_payload = _fetch_api("/analytics/latency")
        if lat_payload:
            req_count = int(lat_payload.get("count", 0))
            mean_val = lat_payload.get("mean_ms", 0.0)
            p95_val = lat_payload.get("p95_ms", 0.0)

            st.markdown(_render_metric_card("Total Requests", str(req_count)), unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            bar_fig = go.Figure(go.Bar(
                x=["Mean latency", "P95 latency"],
                y=[mean_val, p95_val],
                marker_color=["#60a5fa", "#f472b6"],
            ))
            bar_fig.update_layout(
                yaxis_title="ms",
                template="plotly_white",
                margin=dict(t=20),
            )
            st.plotly_chart(bar_fig, width="stretch")
        else:
            st.info("No latency data yet.")

    # Drift gauge
    with drift_col:
        st.subheader("Model Drift (JS Divergence)")
        drift_payload = _fetch_api("/analytics/drift")
        if drift_payload is not None:
            js_val = drift_payload.get("js_divergence", 0.0)
            gauge_colour = "#34d399" if js_val < 0.1 else ("#fbbf24" if js_val < 0.25 else "#f87171")
            health_label = "✅ Stable" if js_val < 0.1 else ("⚠️ Drifting" if js_val < 0.25 else "🔴 High Drift")

            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=js_val,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "JS Divergence", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 1], "tickwidth": 1},
                    "bar": {"color": gauge_colour},
                    "steps": [
                        {"range": [0, 0.1],  "color": "#14532d"},
                        {"range": [0.1, 0.25], "color": "#78350f"},
                        {"range": [0.25, 1],  "color": "#450a0a"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 3},
                        "thickness": 0.75,
                        "value": 0.25,
                    },
                },
            ))
            gauge_fig.update_layout(template="plotly_white", margin=dict(t=40, b=20))
            st.plotly_chart(gauge_fig, width="stretch")
            st.markdown(f"**Status:** {health_label}")
        else:
            st.info("API unavailable — start the server to see drift data.")
