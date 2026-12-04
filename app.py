"""Streamlit interface for the EcoSense AI experiment."""

import json
import logging
import time
from zipfile import BadZipFile

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from threadpoolctl import threadpool_limits

from ecosense.data import (
    ARTIFACT, DEPLOYMENT_MODEL, REPORT, SENSORS, TARGET, TIMESTAMP, TOTAL_COST, RecordedRow,
    chronological_split, load_data,
)
from ecosense.experiment import dataset_hash, fit_partial_model
from ecosense.policy import Decision, Engine, POLICIES

st.set_page_config(page_title="EcoSense AI | Sensor lab", page_icon="◉", layout="wide")

COLORS = {"Full": "#B6C6BB", "Random": "#F2C578", "Fixed": "#90B2F4", "Adaptive": "#65F4B5"}
GREEN = COLORS["Adaptive"]

st.markdown("""
<style>
[data-testid="stHeader"] {background: #101915;}
[data-testid="stSidebar"] {border-right: 1px solid #2a3b32;}
.block-container {max-width: 1330px; padding-top: 4.7rem; padding-bottom: 3rem;}
.hero {
  position: relative; overflow: hidden; isolation: isolate; padding: 26px 32px;
  border: 1px solid #37574a; border-radius: 17px;
  background: radial-gradient(ellipse at 88% 30%, #244636 0%, transparent 60%), #16231d;
}
.hero::before {
  content: ""; position: absolute; inset: 0; opacity: .36; z-index: -1;
  background: radial-gradient(#6c9a83 1px, transparent 1px) 0 0 / 17px 17px;
  mask-image: linear-gradient(90deg, transparent 35%, black);
}
.hero::after {
  content: ""; position: absolute; z-index: -1; width: 240px; height: 240px;
  right: 4%; top: -46px; border-radius: 100%; opacity: .7;
  background: repeating-radial-gradient(circle, transparent 0 22px, #518068 23px 24px, transparent 25px 32px);
}
.hero h1 {font-size: clamp(2.65rem, 5vw, 4.35rem); margin: 0; padding: 0; letter-spacing: -.065em; line-height: 1.08;}
.hero h1 span {color: #65f4b5;}
.hero p {color: #d1e3d7; margin: .55rem 0 .1rem; font-size: 1rem;}
.kicker, .sensor-status {font: 600 .70rem monospace; letter-spacing: .11em; text-transform: uppercase;}
.kicker {color: #91cfb0; margin-bottom: 8px;}
.sensor {
  background: #17241e; border: 1px solid #35493e; border-radius: 10px;
  padding: 10px 12px; margin-bottom: 7px; min-height: 74px; color: #c0cec5;
}
.sensor strong {display: block; margin-top: 4px; color: #f3faf5; overflow-wrap: anywhere;}
.sensor.active {background: #1b3529; border-color: #4e9b75;}
.sensor.active .sensor-status {color: #80f6ba;}
.sensor.failed {border-color: #95655a;}
.sensor.failed .sensor-status {color: #ffb4a5;}
[data-testid="stMetric"] {
  padding: 12px 15px; border: 1px solid #31443a; border-radius: 10px; background: #17241e;
}
[data-testid="stMetricValue"] {font-size: clamp(1.2rem, 2.1vw, 1.8rem);}
[data-testid="stTabs"] [role="tablist"] {margin: .35rem 0 .5rem;}
</style>
<div class="hero">
  <div class="kicker">Room occupancy · UCI test replay</div>
  <h1>EcoSense <span>AI</span></h1>
  <p>Adaptive sensor acquisition with a cost budget and a confidence threshold</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading UCI data and occupancy model…")
def load_dashboard(local_artifact, packaged_artifact, version):
    splits = chronological_split(load_data())
    if local_artifact.exists():
        model = joblib.load(local_artifact)["model"]
    else:
        artifact = joblib.load(packaged_artifact) if packaged_artifact.exists() else None
        if artifact is not None and artifact["dataset_sha256"] == dataset_hash():
            model = artifact["model"]
        else:
            with threadpool_limits(limits=1):
                model, _, _ = fit_partial_model(splits)
    return Engine(model), splits["test"].reset_index(drop=True)


@st.cache_data
def get_report(version):
    return json.loads(REPORT.read_text(encoding="utf-8"))


def style_chart(fig, height=255):
    return fig.update_layout(
        height=height, paper_bgcolor="#101915", plot_bgcolor="#101915",
        font={"color": "#dce9df"}, margin={"l": 15, "r": 15, "t": 16, "b": 12},
        legend={"orientation": "h", "y": 1.03, "title": None},
        xaxis={"gridcolor": "#304339"}, yaxis={"gridcolor": "#304339"},
    )


def render_trace(panel, decision, cursor, failed, row, confidence, budget):
    with panel.container():
        step = decision.steps[cursor]
        done = decision.reason is not None
        if not done:
            output = "Acquiring"
        elif decision.accepted:
            output = f"{step.prediction} occupant" + ("s" if step.prediction != 1 else "")
        else:
            output = "Abstained"
        readings = {event.sensor: event for event in decision.steps[1:cursor + 1]}
        cards = st.columns(5)
        for index, (column, sensor) in enumerate(zip(cards, SENSORS)):
            status = "Offline" if index in failed else "Read" if index in readings else "Standby"
            css = "failed" if index in failed else "active" if index in readings else ""
            unit = "unit" if sensor.cost == 1 else "units"
            column.markdown(
                f'<div class="sensor {css}"><div class="sensor-status">{status}</div>'
                f'<strong>{sensor.name}</strong><small>{sensor.cost:g} cost {unit}</small></div>',
                unsafe_allow_html=True,
            )

        cards = st.columns(4)
        cards[0].metric("Decision", output)
        cards[1].metric("Confidence", f"{step.confidence:.1%}")
        cards[2].metric("Cost spent / budget", f"{step.cost:g} / {budget:g}")
        if done:
            full_cost = sum(sensor.cost for i, sensor in enumerate(SENSORS) if i not in failed)
            savings = f"{1 - step.cost / full_cost:.1%}" if full_cost else "N/A"
            cards[3].metric("Savings vs. full", savings,
                            help="Compared with reading every available sensor without a budget limit.")
        else:
            cards[3].metric("Reads so far", f"{cursor} / {len(SENSORS) - len(failed)}")
        status_line = f"Step {cursor} · Ground truth {int(row[TARGET])} · {decision.reason}" if done else (
            f"Step {cursor} · {SENSORS[step.sensor].name} acquired" if cursor else
            "Step 0 · Class prior before sensor acquisition"
        )
        st.caption(status_line)

        probability, trace = st.columns(2)
        with probability:
            chart_key = "probability"
            st.subheader("Occupancy probabilities")
            fig = go.Figure(go.Bar(
                x=["0", "1", "2", "3"], y=step.probabilities,
                marker_color=[GREEN if i == step.prediction else "#446153" for i in range(4)],
                hovertemplate="%{x} occupants · %{y:.1%}<extra></extra>",
            ))
            fig.update_xaxes(title="Occupants", type="category")
            fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
            st.plotly_chart(style_chart(fig), config={"displayModeBar": False}, key=f"{chart_key}-{cursor}")
        with trace:
            chart_key = "confidence"
            st.subheader("Confidence by acquisition step")
            history = decision.steps[:cursor + 1]
            fig = go.Figure(go.Scatter(
                x=list(range(len(history))), y=[entry.confidence for entry in history],
                mode="lines+markers", line={"color": GREEN, "width": 3},
                hovertemplate="Step %{x} · %{y:.1%}<extra></extra>",
            ))
            fig.add_hline(y=confidence, line_dash="dot", line_color="#f2c578")
            fig.update_xaxes(dtick=1, range=[-.15, max(cursor, 1) + .15], title="Acquisition step")
            fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
            st.plotly_chart(style_chart(fig), config={"displayModeBar": False}, key=f"{chart_key}-{cursor}")

        with st.expander("Inspect acquired readings"):
            if readings:
                st.dataframe(pd.DataFrame([
                    {"Sensor": SENSORS[i].name, "Channel": channel,
                     "Value": value, "Units": SENSORS[i].unit}
                    for i, event in readings.items()
                    for channel, value in zip(SENSORS[i].columns, event.values)
                ]), hide_index=True)
            else:
                st.caption("No sensors acquired yet.")


def show_benchmarks(report):
    scenario = st.selectbox("Test scenario", report["scenarios"])
    results = pd.DataFrame.from_dict(report["scenarios"][scenario], orient="index")
    results = results.reindex(POLICIES).rename_axis("Policy").reset_index()
    test = report["eda"]["splits"]["test"]
    st.caption(f"{test['rows']:,} chronological test rows · "
               f"{report['operating_confidence']:.0%} confidence threshold · "
               f"{TOTAL_COST:g}-unit budget · five seeds for Random")
    adaptive = results.loc[results.Policy == "Adaptive"].iloc[0]
    full = results.loc[results.Policy == "Full"].iloc[0]
    cards = st.columns(3)
    cards[0].metric("Adaptive cost vs. full", f"{1 - adaptive.cost / full.cost:.1%} lower")
    cards[1].metric("Adaptive macro F1", f"{adaptive.macro_f1:.3f}")
    cards[2].metric("Adaptive coverage", f"{adaptive.coverage:.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Predictive performance vs. cost")
        fig = px.scatter(results, x="cost", y="macro_f1", color="Policy", text="Policy",
                         color_discrete_map=COLORS,
                         labels={"cost": "Mean simulated cost", "macro_f1": "Forced macro F1"},
                         hover_data={"accuracy": ":.1%", "coverage": ":.1%"})
        fig.update_traces(marker={"size": 13}, textposition="top center", cliponaxis=False)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig, 285))
    with right:
        st.subheader("Risk vs. coverage")
        curve = pd.DataFrame(report["threshold_sweep"])
        curve["selective_risk"] = pd.to_numeric(curve.selective_risk)
        fig = px.line(curve, x="coverage", y="selective_risk", color="policy",
                      color_discrete_map=COLORS, markers=True, hover_data={"threshold": ":.0%"},
                      labels={"coverage": "Coverage", "selective_risk": "Selective risk"})
        fig.update_xaxes(tickformat=".0%", hoverformat=".2%")
        fig.update_yaxes(tickformat=".0%", hoverformat=".2%")
        st.plotly_chart(style_chart(fig, 285))
        st.caption("Nominal test rows across confidence thresholds.")

    st.dataframe(results.rename(columns={
        "accuracy": "Accuracy", "macro_f1": "Macro F1", "cost": "Cost",
        "sensors": "Reads", "coverage": "Coverage", "selective_risk": "Selective risk",
        "latency_ms": "Mean ms", "p95_latency_ms": "P95 ms",
    }).drop(columns=["correct_and_accepted"]), hide_index=True,
        column_config={column: st.column_config.NumberColumn(format=fmt) for column, fmt in {
            "Accuracy": "percent", "Macro F1": "%.3f", "Cost": "%.2f", "Reads": "%.2f",
            "Coverage": "percent", "Selective risk": "percent", "Mean ms": "%.3f",
            "P95 ms": "%.3f",
        }.items()})
    st.caption("Accuracy and macro F1 use every forced prediction. Selective risk uses accepted "
               "predictions. Acquisition cost is simulated. Latency measures in-process replay.")


artifact_version = tuple(
    path.stat().st_mtime_ns if path.exists() else None for path in (ARTIFACT, DEPLOYMENT_MODEL)
)
try:
    engine, test = load_dashboard(ARTIFACT, DEPLOYMENT_MODEL, artifact_version)
except (OSError, BadZipFile, ValueError):
    logging.getLogger(__name__).exception("Dashboard initialization failed")
    st.error("Could not load the UCI data or occupancy model. Reload to try again.")
    st.stop()
report = get_report(REPORT.stat().st_mtime_ns) if REPORT.exists() else None

with st.sidebar:
    st.subheader("Replay controls")
    mode = st.selectbox("Policy", ("Adaptive", "Full", "Random", "Fixed"))
    confidence = st.slider("Minimum confidence", .50, .99,
                           report["operating_confidence"] if report else .80, .01,
                           format="%.2f")
    budget = st.slider("Cost limit (units)", 0.0, TOTAL_COST, TOTAL_COST, .5)
    offline = st.multiselect("Offline sensors", [sensor.name for sensor in SENSORS])
    shifted = st.checkbox("Shift light and CO₂ measurements")
    st.divider()
    st.caption("Replay uses recorded UCI measurements. Cost is assigned in simulated units.")

live, benchmarks = st.tabs(["Acquisition lab", "Benchmark results"])
with live:
    sample = st.number_input("Test row", min_value=1, max_value=len(test), step=1,
                             value=1, help="Select a chronological test row to replay.")
    row = test.iloc[sample - 1]
    st.caption(row[TIMESTAMP].strftime("Recorded on %d %b %Y at %H:%M:%S"))
    failed = tuple(i for i, sensor in enumerate(SENSORS) if sensor.name in offline)
    settings = (artifact_version, sample, mode, confidence, budget, failed, shifted)

    def advance():
        step, reason, accepted = next(st.session_state.replay)
        previous = st.session_state.replay_steps
        st.session_state.replay_steps = Decision((*previous.steps, step), accepted, reason)

    def restart():
        st.session_state.replay = engine.events(
            RecordedRow(row, shifted=shifted).read, policy=mode, confidence=confidence,
            budget=budget, failed=failed, seed=17 + sample - 1,
        )
        st.session_state.replay_steps = Decision((), False, None)
        advance()

    if st.session_state.get("replay_settings") != settings:
        st.session_state.replay_settings = settings
        restart()

    controls = st.columns([1.2, 1, 1, 4])
    play = controls[0].button("▶ Play replay", type="primary")
    finished = st.session_state.replay_steps.reason is not None
    if controls[1].button("Next read", disabled=finished):
        advance()
        st.rerun()
    if controls[2].button("Reset"):
        restart()
        st.rerun()
    panel = st.empty()
    if play:
        restart()
        while True:
            trace = st.session_state.replay_steps
            render_trace(panel, trace, len(trace.steps) - 1, failed, row, confidence, budget)
            if trace.reason is not None:
                break
            time.sleep(.47)
            advance()
        st.rerun()
    trace = st.session_state.replay_steps
    render_trace(panel, trace, len(trace.steps) - 1, failed, row, confidence, budget)



with benchmarks:
    if report:
        show_benchmarks(report)
    else:
        st.info("Generate the benchmark with `python -m ecosense.experiment benchmark`.")
