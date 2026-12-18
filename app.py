import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingClassifier
)
from sklearn.metrics import mean_absolute_error

st.set_page_config(
    page_title="LiDAR Obstacle Detection",
    page_icon="📡",
    layout="wide"
)

st.title("📡 LiDAR + Machine Learning Obstacle Detection")
st.caption("TF-Luna | Velocity & TTC | ML prediction | Rule-based risk")

FEATURES = [
    "distance_m", "distance_lag_1", "distance_lag_2",
    "distance_lag_5", "distance_lag_10",
    "closing_velocity", "closing_acceleration"
]

def risk_rule(distance, velocity, valid=True):
    if not valid or not np.isfinite(distance) or distance <= 0:
        return "SENSOR FAULT"

    if not np.isfinite(velocity):
        return "SENSOR FAULT"

    ttc = distance / velocity if velocity > 0.15 else np.inf

    if distance < 0.30:
        return "CRITICAL"
    if ttc < 1.5 or distance < 0.75:
        return "HIGH RISK"
    if ttc < 3.0 or distance < 1.5:
        return "WARNING"
    return "LOW RISK"

@st.cache_resource
def train_demo_models():
    # Synthetic training data for a software demonstration only
    rng = np.random.default_rng(42)
    n = 6000

    distance = rng.uniform(0.15, 8.0, n)
    velocity = rng.uniform(-0.8, 1.0, n)
    acceleration = rng.normal(0, 0.5, n)

    data = pd.DataFrame({
        "distance_m": distance,
        "distance_lag_1": distance + velocity * 0.1,
        "distance_lag_2": distance + velocity * 0.2,
        "distance_lag_5": distance + velocity * 0.5,
        "distance_lag_10": distance + velocity,
        "closing_velocity": velocity,
        "closing_acceleration": acceleration
    })

    future_distance = np.clip(
        distance - velocity * 0.5, 0.05, 8.0
    )

    ttc = np.where(
        velocity > 0.15,
        distance / np.maximum(velocity, 0.15),
        np.inf
    )

    hazard = np.where(
        (distance < 0.30) | ((velocity > 0.15) & (ttc < 1.5)),
        2,
        np.where(
            (distance < 1.5) | ((velocity > 0.15) & (ttc < 3.0)),
            1,
            0
        )
    )

    reg = RandomForestRegressor(
        n_estimators=80, max_depth=8,
        random_state=42, n_jobs=-1
    )
    clf = HistGradientBoostingClassifier(
        max_iter=100, random_state=42
    )

    reg.fit(data[FEATURES], future_distance)
    clf.fit(data[FEATURES], hazard)
    return reg, clf

reg_model, clf_model = train_demo_models()

st.sidebar.header("Settings")
mode = st.sidebar.radio(
    "Data source",
    ["Simulation", "Upload TF-Luna CSV"]
)

if "history" not in st.session_state:
    st.session_state.history = []
if "distance" not in st.session_state:
    st.session_state.distance = 3.0
if "velocity" not in st.session_state:
    st.session_state.velocity = 0.35
if "last_update" not in st.session_state:
    st.session_state.last_update = time.time()

st.sidebar.markdown("---")
st.sidebar.caption(
    "Simulation mode is not connected to physical hardware."
)

if mode == "Simulation":
    scenario = st.sidebar.selectbox(
        "Obstacle scenario",
        ["Approaching", "Stationary", "Moving away"]
    )
    initial_distance = st.sidebar.slider(
        "Reset distance (m)", 0.2, 8.0, 3.0, 0.1
    )

    if st.sidebar.button("Reset simulation"):
        st.session_state.history = []
        st.session_state.distance = initial_distance
        st.session_state.last_update = time.time()

    # Advance simulated time by 0.1 seconds per refresh
    now = time.time()
    dt = min(max(now - st.session_state.last_update, 0.1), 0.5)
    st.session_state.last_update = now

    if scenario == "Approaching":
        velocity = 0.45
    elif scenario == "Moving away":
        velocity = -0.25
    else:
        velocity = 0.0

    st.session_state.distance = float(np.clip(
        st.session_state.distance - velocity * dt, 0.05, 8.0
    ))

    distance = st.session_state.distance + np.random.normal(0, 0.01)
    distance = float(np.clip(distance, 0.05, 8.0))
    valid = True

    previous = st.session_state.history[-1]["distance_m"] if st.session_state.history else distance
    previous5 = st.session_state.history[-5]["distance_m"] if len(st.session_state.history) >= 5 else distance + velocity * 0.5
    previous10 = st.session_state.history[-10]["distance_m"] if len(st.session_state.history) >= 10 else distance + velocity

    closing_velocity = (previous5 - distance) / 0.5
    old_velocity = (
        (st.session_state.history[-5]["distance_m"] -
         st.session_state.history[-10]["distance_m"]) / 0.5
        if len(st.session_state.history) >= 10 else closing_velocity
    )
    acceleration = (closing_velocity - old_velocity) / 0.5

    ttc = distance / closing_velocity if closing_velocity > 0.15 else np.inf

    row = {
        "time": time.strftime("%H:%M:%S"),
        "distance_m": distance,
        "closing_velocity": float(closing_velocity),
        "closing_acceleration": float(acceleration),
        "ttc_s": float(ttc) if np.isfinite(ttc) else np.nan,
        "valid": valid
    }

    # Keep the last ten lag values for the model input
    history_distances = [
        h["distance_m"] for h in st.session_state.history
    ] + [distance]

    def lag_distance(k):
        if len(history_distances) > k:
            return history_distances[-1-k]
        return distance + closing_velocity * k * 0.1

    features = pd.DataFrame([{
        "distance_m": distance,
        "distance_lag_1": lag_distance(1),
        "distance_lag_2": lag_distance(2),
        "distance_lag_5": lag_distance(5),
        "distance_lag_10": lag_distance(10),
        "closing_velocity": closing_velocity,
        "closing_acceleration": acceleration
    }])[FEATURES]

    row["rule_risk"] = risk_rule(distance, closing_velocity, valid)
    row["predicted_distance_m"] = float(reg_model.predict(features)[0])
    row["ml_class_id"] = int(clf_model.predict(features)[0])

    st.session_state.history.append(row)
    st.session_state.history = st.session_state.history[-300:]

    st.info(
        "DEMO MODE — values are simulated, not actual TF-Luna readings."
    )

    # Auto-refresh approximately once per second
    from streamlit_autorefresh import st_autorefresh
    st_autorefresh(interval=1000, key="lidar_refresh")

else:
    uploaded = st.file_uploader(
        "Upload TF-Luna CSV",
        type=["csv"],
        help="Expected columns: t_ms, dist_cm, strength, temp_c, angle, valid"
    )

    if uploaded is None:
        st.info("Upload a real TF-Luna CSV to view recorded readings.")
        st.stop()

    raw = pd.read_csv(uploaded)
    required = ["t_ms", "dist_cm", "valid"]

    if not all(c in raw.columns for c in required):
        st.error(f"CSV must contain these columns: {required}")
        st.stop()

    raw["time"] = pd.to_datetime(
        raw["t_ms"], unit="ms", errors="coerce"
    ).dt.strftime("%H:%M:%S")
    raw["distance_m"] = pd.to_numeric(
        raw["dist_cm"], errors="coerce"
    ) / 100.0
    raw["valid"] = pd.to_numeric(
        raw["valid"], errors="coerce"
    ).fillna(0).astype(int)

    raw = raw[
        (raw["valid"] == 1) &
        (raw["distance_m"] > 0)
    ].copy()

    if raw.empty:
        st.error("No valid distance readings in this file.")
        st.stop()

    raw = raw.sort_values("t_ms").reset_index(drop=True)
    raw["closing_velocity"] = -raw["distance_m"].diff(5) / 0.5
    raw["closing_acceleration"] = raw["closing_velocity"].diff() / 0.1
    raw["ttc_s"] = np.where(
        raw["closing_velocity"] > 0.15,
        raw["distance_m"] / raw["closing_velocity"],
        np.nan
    )

    raw["rule_risk"] = [
        risk_rule(d, v, bool(ok))
        for d, v, ok in zip(
            raw["distance_m"],
            raw["closing_velocity"].fillna(0),
            raw["valid"]
        )
    ]

    # Recorded data mode displays real measurements.
    # Predictions are intentionally omitted until a model is validated
    # on suitable real training data with matching feature definitions.
    st.subheader("Recorded TF-Luna data")
    st.dataframe(raw.tail(100), use_container_width=True)
    fig = px.line(
        raw, x="t_ms", y="distance_m",
        title="Recorded LiDAR Distance"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download cleaned CSV",
        raw.to_csv(index=False),
        file_name="cleaned_lidar_data.csv",
        mime="text/csv"
    )
    st.stop()

if not st.session_state.history:
    st.warning("Waiting for data...")
    st.stop()

latest = st.session_state.history[-1]

hazard_names = {
    0: "Nominal",
    1: "Approaching / Warning",
    2: "Critical Hazard"
}

c1, c2, c3, c4 = st.columns(4)
c1.metric("Distance", f"{latest['distance_m']:.2f} m")
c2.metric("Closing velocity", f"{latest['closing_velocity']:.2f} m/s")
c3.metric(
    "TTC",
    f"{latest['ttc_s']:.2f} s"
    if np.isfinite(latest["ttc_s"]) else "N/A"
)
c4.metric("Rule-based risk", latest["rule_risk"])

c5, c6 = st.columns(2)
c5.metric(
    "Predicted distance (+0.5 s)",
    f"{latest['predicted_distance_m']:.2f} m"
)
c6.metric(
    "ML hazard class",
    hazard_names[latest["ml_class_id"]]
)

history_df = pd.DataFrame(st.session_state.history)

st.subheader("Live distance and velocity")
fig1 = px.line(
    history_df, x=history_df.index, y="distance_m",
    labels={"x": "Recent samples", "distance_m": "Distance (m)"},
    title="Distance history"
)
st.plotly_chart(fig1, use_container_width=True)

fig2 = px.line(
    history_df, x=history_df.index, y="closing_velocity",
    labels={"x": "Recent samples", "closing_velocity": "Closing velocity (m/s)"},
    title="Closing velocity history"
)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Recent readings")
st.dataframe(history_df.tail(20), use_container_width=True)

st.download_button(
    "Download dashboard history CSV",
    history_df.to_csv(index=False),
    file_name="lidar_dashboard_history.csv",
    mime="text/csv"
)

st.caption(
    "Prototype only. The model is trained on synthetic data; "
    "do not use its output as a certified safety system."
)
