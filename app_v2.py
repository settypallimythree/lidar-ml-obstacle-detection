
import time
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt

from PIL import Image
from ultralytics import YOLO
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingClassifier
)

# -----------------------------
# 1. LOAD YOLO MODEL
# -----------------------------

try:
    model = yolo_model
    print("Using existing YOLO model")
except NameError:
    model = YOLO("yolov8n.pt")
    print("Loaded YOLOv8n model")

# -----------------------------
# 2. ML MODEL TRAINING
# -----------------------------

FEATURES = [
    "distance_m", "distance_lag_1", "distance_lag_2",
    "distance_lag_5", "distance_lag_10",
    "closing_velocity", "closing_acceleration"
]

def train_demo_models():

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
        (distance < 0.30) |
        ((velocity > 0.15) & (ttc < 1.5)),
        2,
        np.where(
            (distance < 1.5) |
            ((velocity > 0.15) & (ttc < 3.0)),
            1,
            0
        )
    )

    reg = RandomForestRegressor(
        n_estimators=80,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )

    clf = HistGradientBoostingClassifier(
        max_iter=100,
        random_state=42
    )

    reg.fit(data[FEATURES], future_distance)
    clf.fit(data[FEATURES], hazard)

    return reg, clf


reg_model, clf_model = train_demo_models()

# -----------------------------
# 3. RISK CLASSIFICATION
# -----------------------------

def risk_rule(distance, velocity):

    if not np.isfinite(distance) or distance <= 0:
        return "SENSOR FAULT"

    ttc = distance / velocity if velocity > 0.15 else np.inf

    if distance < 0.30:
        return "CRITICAL"
    elif ttc < 1.5 or distance < 0.75:
        return "HIGH RISK"
    elif ttc < 3.0 or distance < 1.5:
        return "WARNING"
    else:
        return "LOW RISK"


# -----------------------------
# 4. LIVE YOLO + LIDAR FUNCTION
# -----------------------------

def detect_live(
    frame,
    distance,
    threshold,
    confidence,
    state
):

    if frame is None:
        return (
            None, "Allow webcam access", 0,
            "--", "--", "N/A", "WAITING",
            "--", "Waiting for camera",
            pd.DataFrame(columns=["Time (s)", "Distance (m)"]),
            pd.DataFrame(columns=["Time (s)", "Velocity (m/s)"]),
            state
        )

    now = time.time()

    previous_d = state.get("distance")
    previous_t = state.get("time")
    history = list(state.get("history", []))

    dt = now - previous_t if previous_t is not None else 0

    velocity = (
        (previous_d - distance) / dt
        if previous_d is not None and dt > 0.05
        else 0.0
    )

    ttc = distance / velocity if velocity > 0.15 else None

    predicted = max(0, distance - velocity * 0.5)

    risk = risk_rule(distance, velocity)

    hazard_names = {
        "CRITICAL": "Critical Hazard",
        "HIGH RISK": "High Hazard",
        "WARNING": "Moderate Hazard",
        "LOW RISK": "Low Hazard",
        "SENSOR FAULT": "Sensor Fault"
    }

    hazard = hazard_names[risk]

    # YOLO object detection
    result = model.predict(
        source=frame,
        conf=confidence,
        imgsz=640,
        verbose=False
    )[0]

    annotated = Image.fromarray(
        result.plot()[:, :, ::-1].copy()
    )

    count = len(result.boxes)

    names = []

    for box in result.boxes:
        cls = int(box.cls[0])
        score = float(box.conf[0])
        names.append(
            f"{model.names[cls]} ({score:.0%})"
        )

    label_text = (
        "\n".join(names)
        if names else "No objects detected"
    )

    # ML prediction
    features = pd.DataFrame([{
        "distance_m": distance,
        "distance_lag_1": distance + velocity * 0.1,
        "distance_lag_2": distance + velocity * 0.2,
        "distance_lag_5": distance + velocity * 0.5,
        "distance_lag_10": distance + velocity,
        "closing_velocity": velocity,
        "closing_acceleration": 0.0
    }])[FEATURES]

    predicted = float(reg_model.predict(features)[0])
    ml_class = int(clf_model.predict(features)[0])

    ml_names = {
        0: "Nominal",
        1: "Approaching / Warning",
        2: "Critical Hazard"
    }

    history.append({
        "timestamp": now,
        "Time (s)": round(
            now - history[0]["timestamp"], 2
        ) if history else 0,
        "Distance (m)": float(distance),
        "Velocity (m/s)": float(velocity)
    })

    history = history[-60:]

    distance_df = pd.DataFrame(history)[
        ["Time (s)", "Distance (m)"]
    ]

    velocity_df = pd.DataFrame(history)[
        ["Time (s)", "Velocity (m/s)"]
    ]

    new_state = {
        "distance": float(distance),
        "time": now,
        "history": history
    }

    return (
        annotated,
        label_text,
        count,
        f"{distance:.2f} m",
        f"{velocity:.2f} m/s",
        f"{ttc:.2f} s" if ttc is not None else "N/A",
        risk,
        f"{predicted:.2f} m",
        ml_names[ml_class],
        distance_df,
        velocity_df,
        new_state
    )


# -----------------------------
# 5. TF-LUNA CSV ANALYSIS
# -----------------------------

def analyze_csv(file_path):

    if file_path is None:
        return pd.DataFrame(), "Please upload a CSV file."

    raw = pd.read_csv(file_path)

    # Support both CSV formats
    if "t_ms" in raw.columns:
        time_col = "t_ms"
    elif "timestamp_ms" in raw.columns:
        time_col = "timestamp_ms"
    else:
        return pd.DataFrame(), "Missing timestamp column."

    if "dist_cm" in raw.columns:
        distance_col = "dist_cm"
    elif "distance_cm" in raw.columns:
        distance_col = "distance_cm"
    else:
        return pd.DataFrame(), "Missing distance column."

    raw["time_s"] = (
        pd.to_numeric(raw[time_col], errors="coerce") / 1000
    )

    raw["distance_m"] = (
        pd.to_numeric(raw[distance_col], errors="coerce") / 100
    )

    if "valid" in raw.columns:
        raw = raw[
            pd.to_numeric(raw["valid"], errors="coerce") == 1
        ].copy()

    raw = raw.dropna(
        subset=["time_s", "distance_m"]
    )

    raw = raw[raw["distance_m"] > 0].copy()

    if raw.empty:
        return pd.DataFrame(), "No valid LiDAR readings."

    raw = raw.sort_values("time_s").reset_index(drop=True)

    dt = raw["time_s"].diff()

    raw["closing_velocity"] = (
        -raw["distance_m"].diff() / dt
    )

    raw["closing_acceleration"] = (
        raw["closing_velocity"].diff() / dt
    )

    raw["ttc_s"] = np.where(
        raw["closing_velocity"] > 0.15,
        raw["distance_m"] /
        raw["closing_velocity"].clip(lower=0.15),
        np.nan
    )

    raw["rule_risk"] = [
        risk_rule(d, v if np.isfinite(v) else 0)
        for d, v in zip(
            raw["distance_m"],
            raw["closing_velocity"].fillna(0)
        )
    ]

    return raw, "CSV analysis completed successfully."


# -----------------------------
# 6. GRADIO DASHBOARD
# -----------------------------

with gr.Blocks(
    title="LiDAR + YOLO Integrated Dashboard",
    theme=gr.themes.Soft()
) as app:

    gr.Markdown(
        """
        # 📡 LiDAR + YOLO Integrated Obstacle Detection

        Live laptop webcam object detection and LiDAR
        distance/risk monitoring.
        """
    )

    with gr.Tab("Live Detection Dashboard"):

        gr.Markdown(
            "YOLO uses the webcam. LiDAR distance below is simulated "
            "until actual sensor data is connected."
        )

        state = gr.State({
            "distance": None,
            "time": None,
            "history": []
        })

        with gr.Row():

            webcam = gr.Image(
                sources=["webcam"],
                type="numpy",
                streaming=True,
                label="Laptop Webcam"
            )

            output = gr.Image(
                label="YOLO Object Detection"
            )

        with gr.Row():

            distance = gr.Slider(
                0.05, 5.0,
                value=2.0,
                step=0.05,
                label="Simulated LiDAR Distance (m)"
            )

            threshold = gr.Slider(
                0.25, 3.0,
                value=1.0,
                step=0.05,
                label="Warning Threshold (m)"
            )

            confidence = gr.Slider(
                0.10, 0.90,
                value=0.25,
                step=0.05,
                label="YOLO Confidence"
            )

        with gr.Row():

            count = gr.Number(
                label="Detected Objects",
                precision=0
            )

            dist_out = gr.Textbox(label="Distance")
            velocity_out = gr.Textbox(label="Closing Velocity")

        with gr.Row():

            ttc_out = gr.Textbox(label="Time to Collision")
            risk_out = gr.Textbox(label="Rule-Based Risk")
            predicted_out = gr.Textbox(
                label="Predicted Distance (+0.5 s)"
            )
            hazard_out = gr.Textbox(label="ML Hazard Class")

        labels = gr.Textbox(
            label="Detected Object Labels",
            lines=4
        )

        gr.Markdown("## Distance and Velocity History")

        distance_plot = gr.LinePlot(
            x="Time (s)",
            y="Distance (m)",
            title="Distance History"
        )

        velocity_plot = gr.LinePlot(
            x="Time (s)",
            y="Velocity (m/s)",
            title="Closing Velocity History"
        )

        outputs = [
            output, labels, count,
            dist_out, velocity_out, ttc_out,
            risk_out, predicted_out, hazard_out,
            distance_plot, velocity_plot, state
        ]

        webcam.stream(
            fn=detect_live,
            inputs=[
                webcam, distance, threshold,
                confidence, state
            ],
            outputs=outputs,
            stream_every=0.5,
            concurrency_limit=1
        )

    with gr.Tab("TF-Luna CSV Analysis"):

        gr.Markdown(
            """
            Upload recorded TF-Luna readings.

            Supported columns:
            - `t_ms` or `timestamp_ms`
            - `dist_cm` or `distance_cm`
            - Optional `valid` column
            """
        )

        csv_file = gr.File(
            label="Upload TF-Luna CSV",
            file_types=[".csv"],
            type="filepath"
        )

        analyze_button = gr.Button("Analyze LiDAR CSV")

        csv_status = gr.Textbox(label="Analysis Status")

        csv_table = gr.Dataframe(
            label="LiDAR Readings and Risk Analysis"
        )

        analyze_button.click(
            fn=analyze_csv,
            inputs=[csv_file],
            outputs=[csv_table, csv_status]
        )

    gr.Markdown(
        """
        **Prototype disclaimer:** Simulation values are not physical
        sensor readings. ML models are trained on synthetic demo data.
        YOLO labels come from camera images; LiDAR measures distance.
        This is not a certified safety system.
        """
    )

app.queue().launch(share=True)
