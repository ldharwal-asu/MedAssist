from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import IsolationForest


def generate_synthetic_sensor_data(num_points: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=num_points, freq="h")

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_c": 37 + rng.normal(0, 0.35, size=num_points),
            "voltage_v": 12 + rng.normal(0, 0.08, size=num_points),
            "calibration_score": 0.98 + rng.normal(0, 0.01, size=num_points),
        }
    )
    frame["anomaly_injected"] = False

    anomaly_windows = [
        (35, 40, {"temperature_c": 47.5}),
        (110, 118, {"voltage_v": 10.6}),
        (180, 195, {"calibration_score": 0.78}),
    ]

    for start, end, updates in anomaly_windows:
        for column, value in updates.items():
            frame.loc[start:end, column] = value + rng.normal(0, 0.05, size=end - start + 1)
        frame.loc[start:end, "anomaly_injected"] = True

    return frame


def prepare_sensor_data(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    if "timestamp" not in prepared.columns:
        prepared.insert(0, "timestamp", pd.RangeIndex(start=0, stop=len(prepared)))

    required_columns = ["temperature_c", "voltage_v", "calibration_score"]
    missing = [column for column in required_columns if column not in prepared.columns]
    if missing:
        raise ValueError(
            "Sensor data must include columns: temperature_c, voltage_v, calibration_score. "
            f"Missing: {', '.join(missing)}"
        )

    return prepared


def run_isolation_forest(
    frame: pd.DataFrame,
    contamination: float = 0.08,
    random_state: int = 42,
) -> pd.DataFrame:
    prepared = prepare_sensor_data(frame)
    features = prepared[["temperature_c", "voltage_v", "calibration_score"]]

    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
    )
    predictions = model.fit_predict(features)
    scores = model.decision_function(features)

    analyzed = prepared.copy()
    analyzed["anomaly_score"] = scores
    analyzed["is_anomaly"] = predictions == -1
    return analyzed


def build_anomaly_figure(frame: pd.DataFrame) -> go.Figure:
    analyzed = frame.copy()
    if "is_anomaly" not in analyzed.columns:
        analyzed = run_isolation_forest(analyzed)
    anomalies = analyzed[analyzed["is_anomaly"]]

    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Temperature (C)", "Voltage (V)", "Calibration Score"),
    )

    series = [
        ("temperature_c", "Temperature", "#0b7285"),
        ("voltage_v", "Voltage", "#2b8a3e"),
        ("calibration_score", "Calibration", "#c92a2a"),
    ]

    for row_index, (column, label, color) in enumerate(series, start=1):
        figure.add_trace(
            go.Scatter(
                x=analyzed["timestamp"],
                y=analyzed[column],
                name=label,
                mode="lines",
                line={"color": color, "width": 2},
                showlegend=row_index == 1,
            ),
            row=row_index,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=anomalies["timestamp"],
                y=anomalies[column],
                name="Flagged anomaly",
                mode="markers",
                marker={"color": "#e03131", "size": 8, "symbol": "diamond"},
                showlegend=row_index == 1,
            ),
            row=row_index,
            col=1,
        )

    figure.update_layout(
        height=760,
        margin={"l": 40, "r": 20, "t": 70, "b": 30},
        legend={"orientation": "h", "y": 1.08},
    )
    return figure
