"""Interactive replay of the civil airspace surveillance test partition."""

from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.replay import (
    CHECKPOINT, FUSION, ROOT, UNPROTECTED, EpisodeClass, load_model, replay,
    station_layout, test_partition, track_paths,
)
from src.graph.graph_builder import load_train_config

INK = "#183748"
BLUE = "#0072B2"
GREEN = "#008765"
MARGIN = dict(l=8, r=8, t=12, b=8)


@st.cache_resource(show_spinner=False)
def checkpoint_model(checkpoint_revision):
    return load_model()


@st.cache_data(show_spinner=False)
def scenario_paths(archive_revision):
    paths = {}
    for episode in test_partition():
        paths.setdefault(EpisodeClass(episode.episode_class).name, episode.path)
    return paths


@st.cache_data(show_spinner="Replaying 60 scans with both trackers…", max_entries=24)
def cached_replay(path, severity, checkpoint_revision, episode_revision):
    return replay(path, checkpoint_model(checkpoint_revision), severity)


def airspace(view, i, mode):
    fig = go.Figure()
    def scatter(points, **options):
        x, y, z = (np.asarray(points).reshape(-1, 3) / 1000).T
        fig.add_scatter3d(x=x, y=y, z=z, **options)

    scatter(view.stations[i], mode="markers", marker=dict(symbol="diamond", size=6, color=INK),
            text=view.names, name="Station", hovertemplate="%{text}<extra>Station</extra>")
    scatter(view.detections[i], mode="markers", marker=dict(size=3, color="#668FAD", opacity=.65),
            text=[view.names[s] for s in view.owners[i]], name="Detection",
            hovertemplate="%{text}<br>%{x:.2f}, %{y:.2f}, %{z:.2f} km<extra>Detection</extra>")
    current = view.tracks[mode][i]
    # Draw histories only through the selected scan. Retired tracks stay visible as trails.
    for j, (key, path) in enumerate(track_paths(view.tracks[mode][:i + 1])):
        scatter(path, mode="lines" if len(path) > 1 else "markers", line=dict(color=GREEN, width=4),
                marker=dict(size=2, color=GREEN), legendgroup="trail", showlegend=j == 0, name="Track history",
                hovertemplate=f"Track {key}<br>%{{z:.2f}} km altitude<extra></extra>")
    if current:
        scatter([state[::2] for state in current.values()], mode="markers", marker=dict(size=4, color=GREEN),
                text=[f"Track {key}" for key in current], name="Confirmed",
                hovertemplate="%{text}<br>%{z:.2f} km altitude<extra></extra>")
    fig.update_layout(scene=dict(xaxis_title="East (km)", yaxis_title="North (km)", zaxis_title="Altitude (km)",
                                 aspectmode="manual", aspectratio=dict(x=1, y=1, z=.55)),
                      margin=MARGIN, height=365, legend=dict(orientation="h", y=0), uirevision="airspace")
    return fig


def topology(view, i):
    owners = view.owners[i]
    stations, reports = station_layout(owners, len(view.names))
    fig = go.Figure()
    xs, ys = [], []
    for point, station in zip(reports, stations[owners]):
        xs.extend([station[0], point[0], None])
        ys.extend([station[1], point[1], None])
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color="#ADBDC7", width=1),
                    hoverinfo="skip", showlegend=False)
    for points, tau, names, shape, size in (
            (reports, view.detection_trust[i], [f"{view.names[s]} · Report {j+1}" for j, s in enumerate(owners)],
             "circle", 10),
            (stations, view.radar_trust[i], view.names, "square", 18)):
        fig.add_scatter(x=points[:, 0], y=points[:, 1], mode="markers", text=names, customdata=tau,
                        marker=dict(symbol=shape, size=size, color=tau, coloraxis="coloraxis",
                                    line=dict(width=1, color=INK)), showlegend=False,
                        hovertemplate="%{text}<br>Predicted trust %{customdata:.4f}<extra></extra>")
    for (x, y), name in zip(stations, view.names):
        fig.add_annotation(x=x, y=y+.44, text=str(name).replace("_", " "), showarrow=False)
    fig.update_layout(height=365, margin=dict(l=5, r=5, t=15, b=20), plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False, range=[-1.5, 1.5]),
                      yaxis=dict(visible=False, scaleanchor="x", range=[-1.48, 1.55]),
                      coloraxis=dict(colorscale="Viridis", cmin=0, cmax=1,
                                     colorbar=dict(title="Trust", thickness=9, len=.65)),
                      uirevision="topology")
    return fig


def probabilities(view, i):
    labels = [c.name for c in EpisodeClass]
    values = view.probabilities[i]
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", marker_color=BLUE,
                           text=[f"{v:.1%}" for v in values], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}  %{x:.2%}<extra></extra>"))
    fig.update_layout(margin=dict(l=5, r=28, t=0, b=0), height=160, showlegend=False,
                      xaxis=dict(range=[0, 1.22], visible=False), yaxis=dict(autorange="reversed"),
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig


def main():
    st.set_page_config(page_title="ARGUS-Net | Airspace surveillance", layout="wide")
    st.title("Airspace surveillance")
    archive = ROOT / "data/raw_episodes"
    paths = scenario_paths(archive.stat().st_mtime_ns)
    levels = load_train_config()["baselines"]["severity_levels"]
    with st.sidebar:
        st.header("ARGUS-Net")
        scenario = st.selectbox("Scenario", [c.name for c in EpisodeClass])
        severity = st.slider("Anomaly severity", min_value=min(levels), max_value=max(levels),
                             value=max(levels), step=.05, format="%.2f×", disabled=scenario == "Normal")
        mode = st.radio("Tracker", (UNPROTECTED, FUSION), index=1)
    path = paths[scenario]
    view = cached_replay(path, severity if scenario != "Normal" else 1.0,
                         CHECKPOINT.stat().st_mtime_ns, path.stat().st_mtime_ns)
    with st.sidebar:
        scan = st.slider("Scan", 1, len(view.stations), 1)
        st.caption(f"Held-out episode {path.stem.removeprefix('episode_')} · {len(view.stations)} scans")
    i = scan - 1
    active = scenario != "Normal" and view.bounds[0] <= scan <= view.bounds[1]
    st.caption(f"{scenario}  /  Scan {scan:02d} of {len(view.stations)}  /  "
               f"{'Anomaly window' if active else 'Clean interval'}")
    spatial, graph = st.columns([1.4, 1])
    with spatial:
        st.subheader("Airspace tracks")
        st.plotly_chart(airspace(view, i, mode), use_container_width=True, key="airspace")
    with graph:
        st.subheader("Radar–detection graph")
        st.plotly_chart(topology(view, i), use_container_width=True, key="graph")
    st.divider()
    error, classes, trust = st.columns([.8, 1.15, 1.4])
    with error:
        st.subheader("Tracking error")
        st.metric("OSPA", f"{view.ospa[mode][i]:.2f} m")
        st.caption(f"{mode} · {len(view.tracks[mode][i])} confirmed tracks")
    with classes:
        st.subheader("Scenario probability")
        st.plotly_chart(probabilities(view, i), use_container_width=True, key="classes")
    with trust:
        st.subheader("Station trust")
        gauges = st.columns(2)
        for j, (name, tau) in enumerate(zip(view.names, view.radar_trust[i], strict=True)):
            gauges[j % 2].progress(float(tau), text=f"{name.replace('_', ' ')}  ·  {tau:.1%}")
    st.caption("Graph colors, scenario probabilities and station trust come from ST-GAT for the selected scan.")


if __name__ == "__main__":
    main()
