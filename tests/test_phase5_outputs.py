"""Artifact and interaction checks against the held-out archive and trained weights."""

from io import BytesIO
from shutil import copyfile

import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from dashboard import app
from src.evaluation import plot_paper_figs as paper
from src.evaluation import replay as replay_module
from src.evaluation.replay import CHECKPOINT, FUSION, ROOT, UNPROTECTED, EpisodeClass, read_episode, test_partition as partition


EXPECTED_FIGURES = (
    "fig1_trajectory_comparison", "fig2_trust_timeline", "fig3_gnn_attention",
    "fig4_ospa_over_time", "fig5_benchmark_and_severity",
)


@pytest.fixture(scope="module")
def episodes():
    return partition()


def test_dashboard_uses_demo_archives_with_only_gitkeep(tmp_path, monkeypatch):
    raw = tmp_path / "data/raw_episodes"
    raw.mkdir(parents=True)
    (raw / ".gitkeep").touch()
    demos = tmp_path / "data/demo_episodes"
    demos.mkdir()
    for scenario in EpisodeClass:
        filename = f"{scenario.name}.npz"
        copyfile(ROOT / "data/demo_episodes" / filename, demos / filename)
    monkeypatch.setattr(replay_module, "ROOT", tmp_path)
    monkeypatch.setattr(replay_module, "split_episodes",
                        lambda *args: pytest.fail("Demo selection called split_episodes"))

    paths = app.scenario_paths(raw.stat().st_mtime_ns)
    assert set(paths) == {scenario.name for scenario in EpisodeClass}
    for scenario in EpisodeClass:
        path = paths[scenario.name]
        assert path == demos / f"{scenario.name}.npz"
        with np.load(path, allow_pickle=False) as data:
            assert int(data["episode_class"]) == scenario


def test_five_paired_publication_exports(tmp_path, episodes, monkeypatch):
    representative = next(e for e in episodes if e.episode_class == EpisodeClass.NodeCollusion)
    # Check the numerical artists before rasterization, including 3D paths and attention weights.
    savefig = Figure.savefig
    def verified_save(fig, path, **kwargs):
        if path.suffix == ".png":
            artists = 0
            for ax in fig.axes:
                for line in ax.lines:
                    coords = line.get_data_3d() if hasattr(line, "get_data_3d") else line.get_data()
                    assert all(np.isfinite(v).all() for v in coords)
                    artists += bool(len(coords[0]))
                for coll in ax.collections:
                    assert np.isfinite(coll.get_offsets()).all()
                    if coll.get_array() is not None:
                        assert np.isfinite(coll.get_array()).all()
                    artists += bool(len(coll.get_offsets()))
                for bar in ax.patches:
                    if hasattr(bar, "get_height"):
                        assert np.isfinite(bar.get_height())
                        artists += 1
            assert artists > 0
        return savefig(fig, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", verified_save)
    curves = paper.generate(tmp_path, episodes=[representative], workers=1)
    assert set(curves) == {UNPROTECTED, FUSION}
    assert all(x.shape == (representative.scan_count,) and np.isfinite(x).all() for x in curves.values())
    assert {p.name for p in tmp_path.iterdir()} == {f"{name}.{ext}" for name in EXPECTED_FIGURES for ext in ("png", "pdf")}
    check_exports(tmp_path)


def check_exports(directory):
    for name in EXPECTED_FIGURES:
        with Image.open(directory / f"{name}.png") as image:
            assert image.info["dpi"] == pytest.approx((300, 300), abs=.01)
            pixels = np.asarray(image.convert("L"))
            assert pixels.shape[1] >= 2100 and (pixels < 200).mean() > .01
        page, = PdfReader(BytesIO((directory / f"{name}.pdf").read_bytes())).pages
        assert page.mediabox.width == pytest.approx(7.16 * 72, abs=.01)
        assert len(page.extract_text().split()) >= 10


def test_published_bundle_covers_full_anomaly_partition(episodes):
    directory = ROOT / "results/figures"
    check_exports(directory)
    count = sum(e.episode_class != EpisodeClass.Normal for e in episodes)
    page, = PdfReader(directory / "fig4_ospa_over_time.pdf").pages
    assert f"n={count}" in "".join(page.extract_text().split())


@pytest.mark.parametrize("scenario", list(EpisodeClass))
def test_dashboard_replay_alignment_and_severity(episodes, scenario):
    sample = next(e for e in episodes if e.episode_class == scenario)
    path = sample.path
    nominal, _, bounds = read_episode(path)
    view = app.cached_replay(path, .25, CHECKPOINT.stat().st_mtime_ns, path.stat().st_mtime_ns)
    np.testing.assert_allclose(view.truth, [a.states[:, ::2] for a in nominal.truth])
    assert view.bounds == bounds
    assert view.radar_trust.shape == (sample.scan_count, len(view.names))
    assert view.probabilities.shape == (sample.scan_count, len(EpisodeClass))
    np.testing.assert_allclose(view.probabilities.sum(axis=1), 1, atol=1e-6)
    for i in range(sample.scan_count):
        values = view.detection_trust[i]
        assert len(values) == len(view.detections[i]) == len(view.owners[i])
        assert np.all((values >= 0) & (values <= 1))
    assert np.all((view.radar_trust >= 0) & (view.radar_trust <= 1))
    for mode in (UNPROTECTED, FUSION):
        assert np.isfinite(view.ospa[mode]).all()
        chart = app.airspace(view, bounds[0] - 1, mode)
        np.testing.assert_allclose(chart.data[0].x, view.stations[bounds[0]-1, :, 0] / 1000)
    i = bounds[0] - 1
    np.testing.assert_allclose(app.topology(view, i).data[-1].customdata, view.radar_trust[i])
    np.testing.assert_allclose(app.probabilities(view, i).data[0].x, view.probabilities[i])


def test_streamlit_controls_select_cached_scan_and_tracker():
    ui = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=120).run()
    assert not ui.exception
    ui.selectbox[0].set_value("NodeCollusion")
    ui.run()
    ui.slider[0].set_value(.50)
    ui.slider[1].set_value(30)
    ui.run()
    assert not ui.exception
    path = app.scenario_paths((ROOT / "data/raw_episodes").stat().st_mtime_ns)["NodeCollusion"]
    view = app.cached_replay(path, .5, CHECKPOINT.stat().st_mtime_ns, path.stat().st_mtime_ns)
    assert ui.metric[0].value == f"{view.ospa[FUSION][29]:.2f} m"
    ui.radio[0].set_value(UNPROTECTED)
    ui.slider[1].set_value(46)
    ui.run()
    assert not ui.exception
    assert ui.metric[0].value == f"{view.ospa[UNPROTECTED][45]:.2f} m"
    assert len(ui.get("plotly_chart")) == 3
