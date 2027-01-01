"""Derived pad-sphere MJCF. Skips when wuji-description is not cloned."""

from __future__ import annotations

import pytest

from assets.dexhand2.build.gen_derived import SITE_SURFACE_GATE_M, generate
from assets.dexhand2.build.ingest_official import DEFAULT_UPSTREAM


def test_derived_pad_spheres_gate_when_cloned() -> None:
    mjcf = DEFAULT_UPSTREAM / "hand2/hand2_3/body/mjcf/right.xml"
    stl = DEFAULT_UPSTREAM / "hand2/hand2_3/body/meshes/right/r_index_finger_tip_sensor_frame.STL"
    if not mjcf.is_file() or not stl.is_file():
        pytest.skip("wuji-description Hand 2.3 meshes not cloned")
    report = generate("right")
    assert report["all_gates_ok"], report["fingers"]
    for finger, info in report["fingers"].items():
        assert len(info["spheres"]) == 3, finger
        assert info["site_to_nearest_surface_m"] < SITE_SURFACE_GATE_M, finger
    text = open(report["output"], encoding="utf-8").read()
    assert "contype=\"0\" conaffinity=\"0\"" in text
    assert "r_index_finger_tip_sensor_frame_pad_0" in text
    assert 'condim="4"' in text
    # Official hull mesh is still present (visual/disabled), not deleted.
    assert 'mesh="r_index_finger_tip_sensor_frame"' in text
