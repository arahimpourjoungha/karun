"""Cortical renders: channel values reach the cortex under their channel, and the figures draw."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("nilearn")

from karun.viz import brain  # noqa: E402


@pytest.fixture(scope="module")
def pos():
    return brain.channel_positions()


def test_headband_positions_match_the_simulator_maps(pos):
    from karun.simulate.maps import fnirs_channels
    assert pos["label"].tolist() == fnirs_channels()["label"].tolist()
    assert np.isfinite(pos[["x", "y", "z"]].to_numpy()).all(1).sum() >= 30


def test_projection_lands_on_the_cortex_near_the_channel(pos):
    xyz = pos[["x", "y", "z"]].to_numpy(float)
    on = brain.project(xyz)
    verts = brain.cortex()[0]
    ok = np.isfinite(on).all(1)
    assert all(any((verts == p).all(1)) for p in on[ok][:5])
    assert np.nanmax(np.linalg.norm(on[ok] - xyz[ok], axis=1)) < 40


def test_one_channel_value_stays_under_that_channel(pos):
    v = np.zeros(len(pos))
    k = int(np.flatnonzero(np.isfinite(pos[["x", "y", "z"]].to_numpy()).all(1))[0])
    v[k] = 5.0
    vv = brain.vertex_values(v, pos)
    verts = brain.cortex()[0]
    anchor = brain.project(pos)[k]
    peak = verts[np.nanargmax(vv)]
    assert np.linalg.norm(peak - anchor) < 15             # within the spreading radius
    far = np.linalg.norm(verts - anchor, axis=1) > 60
    assert np.nan_to_num(vv[far]).max() == 0


def test_figures_draw(pos):
    rng = np.random.default_rng(0)
    n = len(pos)
    fig = brain.surface_map(rng.normal(size=n), pos, label="t", threshold=0.5)
    assert len(fig.axes) == 4
    A = rng.normal(size=(n, n)); M = (A + A.T) / 2
    fig = brain.connectivity_map(M, pos, top=10)
    assert len(fig.axes) == 3
    ax = brain.connectivity_matrix(M)
    assert ax.images


def test_wrong_lengths_are_refused(pos):
    with pytest.raises(ValueError, match="values for"):
        brain.vertex_values(np.zeros(3), pos)
    with pytest.raises(ValueError, match="matrix is"):
        brain.connectivity_map(np.zeros((3, 3)), pos)
