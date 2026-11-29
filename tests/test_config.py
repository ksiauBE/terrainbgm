"""Tests for the simple config schema: `radius` + `annulus` + `z` sections
auto-derive rings / n_radial_k / z_ladder (legacy explicit keys still work)."""

from __future__ import annotations

import math

import pytest

from terrainbgm.config import ConfigError, config_from_dict
from tests.conftest import SMALL_DICT, small_config


def _simple(**over):
    d = {
        "center": [0.0, 0.0],
        "core_half": 36.0,
        "n_sectors": 24,
        "n_azim": 6,
        "radius": 1000.0,
        "z": {"first": 2.0, "growth": 1.2, "layers": 10, "top": 400.0},
        "terrain": {"mode": "flat", "z": 0.0},
    }
    d.update(over)
    return d


def test_legacy_schema_still_works():
    c = small_config()
    assert c.rings == tuple(SMALL_DICT["rings"])
    assert c.z_ladder == tuple(SMALL_DICT["z_ladder"])


def test_simple_schema_derives_valid_rings():
    c = config_from_dict(_simple())
    assert c.rings[-1] == 1000.0  # outer radius exact
    assert c.rings[0] >= math.sqrt(2.0) * 36.0 * (1.0 + 1e-9)  # clears core square
    for k in range(len(c.rings) - 1):
        assert c.rings[k + 1] / c.rings[k] <= 1.25 + 1e-12
    assert len(c.n_radial_k) == len(c.rings)
    assert all(n >= 1 for n in c.n_radial_k)


def test_simple_schema_default_r1_and_radial():
    c = config_from_dict(_simple())  # no annulus key at all
    # default r1: smallest multiple of 5 >= sqrt(2)*core_half*1.02
    assert c.rings[0] == math.ceil(math.sqrt(2.0) * 36.0 * 1.02 / 5.0) * 5.0
    # auto radial counts: roughly square cells, never finer than core edge
    core_edge = 2.0 * 36.0 / c.core_nx
    assert all(n >= 1 for n in c.n_radial_k)
    assert c.n_radial_k[0] * core_edge >= (c.rings[0] - 36.0) - core_edge


def test_simple_schema_annulus_growth_fills_intermediate_rings():
    # the user's earlier 2-ring intent [512.227407, 1000] is invalid on its
    # own (ratio 1.95 > 1.25); with radius+r1+growth the middle rings are
    # auto-filled so the ratio holds by construction
    d = _simple(core_half=150.0, radius=1000.0,
                annulus={"r1": 512.227407, "growth": 1.25, "radial": "auto"})
    c = config_from_dict(d)
    assert c.rings[0] == 512.227407 and c.rings[-1] == 1000.0
    assert len(c.rings) == 4  # 512.2, 640.3, 800.4, 1000
    for k in range(len(c.rings) - 1):
        assert c.rings[k + 1] / c.rings[k] <= 1.25 + 1e-12


def test_simple_schema_radial_int_and_list():
    c = config_from_dict(_simple(annulus={"radial": 3}))
    assert c.n_radial_k == (3,) * len(c.rings)
    c = config_from_dict(_simple(radius=100.0, annulus={"r1": 55.0, "radial": [2, 2, 2, 1]}))
    assert c.n_radial_k == (2, 2, 2, 1) and len(c.rings) == 4
    with pytest.raises(ConfigError):
        config_from_dict(_simple(radius=100.0, annulus={"r1": 55.0, "radial": [2, 2]}))


def test_simple_schema_z_derivation():
    c = config_from_dict(_simple())
    assert c.n_z == 11  # layers=10 -> 10 ladder interfaces + lid
    assert c.z_ladder[0] == 2.0
    th = [c.z_ladder[0]] + [c.z_ladder[k + 1] - c.z_ladder[k] for k in range(len(c.z_ladder) - 1)]
    for k in range(len(th) - 1):
        assert th[k + 1] <= 1.2 * th[k] + 1e-9
    assert c.z_top == 400.0


def test_simple_schema_conflicts_rejected():
    d = _simple()
    d["rings"] = [55.0, 1000.0]  # both legacy and new outer boundary
    with pytest.raises(ConfigError):
        config_from_dict(d)
    d = _simple()
    d["z_ladder"] = [2.0, 4.4]
    with pytest.raises(ConfigError):
        config_from_dict(d)
    d = _simple()
    del d["radius"]
    with pytest.raises(ConfigError):
        config_from_dict(d)
    with pytest.raises(ConfigError):
        config_from_dict(_simple(z={"first": 2.0, "growth": 1.3, "top": 400.0}))
    with pytest.raises(ConfigError):
        config_from_dict(_simple(annulus={"growth": 1.5}))


def test_new_schema_equivalent_to_legacy_when_explicit():
    d = _simple(annulus={"r1": 55.0, "growth": 1.25, "radial": [6, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1]})
    c_new = config_from_dict(d)
    d_legacy = {
        "center": [0.0, 0.0],
        "core_half": 36.0,
        "n_sectors": 24,
        "n_azim": 6,
        "rings": list(c_new.rings),
        "n_radial_k": list(c_new.n_radial_k),
        "z_ladder": list(c_new.z_ladder),
        "z_top": c_new.z_top,
        "terrain": {"mode": "flat", "z": 0.0},
    }
    c_leg = config_from_dict(d_legacy)
    assert c_new.rings == c_leg.rings
    assert c_new.n_radial_k == c_leg.n_radial_k
    assert c_new.z_ladder == c_leg.z_ladder
    assert c_new.z_top == c_leg.z_top


def test_layers_lid_flat():
    # top=100, flat z=10, first=2, growth=1.2 -> budget 88 -> 12 layers
    d = _simple(z={"first": 2.0, "growth": 1.2, "layers": "lid", "top": 100.0},
                terrain={"mode": "flat", "z": 10.0})
    c = config_from_dict(d)
    assert c.n_z - 1 == 12
    assert c.z_ladder[-1] <= 100.0 - 10.0 - 2.0 + 1e-9  # lid clearance >= first layer
    assert c.z_top == 100.0
    with pytest.raises(ConfigError):
        config_from_dict(_simple(z={"first": 2.0, "layers": "bogus", "top": 100.0},
                                 terrain={"mode": "flat", "z": 0.0}))
    with pytest.raises(ConfigError):  # top too low for the terrain
        config_from_dict(_simple(z={"first": 2.0, "layers": "lid", "top": 5.0},
                                 terrain={"mode": "flat", "z": 10.0}))


def test_layers_lid_stl(tmp_path):
    from tests.test_terrain import heightfield_triangles, write_ascii_stl

    stl = tmp_path / "hill.stl"
    write_ascii_stl(stl, heightfield_triangles(lambda X, Y: 30.0 + 0 * X, -50, 50, -50, 50, 21))
    d = _simple(z={"first": 2.0, "growth": 1.2, "layers": "lid", "top": 100.0},
                terrain={"mode": "stl", "stl": str(stl)})
    c = config_from_dict(d)
    # z_ref = 30 -> budget 68 -> cumsum 2,6.4,...,58.14 (n=6) fits, n=7 (66.1) fits? 66.1<=68 yes, n=8 84>68
    assert c.z_ladder[-1] <= 100.0 - 30.0 - 2.0 + 1e-9
    assert c.n_z - 1 >= 1
