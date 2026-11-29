"""Shared fixtures/helpers for the M1 test suite (SPEC 8, tests 1-3, 6, 7)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from terrainbgm.config import Config, config_from_dict, load_config
from terrainbgm.columns import build_mesh
from terrainbgm.lattice import MeshData

# Small flat-terrain config used across the suite.
# n_sectors=24, n_azim=3 -> n_rays=72, core_nx=core_ny=18, sector angle 15 deg,
# realized core edge grading 1+sin(2*5deg)=1.1736 <= 1.2.
# rings 20/25/31.25 (ratio 1.25), r_1=20 >= sqrt(2)*10.
# z thicknesses 2, 2.4, 2.88, 3.456, 4.1472 (ratios 1.2), z_top=14.8832.
SMALL_DICT = {
    "center": [0.0, 0.0],
    "core_half": 10.0,
    "n_sectors": 24,
    "n_azim": 3,
    "rings": [20.0, 25.0, 31.25],
    "n_radial_k": [1, 1, 2],
    "z_ladder": [2.0, 4.4, 7.28, 10.736],
    "z_top": 14.8832,
    "terrain": {"mode": "flat", "z": 0.0},
}

# derived expectations for SMALL_DICT
CORE_NX = 18
CORE_NY = 18
N_Z = 5
N_PLAN_CELLS = CORE_NX * CORE_NY + 12 * 6 * (1 + 1 + 2)  # 324 + 288 = 612
N_CELLS = N_PLAN_CELLS * N_Z  # 3060
N_PLAN_POINTS = (CORE_NX + 1) * (CORE_NY + 1) + 3 * 72 + 72  # 361 + 216 + 72 = 649
N_POINTS = N_PLAN_POINTS * (N_Z + 1)  # 3894


def small_config(**overrides) -> Config:
    d = {k: (list(v) if isinstance(v, list) else v) for k, v in SMALL_DICT.items()}
    d.update(overrides)
    return config_from_dict(d)


def write_config(tmp_path: Path, **overrides) -> Path:
    d = {k: (list(v) if isinstance(v, list) else v) for k, v in SMALL_DICT.items()}
    d.update(overrides)
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


@pytest.fixture(scope="session")
def cfg() -> Config:
    return small_config()


@pytest.fixture(scope="session")
def mesh(cfg) -> MeshData:
    return build_mesh(cfg)


@pytest.fixture(scope="session")
def cfg_path(tmp_path_factory) -> Path:
    return write_config(tmp_path_factory.mktemp("cfg"))
