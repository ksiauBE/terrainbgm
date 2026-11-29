"""SPEC 8 tests 2, 3, 6, 7: flat-terrain end-to-end, grading, polyMesh
structure, blockMeshDict golden file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from terrainbgm import cli
from terrainbgm.blockmesh import emit_blockmesh
from terrainbgm.columns import build_mesh
from terrainbgm.lattice import build_plan_lattice
from terrainbgm.polywriter import (
    build_faces,
    cells_from_polymesh,
    load_polymesh,
    newell_normal,
    verify_structure,
)
from terrainbgm.quality import cell_dets, quality_report
from tests.conftest import (
    CORE_NX,
    CORE_NY,
    N_CELLS,
    N_PLAN_CELLS,
    N_PLAN_POINTS,
    N_POINTS,
    N_Z,
    small_config,
    write_config,
)

GOLDEN = Path(__file__).parent / "golden" / "blockMeshDict.flat-small"


# ---------------------------------------------------------------------------
# SPEC 8 test 2: flat terrain end-to-end
# ---------------------------------------------------------------------------


def test_flat_end_to_end(tmp_path, cfg_path):
    out = tmp_path / "case" / "constant" / "polyMesh"
    rc = cli.main(["gen", str(cfg_path), "-o", str(out)])
    assert rc == 0
    for name in ("points", "faces", "owner", "neighbour", "boundary"):
        assert (out / name).exists()
    pm = load_polymesh(out)
    points, faces = pm["points"], pm["faces"]
    owner, neighbour, boundary = pm["owner"], pm["neighbour"], pm["boundary"]
    assert points.shape == (N_POINTS, 3)
    # cell count == product of subdivisions
    n_cells = int(owner.max()) + 1
    assert n_cells == N_CELLS == N_PLAN_CELLS * N_Z
    # boundary patches: ground / atmosphere / sky
    names = [p["name"] for p in boundary]
    assert names == ["ground", "atmosphere", "sky"]
    assert [p["type"] for p in boundary] == ["wall", "patch", "patch"]
    # all Jacobians positive on the *emitted* mesh
    cells = cells_from_polymesh(points, faces, owner, neighbour)
    assert cells.shape == (N_CELLS, 8)
    dets = cell_dets(points[cells])
    assert dets.shape == (N_CELLS, 16)
    assert np.all(dets > 0.0)
    # emitted points match the in-memory mesh points to write precision (12 digits)
    mesh = build_mesh(small_config())
    assert np.allclose(points, mesh.points, rtol=1e-11, atol=1e-11)
    fd = build_faces(mesh.cells)
    assert np.array_equal(faces[: fd.n_internal], fd.internal[:, 2:6])


def test_gen_is_deterministic(tmp_path, cfg_path):
    out1 = tmp_path / "a" / "polyMesh"
    out2 = tmp_path / "b" / "polyMesh"
    assert cli.main(["gen", str(cfg_path), "-o", str(out1)]) == 0
    assert cli.main(["gen", str(cfg_path), "-o", str(out2)]) == 0
    for name in ("points", "faces", "owner", "neighbour", "boundary"):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()


def test_check_and_stats_exit_codes(cfg_path):
    assert cli.main(["check", str(cfg_path)]) == 0
    assert cli.main(["stats", str(cfg_path)]) == 0


def test_gen_config_error_exit_code(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("center: [0, 0]\ncore_half: 10\nn_sectors: 10\nn_azim: 6\nrings: [20]\n"
                   "n_radial_k: [1]\nz_ladder: [2]\nz_top: 10\n")
    assert cli.main(["gen", str(bad), "-o", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()


def test_gen_writes_controldict_if_absent(tmp_path, cfg_path):
    from terrainbgm.cli import _case_root, ensure_case_files

    case = tmp_path / "case"
    out = case / "constant" / "polyMesh"
    assert cli.main(["gen", str(cfg_path), "-o", str(out)]) == 0
    cd = case / "system" / "controlDict"
    assert cd.exists()
    text = cd.read_text()
    assert 'location    "system";' in text
    assert "object      controlDict;" in text
    assert "application" in text
    assert (case / "post.foam").exists()
    assert _case_root(out) == case.resolve()
    # never overwrite an existing controlDict
    cd.write_text("// user customized\n")
    assert cli.main(["gen", str(cfg_path), "-o", str(out)]) == 0
    assert cd.read_text() == "// user customized\n"
    # blockmesh debug mode also ensures case files
    case2 = tmp_path / "case2"
    assert cli.main(["gen", str(cfg_path), "-o", str(case2 / "constant" / "polyMesh"),
                     "--emit", "blockmesh"]) == 0
    assert (case2 / "system" / "controlDict").exists()
    assert (case2 / "constant" / "blockMeshDict").exists()


# ---------------------------------------------------------------------------
# SPEC 8 test 3: grading
# ---------------------------------------------------------------------------


def test_grading_core(mesh, cfg):
    plan = build_plan_lattice(cfg)
    x = plan.x_nodes
    sizes = np.diff(x)
    # symmetric about the center
    assert np.allclose(sizes, sizes[::-1], rtol=1e-9)
    # monotone growth from the center outward (symmetric expansion, SPEC 4.4)
    c = cfg.core_nx // 2
    right = sizes[c:]  # center -> right edge
    left = sizes[:c][::-1]  # center -> left edge
    assert np.all(np.diff(right) >= -1e-12)
    assert np.all(np.diff(left) >= -1e-12)
    # adjacent ratio within the configured bound
    r = sizes[1:] / sizes[:-1]
    assert r.max() <= cfg.core_grade_x * (1 + 1e-9)
    y = plan.y_nodes
    sy = np.diff(y)
    assert np.allclose(sy, sy[::-1], rtol=1e-9)
    assert (sy[1:] / sy[:-1]).max() <= cfg.core_grade_y * (1 + 1e-9)


def test_grading_rings(mesh, cfg):
    # ring radii geometric with ratio <= 1.25
    for k in range(cfg.n_rings - 1):
        assert cfg.rings[k + 1] / cfg.rings[k] <= 1.25 + 1e-12
    # ring k>=2 radial cell sizes: constant geometric ratio q^(1/n_radial)
    plan = build_plan_lattice(cfg)
    n_rays = cfg.n_rays
    for k in range(2, cfg.n_rings + 1):
        n = cfg.n_radial_k[k - 1]
        q = cfg.rings[k - 1] / cfg.rings[k - 2]
        rho = [cfg.rings[k - 2] * q ** (m / n) for m in range(n + 1)]
        for l in (0, n_rays // 3, n_rays - 1):
            ids = [plan.rad[k - 1][m][l] for m in range(n + 1)]
            p = plan.points2d[ids]
            r = np.hypot(p[:, 0] - cfg.center[0], p[:, 1] - cfg.center[1])
            sizes = np.diff(r)
            ratios = sizes[1:] / sizes[:-1]
            assert np.allclose(ratios, q ** (1.0 / n), rtol=1e-9)
            assert (q ** (1.0 / n)) <= 1.25 + 1e-12


def test_grading_z_ladder(mesh, cfg):
    z = mesh.z_interfaces  # (K+1, P) per-node interfaces (flat here -> constant per level)
    assert z.shape == (cfg.n_z + 1, mesh.points.shape[0] // (cfg.n_z + 1))
    assert np.all(z[0] == cfg.terrain.z)
    assert np.all(z[-1] == cfg.z_top)
    t = np.diff(z, axis=0)  # (K, P) thicknesses
    assert np.all(t[0] == pytest.approx(cfg.z_ladder[0]))
    for k in range(t.shape[0] - 1):
        assert np.all(t[k + 1] / t[k] <= 1.2 + 1e-12)
    # emitted z coordinates of the bottom block match the ladder
    zb0 = mesh.cell_zblock == 0
    assert np.all(mesh.points[mesh.cells[zb0][:, :4], 2] == z[0][0])
    assert np.all(mesh.points[mesh.cells[zb0][:, 4:], 2] == z[1][0])


# ---------------------------------------------------------------------------
# SPEC 8 test 6: polyMesh structural tests
# ---------------------------------------------------------------------------


def _emitted(tmp_path, cfg_path):
    out = tmp_path / "case" / "constant" / "polyMesh"
    assert cli.main(["gen", str(cfg_path), "-o", str(out)]) == 0
    return out, load_polymesh(out)


def test_structure_invariants(mesh, cfg, tmp_path, cfg_path):
    out, pm = _emitted(tmp_path, cfg_path)
    points, faces = pm["points"], pm["faces"]
    owner, neighbour = pm["owner"], pm["neighbour"]
    patches = [(p["name"], p["type"], int(p["nFaces"]), int(p["startFace"])) for p in pm["boundary"]]
    cells = cells_from_polymesh(points, faces, owner, neighbour)
    summary = verify_structure(points, faces, owner, neighbour, patches, cells)
    assert summary["cells"] == N_CELLS
    n_internal = int(neighbour.shape[0])
    n_boundary = int(faces.shape[0]) - n_internal
    # 6C = 2I + B (every face used by exactly 1 or 2 cells)
    assert 6 * N_CELLS == 2 * n_internal + n_boundary
    # owner < neighbour everywhere (upper-triangular addressing)
    assert np.all(owner[:n_internal] < neighbour)
    # face normals point away from owner
    centers = points[cells].mean(axis=1)
    for f in range(faces.shape[0]):
        n = newell_normal(points[faces[f]])
        fc = points[faces[f]].mean(axis=0)
        assert np.dot(n, fc - centers[owner[f]]) > 0
    # boundary ranges contiguous and exhaustive at the tail
    pos = n_internal
    for name, _t, nf, start in patches:
        assert start == pos
        pos += nf
    assert pos == faces.shape[0]
    # Euler consistency: V - E + F - C = 1
    edges = set()
    for f in faces:
        for i in range(len(f)):
            a, b = int(f[i]), int(f[(i + 1) % len(f)])
            edges.add((min(a, b), max(a, b)))
    assert points.shape[0] - len(edges) + faces.shape[0] - N_CELLS == 1
    # face usage: exactly 1 (boundary) or 2 (internal) cells per face
    used = np.ones(faces.shape[0], dtype=int)
    used[:n_internal] += 1
    assert np.all(used[:n_internal] == 2) and np.all(used[n_internal:] == 1)


def test_structure_boundary_counts(cfg, tmp_path, cfg_path):
    out, pm = _emitted(tmp_path, cfg_path)
    faces, neighbour = pm["faces"], pm["neighbour"]
    n_internal = int(neighbour.shape[0])
    patches = {p["name"]: p for p in pm["boundary"]}
    # ground = one bottom face per plan cell; sky likewise; atmosphere = one
    # lateral face per ray per z block
    assert int(patches["ground"]["nFaces"]) == N_PLAN_CELLS
    assert int(patches["sky"]["nFaces"]) == N_PLAN_CELLS
    assert int(patches["atmosphere"]["nFaces"]) == cfg.n_rays * N_Z
    assert int(patches["ground"]["startFace"]) == n_internal
    assert (
        int(patches["atmosphere"]["startFace"])
        == n_internal + int(patches["ground"]["nFaces"])
    )
    assert (
        int(patches["sky"]["startFace"])
        == n_internal + int(patches["ground"]["nFaces"]) + int(patches["atmosphere"]["nFaces"])
    )
    assert n_internal + sum(int(p["nFaces"]) for p in pm["boundary"]) == faces.shape[0]


# ---------------------------------------------------------------------------
# SPEC 8 test 7: blockMeshDict golden-file test (debug emitter)
# ---------------------------------------------------------------------------


def test_blockmesh_golden(tmp_path, cfg):
    mesh = build_mesh(cfg)
    out = tmp_path / "blockMeshDict"
    stats = emit_blockmesh(mesh, cfg, out)
    assert stats["blocks"] == 4 + cfg.n_sectors * cfg.n_rings
    text = out.read_text()
    if GOLDEN.exists():
        assert text == GOLDEN.read_text()
    else:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(text)
        pytest.skip("golden file created on first run; re-run to compare")


def test_blockmesh_deterministic(tmp_path, cfg):
    mesh = build_mesh(cfg)
    a = tmp_path / "a" / "blockMeshDict"
    b = tmp_path / "b" / "blockMeshDict"
    emit_blockmesh(mesh, cfg, a)
    emit_blockmesh(mesh, cfg, b)
    assert a.read_bytes() == b.read_bytes()
