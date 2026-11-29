#!/usr/bin/env python3
"""Export the 2-D plan mesh (core region only) as a legacy VTK for quick
ParaView inspection — no terrain sampling, no z ladder, seconds not minutes.

Applies the same plan shaping as `gen` (plan_smooth organic transition,
street_snap street-seeded strips) and writes the core cells as VTK polygons
at z=0, plus optionally the street lines for overlay.

    .venv/bin/python examples/plan2d.py examples/terrain_1km_streets.yaml \
        --out /tmp/plan2d.vtk [--streets examples/streets_charleroi_simple.vtk]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from terrainbgm.config import load_config  # noqa: E402
from terrainbgm.lattice import build_plan_lattice  # noqa: E402
from terrainbgm.smooth import smooth_plan_to_streets, smooth_plan_xy  # noqa: E402
from terrainbgm.streets import street_segments_array  # noqa: E402


def write_vtk_polys(points2d: np.ndarray, cells: np.ndarray, path: Path, z: float = 0.0) -> None:
    n = points2d.shape[0]
    out = [
        "# vtk DataFile Version 3.0",
        "terrainbgm 2D plan mesh (core region)",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n} float",
    ]
    out += [f"{x:.3f} {y:.3f} {z:.3f}" for x, y in points2d]
    out.append(f"POLYGONS {len(cells)} {len(cells) * 5}")
    out += ["4 " + " ".join(str(int(v)) for v in c) for c in cells]
    path.write_text("\n".join(out) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all", action="store_true", help="export all plan cells, not just core")
    args = ap.parse_args()

    cfg = load_config(args.config)
    plan = build_plan_lattice(cfg)
    if cfg.mesh.plan_smooth > 0:
        plan = smooth_plan_xy(plan, cfg.mesh.plan_smooth, cfg.mesh.plan_omega)
        print(f"plan smoothed: {cfg.mesh.plan_smooth} passes")
    if cfg.mesh.street_snap > 0.0:
        p1, p2 = street_segments_array(cfg.streets_file)
        plan = smooth_plan_to_streets(
            plan, p1, p2, cfg.mesh.street_snap, cfg.mesh.plan_smooth or 6, cfg.mesh.plan_omega
        )
        print(f"street snap: capture={cfg.mesh.street_snap} m on {cfg.streets_file}")
    cells = plan.cells if args.all else plan.cells[plan.cell_region == 0]
    used = np.unique(cells)
    remap = -np.ones(plan.n_plan_points, dtype=np.int64)
    remap[used] = np.arange(len(used))
    write_vtk_polys(plan.points2d[used], remap[cells], args.out)
    print(f"wrote {args.out}: {len(cells)} quads, {len(used)} points (core region)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
