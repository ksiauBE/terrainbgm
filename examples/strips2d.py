#!/usr/bin/env python3
"""2-D street-strip core mesh -> VTK (quick ParaView check, no terrain/z).

    .venv/bin/python examples/strips2d.py examples/terrain_1km_streets.yaml \
        --out /tmp/strips2d.vtk [--cell 8] [--strip-width 8] [--streets examples/streets_charleroi_simple.geojson]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from terrainbgm.config import load_config  # noqa: E402
from terrainbgm.strips import mesh_core_strips  # noqa: E402
from terrainbgm.streets import load_street_polylines, simplify_extreme_points  # noqa: E402
from plan2d import write_vtk_polys  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cell", type=float, default=8.0)
    ap.add_argument("--strip-width", type=float, default=8.0)
    ap.add_argument("--streets", type=Path, help="default: config streets_file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    sf = args.streets or Path(cfg.streets_file)
    polys = load_street_polylines(sf)
    segs_all = simplify_extreme_points(polys)  # extreme points only
    segs = [(np.array(a), np.array(b)) for a, b in segs_all]
    q4 = cfg.n_rays // 4
    pts, quads = mesh_core_strips(
        cfg.center, cfg.core_half, cfg.core_angle_deg, q4, segs,
        cell=args.cell, strip_width=args.strip_width,
    )
    write_vtk_polys(pts, quads, args.out)
    print(f"wrote {args.out}: {len(quads)} quads, {len(pts)} points "
          f"(core {2*cfg.core_half:.0f} m square, rotated {cfg.core_angle_deg:.2f} deg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
