"""blockMeshDict debug emitter (SPEC 6, `--emit blockmesh`).

Emits the flat-terrain O-grid as a blockMeshDict: 4 core quadrant blocks plus
one wedge block per (ring, sector), all with the same z subdivision.  Debug
mode only — the primary output is the direct polyMesh (polywriter.py); the
golden-file test (SPEC 8, test 7) pins this output byte-for-byte.
"""

from __future__ import annotations

import math
from pathlib import Path

from .config import Config
from .lattice import MeshData, build_plan_lattice


def emit_blockmesh(mesh: MeshData, cfg: Config, path: str | Path) -> dict[str, int]:
    """Write a blockMeshDict for the mesh; returns block counts.

    Straight-z columns (M2): block bottom/top vertices sit at the per-node
    interface heights B_0(n) and B_K(n).
    """
    plan = build_plan_lattice(cfg)
    cx, cy = cfg.center
    h = cfg.core_half
    n_rays = cfg.n_rays
    n_z = cfg.n_z
    z_bot = mesh.z_interfaces[0]  # (P,) per plan node
    z_top = mesh.z_interfaces[-1]
    z_thick = cfg.z_thicknesses
    gz = z_thick[-1] / z_thick[0]

    # plan node lookup by exact (x, y) key
    plan_id: dict[tuple[float, float], int] = {}
    for i, p in enumerate(plan.points2d):
        plan_id[(float(p[0]), float(p[1]))] = i

    # vertices: exact-key dedup, deterministic registration order
    key_to_id: dict[tuple[float, float, float], int] = {}
    verts: list[tuple[float, float, float]] = []

    def vid(x: float, y: float, z: float) -> int:
        key = (x, y, z)
        i = key_to_id.get(key)
        if i is None:
            i = len(verts)
            key_to_id[key] = i
            verts.append(key)
        return i

    def vid_node(pid: int, level: int) -> int:
        p = plan.points2d[pid]
        return vid(float(p[0]), float(p[1]), float(mesh.z_interfaces[level, pid]))

    block_lines: list[str] = []
    boundary_faces: dict[str, list[tuple[int, int, int, int]]] = {
        "ground": [],
        "atmosphere": [],
        "sky": [],
    }

    def add_block(c00, c10, c11, c01, ncells, grading, atmos: bool) -> None:
        """Hex block over plan corner ids c00,c10,c11,c01 (CCW)."""
        b = [vid_node(c00, 0), vid_node(c10, 0), vid_node(c11, 0), vid_node(c01, 0)]
        t = [vid_node(c00, n_z), vid_node(c10, n_z), vid_node(c11, n_z), vid_node(c01, n_z)]
        vids = b + t
        v = " ".join(str(i) for i in vids)
        g = " ".join(f"{x:.12g}" for x in grading)
        block_lines.append(
            f"    hex ({v}) ({ncells[0]} {ncells[1]} {ncells[2]}) simpleGrading ({g})"
        )
        # boundary faces in blockMeshDict: 4 global vertex ids, outward order
        boundary_faces["ground"].append((b[0], b[3], b[2], b[1]))  # bottom, -z
        boundary_faces["sky"].append((t[0], t[1], t[2], t[3]))  # top, +z
        if atmos:
            boundary_faces["atmosphere"].append((vids[1], vids[2], vids[6], vids[5]))  # xi=1

    # ---- core: 4 quadrant blocks (split at the center lines) -----------------
    nx0 = cfg.core_nx - cfg.core_nx // 2  # left half cell count
    nx1 = cfg.core_nx // 2
    ny0 = cfg.core_ny - cfg.core_ny // 2
    ny1 = cfg.core_ny // 2
    if cfg.core_nx % 2 == 0:
        xm = float(plan.x_nodes[cfg.core_nx // 2])
    else:
        xm = cx
    if cfg.core_ny % 2 == 0:
        ym = float(plan.y_nodes[cfg.core_ny // 2])
    else:
        ym = cy

    def pid_of(x: float, y: float) -> int:
        return plan_id[(x, y)]

    gx_out, gx_in = cfg.core_grade_x, 1.0 / cfg.core_grade_x
    gy_out, gy_in = cfg.core_grade_y, 1.0 / cfg.core_grade_y
    quadrants = [
        ((cx - h, cy - h), (xm, cy - h), (xm, ym), (cx - h, ym), (nx0, ny0, n_z), (gx_in, gy_in, gz)),
        ((xm, cy - h), (cx + h, cy - h), (cx + h, ym), (xm, ym), (nx1, ny0, n_z), (gx_out, gy_in, gz)),
        ((cx - h, ym), (xm, ym), (xm, cy + h), (cx - h, cy + h), (nx0, ny1, n_z), (gx_in, gy_out, gz)),
        ((xm, ym), (cx + h, ym), (cx + h, cy + h), (xm, cy + h), (nx1, ny1, n_z), (gx_out, gy_out, gz)),
    ]
    for q in quadrants:
        add_block(
            pid_of(*q[0]), pid_of(*q[1]), pid_of(*q[2]), pid_of(*q[3]), q[4], q[5], atmos=False
        )

    # ---- annulus: one wedge block per (ring, sector) --------------------------
    n_rings = cfg.n_rings
    for k in range(1, n_rings + 1):
        r_in = math.sqrt(2.0) * h if k == 1 else float(cfg.rings[k - 2])
        r_out = float(cfg.rings[k - 1])
        grad_r = r_out / r_in
        for s in range(cfg.n_sectors):
            l0 = s * cfg.n_azim
            l1 = (l0 + cfg.n_azim) % n_rays
            add_block(
                int(plan.bnd[k - 1][l0]),
                int(plan.bnd[k][l0]),
                int(plan.bnd[k][l1]),
                int(plan.bnd[k - 1][l1]),
                (cfg.n_radial_k[k - 1], cfg.n_azim, n_z),
                (grad_r, 1.0, gz),
                atmos=(k == n_rings),
            )

    # ---- assemble file -------------------------------------------------------
    lines: list[str] = []
    lines.append("/*--------------------------------*- C++ -*----------------------------------*\\")
    lines.append("| =========                 |                                                 |")
    lines.append("| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |")
    lines.append("|  \\\\    /   O peration     | Version:  v2606                                 |")
    lines.append("|   \\\\  /    A nd           | Website:  www.openfoam.com                      |")
    lines.append("|    \\\\/     M anipulation  |                                                 |")
    lines.append("\\*---------------------------------------------------------------------------*/")
    lines.append("FoamFile")
    lines.append("{")
    lines.append("    version     2.0;")
    lines.append("    format      ascii;")
    lines.append("    class       dictionary;")
    lines.append("    object      blockMeshDict;")
    lines.append("}")
    lines.append("")
    lines.append("convertToMeters 1;")
    lines.append("")
    lines.append("vertices")
    lines.append("(")
    for v in verts:
        lines.append(f"    ({v[0]:.12g} {v[1]:.12g} {v[2]:.12g})")
    lines.append(");")
    lines.append("")
    lines.append("blocks")
    lines.append("(")
    lines.extend(block_lines)
    lines.append(");")
    lines.append("")
    lines.append("edges")
    lines.append("(")
    lines.append(");")
    lines.append("")
    lines.append("boundary")
    lines.append("(")
    patch_types = {"ground": "wall", "atmosphere": "patch", "sky": "patch"}
    for name in ("ground", "atmosphere", "sky"):
        lines.append(f"    {name}")
        lines.append("    {")
        lines.append(f"        type            {patch_types[name]};")
        lines.append("        faces")
        lines.append("        (")
        for f in boundary_faces[name]:
            lines.append(f"            ({f[0]} {f[1]} {f[2]} {f[3]})")
        lines.append("        );")
        lines.append("    }")
    lines.append(");")
    lines.append("")
    lines.append("mergePatchPairs")
    lines.append("(")
    lines.append(");")
    lines.append("")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n") as fh:
        fh.write("\n".join(lines))
    return {
        "vertices": len(verts),
        "blocks": len(block_lines),
        "ground_faces": len(boundary_faces["ground"]),
        "atmosphere_faces": len(boundary_faces["atmosphere"]),
        "sky_faces": len(boundary_faces["sky"]),
    }
