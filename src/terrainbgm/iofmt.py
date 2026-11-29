"""Chunked, numpy-based FoamFile text I/O (SPEC 6).

Writes OpenFOAM v2606-format ASCII files deterministically (same input ->
byte-identical output).  Lists are formatted in chunks with vectorized
numpy string operations so large meshes stay fast.  Also provides a small
parser used by the tests and by `check`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FOAM_VERSION = "v2606"
WRITE_PRECISION = 12  # significant digits (SPEC 6: writePrecision 10-12)

_BANNER = """/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  {ver:<10}                             |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
"""

_FOOTER = (
    "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n"
)
FOOTER = _FOOTER  # public alias


def foam_header(class_name: str, object_name: str, location: str = '"constant/polyMesh"') -> str:
    return (
        _BANNER.format(ver=FOAM_VERSION)
        + "FoamFile\n{\n"
        + "    version     2.0;\n"
        + "    format      ascii;\n"
        + f"    class       {class_name};\n"
        + f"    location    {location};\n"
        + f"    object      {object_name};\n"
        + "}\n"
    )


# ---------------------------------------------------------------------------
# chunked numpy formatting
# ---------------------------------------------------------------------------

_FLOAT_FMT = f"%.{WRITE_PRECISION}g"
_CHUNK = 131072


def format_point_lines(pts: np.ndarray) -> str:
    """'(x y z)' lines for an (N, 3) array, chunked."""
    out: list[str] = []
    for s in range(0, pts.shape[0], _CHUNK):
        c = pts[s : s + _CHUNK]
        xs = np.char.mod(_FLOAT_FMT, c[:, 0])
        ys = np.char.mod(_FLOAT_FMT, c[:, 1])
        zs = np.char.mod(_FLOAT_FMT, c[:, 2])
        lines = np.char.add(
            np.char.add(np.char.add(np.char.add("(", xs), " "), np.char.add(np.char.add(ys, " "), zs)),
            ")",
        )
        out.append("\n".join(lines.tolist()))
    return "\n".join(out)


def format_face_lines(faces: np.ndarray) -> str:
    """'N(v0 v1 ...)' lines for an (F, K) int array, chunked."""
    out: list[str] = []
    for s in range(0, faces.shape[0], _CHUNK):
        f = faces[s : s + _CHUNK]
        k = f.shape[1]
        cols = [np.char.mod("%d", f[:, i]) for i in range(k)]
        acc = np.char.add(np.char.mod("%d", np.full(f.shape[0], k, dtype=np.int64)), "(")
        for i, col in enumerate(cols):
            if i:
                acc = np.char.add(acc, " ")
            acc = np.char.add(acc, col)
        acc = np.char.add(acc, ")")
        out.append("\n".join(acc.tolist()))
    return "\n".join(out)


def format_label_lines(labels: np.ndarray) -> str:
    """One integer per line for an (N,) int array, chunked."""
    out: list[str] = []
    for s in range(0, labels.shape[0], _CHUNK):
        out.append("\n".join(np.char.mod("%d", labels[s : s + _CHUNK]).tolist()))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------


def _write(path: Path, class_name: str, object_name: str, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="\n") as fh:
        fh.write(foam_header(class_name, object_name))
        fh.write(body)
        fh.write(_FOOTER)


def write_points(path: Path, pts: np.ndarray) -> None:
    body = f"{pts.shape[0]}\n(\n{format_point_lines(pts)}\n)\n"
    _write(path, "pointField", "points", body)


def write_faces(path: Path, faces: np.ndarray) -> None:
    body = f"{faces.shape[0]}\n(\n{format_face_lines(faces)}\n)\n"
    _write(path, "faceList", "faces", body)


def write_labels(path: Path, object_name: str, labels: np.ndarray) -> None:
    body = f"{labels.shape[0]}\n(\n{format_label_lines(labels)}\n)\n"
    _write(path, "labelList", object_name, body)


def write_boundary(path: Path, patches: list[tuple[str, str, int, int]]) -> None:
    """patches: (name, type, nFaces, startFace) in emission order."""
    lines = [f"{len(patches)}", "("]
    for name, ptype, nfaces, start in patches:
        lines.append(f"    {name}")
        lines.append("    {")
        lines.append(f"        type            {ptype};")
        lines.append(f"        nFaces          {nfaces};")
        lines.append(f"        startFace       {start};")
        lines.append("    }")
    lines.append(")")
    body = "\n".join(lines) + "\n"
    _write(path, "polyBoundaryMesh", "boundary", body)


# ---------------------------------------------------------------------------
# parser (tests / check)
# ---------------------------------------------------------------------------


def read_foam_body(path: Path) -> tuple[str, str, str]:
    """Return (class, object, body-text-after-FoamFile-dict)."""
    text = Path(path).read_text()
    i = text.find("FoamFile")
    if i < 0:
        raise ValueError(f"{path}: no FoamFile header")
    j = text.find("}", i)
    header = text[i : j + 1]
    body = text[j + 1 :]

    def field(name: str) -> str:
        k = header.find(name)
        if k < 0:
            raise ValueError(f"{path}: no '{name}' in FoamFile header")
        rest = header[k + len(name) :].lstrip()
        end = rest.find(";")
        return rest[:end].strip()

    return field("class"), field("object"), body


def parse_counted_list(body: str) -> tuple[int, list[str]]:
    """Parse '<N>\\n(\\n<lines>\\n)' -> (N, lines)."""
    lines = [ln for ln in body.splitlines() if ln.strip() != ""]
    if not lines:
        raise ValueError("empty list body")
    n = int(lines[0].strip())
    if lines[1].strip() != "(":
        raise ValueError(f"expected '(' line, got {lines[1]!r}")
    items = [ln.strip() for ln in lines[2 : 2 + n]]
    if len(items) != n:
        raise ValueError(f"declared {n} items, found {len(items)}")
    return n, items


def read_points(path: Path) -> np.ndarray:
    _, _, body = read_foam_body(path)
    n, items = parse_counted_list(body)
    arr = np.empty((n, 3), dtype=np.float64)
    for i, ln in enumerate(items):
        parts = ln.strip("() \t").split()
        arr[i] = (float(parts[0]), float(parts[1]), float(parts[2]))
    return arr


def read_faces(path: Path) -> np.ndarray:
    _, _, body = read_foam_body(path)
    n, items = parse_counted_list(body)
    rows = []
    for ln in items:
        s = ln.strip()
        assert s.endswith(")") and "(" in s
        k = int(s[: s.find("(")])
        vals = [int(t) for t in s[s.find("(") + 1 : -1].split()]
        assert len(vals) == k
        rows.append(vals)
    return np.array(rows, dtype=np.int64)


def read_labels(path: Path) -> np.ndarray:
    _, _, body = read_foam_body(path)
    n, items = parse_counted_list(body)
    return np.array([int(t) for t in items], dtype=np.int64)


def read_boundary(path: Path) -> list[dict[str, object]]:
    """Parse the boundary file: name { type ..; nFaces ..; startFace ..; } blocks."""
    _, _, body = read_foam_body(path)
    patches: list[dict[str, object]] = []
    pending_name: str | None = None
    cur: dict[str, object] | None = None
    for raw in body.splitlines():
        ln = raw.strip()
        if not ln or ln in ("(", ")") or ln.isdigit():
            continue
        if ln == "{":
            if pending_name is None:
                raise ValueError(f"{path}: '{{' without a patch name")
            cur = {"name": pending_name}
            pending_name = None
        elif ln == "}":
            if cur is not None:
                patches.append(cur)
            cur = None
        elif cur is not None and ";" in ln:
            key, val = ln.rstrip(";").split(None, 1)
            cur[key.strip()] = val.strip()
        elif cur is None:
            pending_name = ln
    if not patches:
        raise ValueError(f"{path}: no boundary patches parsed")
    return patches
