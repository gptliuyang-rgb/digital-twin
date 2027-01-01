"""Derive a Hand 2.3 MJCF with fingertip-pad spheres. Official files are never overwritten.

Official Bare/Cover MJCF collides `*_tip_sensor_frame` as a convex hull (group 2).
That hull turns the pad surface into planes/edges. This generator:

1. Disables those pad hulls (contype=0, conaffinity=0).
2. Fits 3 spheres to `*_tip_sensor_frame.STL` (same body frame as the site).
3. Pins the most distal sphere so the fingertip site sits on its surface.
4. Sets condim=4 (torsional friction) for box grasp.

Sphere radii are mesh geometry, not the live soft pad (`fingertip_geometry_radius_m`
stays REQUIRED_INPUT). Grasp success remains forbidden until E1/E2 (ADR-004).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from assets.dexhand2.build.ingest_official import DEFAULT_UPSTREAM, official_mjcf, parse_sites
from interface.schema import REPO_ROOT, load_hand_spec

DERIVED = REPO_ROOT / "assets" / "dexhand2" / "derived"
TIP_FINGERS = ["thumb", "index_finger", "middle_finger", "ring_finger", "pinky"]
N_SPHERES = 3
SITE_SURFACE_GATE_M = 0.002


def read_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data.startswith(b"version https://git-lfs.github.com"):
        raise FileNotFoundError(f"{path} is a Git LFS pointer; run git lfs pull in wuji-description")
    # Binary STL: 80-byte header + uint32 count + 50-byte triangles.
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if n > 0 and len(data) == 84 + 50 * n:
            verts = []
            off = 84
            for _ in range(n):
                for k in range(3):
                    base = off + 12 + k * 12
                    verts.append(np.frombuffer(data[base : base + 12], dtype=np.float32))
                off += 50
            return np.vstack(verts)
    text = data.decode("utf-8", errors="ignore")
    nums = []
    for line in text.splitlines():
        if "vertex" in line:
            nums.append([float(x) for x in line.split()[1:4]])
    if not nums:
        raise ValueError(f"no vertices in {path}")
    return np.asarray(nums, dtype=np.float64)


def fit_pad_spheres(vertices: np.ndarray, n_spheres: int = N_SPHERES) -> list[tuple[np.ndarray, float]]:
    """Place n spheres along the first PCA axis; radius = 70th-percentile radial size."""
    pts = np.asarray(vertices, dtype=np.float64)
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    axis = vt[0]
    proj = (pts - center) @ axis
    lo, hi = float(proj.min()), float(proj.max())
    spheres: list[tuple[np.ndarray, float]] = []
    for i in range(n_spheres):
        t = lo + (hi - lo) * (i + 0.5) / n_spheres
        c = center + t * axis
        radial = np.linalg.norm((pts - c) - np.outer((pts - c) @ axis, axis), axis=1)
        r = float(np.quantile(radial, 0.7))
        spheres.append((c, r))
    return spheres


def pin_distal_sphere_to_site(
    spheres: list[tuple[np.ndarray, float]], site: np.ndarray
) -> list[tuple[np.ndarray, float]]:
    """Move the most distal sphere so the site lies on its surface.

    Finger frames use −Z as the distal direction in the official MJCF.
    """
    idx = int(np.argmin([c[2] for c, _ in spheres]))
    radius = spheres[idx][1]
    outward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    center = np.asarray(site, dtype=np.float64) - outward * radius
    out = list(spheres)
    out[idx] = (center, radius)
    return out


def site_to_nearest_surface_m(site: np.ndarray, spheres: list[tuple[np.ndarray, float]]) -> float:
    dists = [abs(float(np.linalg.norm(site - c)) - r) for c, r in spheres]
    return float(min(dists))


def disable_pad_hull(mjcf_text: str, mesh_name: str) -> str:
    pattern = rf'(<geom type="mesh" rgba="[^"]*" mesh="{re.escape(mesh_name)}" group="2")(\s*/>)'
    new, n = re.subn(pattern, r'\1 contype="0" conaffinity="0"\2', mjcf_text, count=1)
    if n != 1:
        raise ValueError(f"failed to disable pad hull for mesh {mesh_name}")
    return new


def inject_spheres(mjcf_text: str, mesh_name: str, spheres: list[tuple[np.ndarray, float]]) -> str:
    geoms = []
    for i, (pos, radius) in enumerate(spheres):
        geoms.append(
            f'<geom name="{mesh_name}_pad_{i}" type="sphere" size="{radius:.6f}" '
            f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" group="2" condim="4" '
            f'rgba="0.2 0.8 0.4 0.4"/>'
        )
    block = "\n                  " + "\n                  ".join(geoms)
    pattern = rf'(<geom type="mesh" rgba="[^"]*" mesh="{re.escape(mesh_name)}" group="2"[^/]*/>)'
    repl = rf"\1{block}"
    new, n = re.subn(pattern, repl, mjcf_text, count=1)
    if n != 1:
        raise ValueError(f"failed to inject spheres for mesh {mesh_name}")
    return new


def generate(side: str = "right", root: Path | None = None) -> dict:
    root = root or DEFAULT_UPSTREAM
    spec = load_hand_spec()
    src = official_mjcf(side, root=root)
    text = src.read_text(encoding="utf-8")
    header = (
        f"<!-- GENERATED FROM {src.as_posix()} @ {spec.raw.get('upstream_tag')} — "
        "fingertip pad spheres, official hulls disabled. Do not edit. -->\n"
    )
    mesh_dir = root / "hand2/hand2_3/body/meshes" / side
    prefix = "r" if side == "right" else "l"
    sites = {s["name"]: np.asarray(s["pos"], dtype=np.float64) for s in parse_sites(src)}
    report: dict = {"side": side, "source": str(src), "fingers": {}, "gate_m": SITE_SURFACE_GATE_M}
    for finger in TIP_FINGERS:
        site_name = f"{prefix}_{finger}_tip"
        mesh_name = f"{prefix}_{finger}_tip_sensor_frame"
        stl = mesh_dir / f"{mesh_name}.STL"
        if not stl.is_file():
            raise FileNotFoundError(f"pad mesh missing: {stl}")
        if site_name not in sites:
            raise ValueError(f"missing site {site_name}")
        site = sites[site_name]
        spheres = pin_distal_sphere_to_site(fit_pad_spheres(read_stl_vertices(stl)), site)
        dist = site_to_nearest_surface_m(site, spheres)
        report["fingers"][finger] = {
            "site": site.tolist(),
            "stl": str(stl),
            "spheres": [{"pos": c.tolist(), "radius_m": r} for c, r in spheres],
            "site_to_nearest_surface_m": dist,
            "gate_ok": dist < SITE_SURFACE_GATE_M,
        }
        text = disable_pad_hull(text, mesh_name)
        text = inject_spheres(text, mesh_name, spheres)
    report["all_gates_ok"] = all(f["gate_ok"] for f in report["fingers"].values())
    DERIVED.mkdir(parents=True, exist_ok=True)
    out = DERIVED / f"{side}_with_pad_spheres.xml"
    text = re.sub(r'meshdir="[^"]+"', f'meshdir="{mesh_dir.as_posix()}"', text)
    out.write_text(header + text, encoding="utf-8")
    report["output"] = str(out)
    (DERIVED / f"{side}_with_pad_spheres.report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", default="right", choices=["left", "right"])
    args = parser.parse_args()
    report = generate(args.side)
    print(json.dumps({k: report[k] for k in ("output", "all_gates_ok", "fingers")}, indent=2))
    if not report["all_gates_ok"]:
        raise SystemExit("pad site-to-surface gate failed (need < 2 mm)")


if __name__ == "__main__":
    main()
