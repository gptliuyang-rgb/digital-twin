"""Parse official Wuji Hand 2.3 MJCF/URDF. Never invent joint names."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from interface.schema import REPO_ROOT, load_hand_spec, load_joint_map

DEFAULT_UPSTREAM = REPO_ROOT / "third_party" / "wuji-description"
HAND2 = Path("hand2/hand2_3/body")
HAND2_COMPAT = {
    "hand2_1": Path("hand2/hand2_1/body"),
    "hand2_2": Path("hand2/hand2_2/body"),
}


def official_mjcf(side: str, *, variant: str = "bare", root: Path | None = None) -> Path:
    name = {
        "bare": f"{side}.xml",
        "cover": f"{side}_with_cover.xml",
        "glove": f"{side}_with_glove.xml",
    }[variant]
    return (root or DEFAULT_UPSTREAM) / HAND2 / "mjcf" / name


def official_urdf(side: str, *, variant: str = "bare", root: Path | None = None) -> Path:
    name = {
        "bare": f"{side}.urdf",
        "cover": f"{side}_with_cover.urdf",
        "glove": f"{side}_with_glove.urdf",
    }[variant]
    return (root or DEFAULT_UPSTREAM) / HAND2 / "urdf" / name


def parse_mjcf_joints(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    joints = []
    for match in re.finditer(
        r'<joint name="([^"]+)"[^>]*range="([^"]+)"[^>]*actuatorfrcrange="([^"]+)"',
        text,
    ):
        lo, hi = (float(x) for x in match.group(2).split())
        fr = float(match.group(3).split()[1])
        joints.append({"name": match.group(1), "lower": lo, "upper": hi, "forcerange": fr})
    return joints


def parse_mjcf_actuators(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    acts = []
    for match in re.finditer(
        r'<position name="([^"]+)" joint="([^"]+)" kp="([^"]+)" kv="([^"]+)"',
        text,
    ):
        acts.append(
            {
                "actuator": match.group(1),
                "joint": match.group(2),
                "kp": float(match.group(3)),
                "kv": float(match.group(4)),
            }
        )
    return acts


def parse_sites(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    sites = []
    for match in re.finditer(r'<site name="([^"]+)" pos="([^"]+)"', text):
        xyz = [float(x) for x in match.group(2).split()]
        sites.append({"name": match.group(1), "pos": xyz})
    return sites


def parse_wrist_offset(path: Path, side: str = "r") -> dict:
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf'<body name="{side}_wrist" pos="([^"]+)" quat="([^"]+)"',
        text,
    )
    if not match:
        raise ValueError(f"missing {side}_wrist body in {path}")
    pos = [float(x) for x in match.group(1).split()]
    quat = [float(x) for x in match.group(2).split()]
    return {"pos_m": pos, "quat_wxyz": quat}


def parse_mount_mass(path: Path, side: str = "r") -> float:
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf'<body name="{side}_mount">\s*<inertial[^>]*mass="([^"]+)"',
        text,
    )
    if not match:
        raise ValueError(f"missing {side}_mount inertial in {path}")
    return float(match.group(1))


def urdf_mass_sum(path: Path) -> float:
    text = path.read_text(encoding="utf-8")
    return sum(float(x) for x in re.findall(r'<mass value="([^"]+)"', text))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _compat_joint_names(root: Path, rel: Path, side: str = "right") -> list[str] | None:
    mjcf = root / rel / "mjcf" / f"{side}.xml"
    if not mjcf.is_file():
        return None
    return [j["name"] for j in parse_mjcf_joints(mjcf)]


def ingest(root: Path | None = None) -> dict:
    root = root or DEFAULT_UPSTREAM
    spec = load_hand_spec()
    joint_map = load_joint_map()
    mjcf_r = official_mjcf("right", root=root)
    if not mjcf_r.is_file():
        raise FileNotFoundError(
            f"Official MJCF not found at {mjcf_r}. Run scripts/bootstrap_resources.sh"
        )
    joints = parse_mjcf_joints(mjcf_r)
    acts = parse_mjcf_actuators(mjcf_r)
    sites = parse_sites(mjcf_r)
    wrist = parse_wrist_offset(mjcf_r, "r")
    mount_mass = parse_mount_mass(mjcf_r, "r")
    by_joint = {j["name"]: j for j in joints}
    mismatches = []
    for entry in joint_map:
        jname = entry.mjcf_joint("r")
        if jname not in by_joint:
            mismatches.append(f"missing mjcf joint {jname}")
            continue
        lo, hi = spec.joint_limits_rad[entry.canonical]
        got = by_joint[jname]
        if abs(got["lower"] - lo) > 1e-3 or abs(got["upper"] - hi) > 1e-3:
            mismatches.append(
                f"limit mismatch {jname}: spec=({lo},{hi}) mjcf=({got['lower']},{got['upper']})"
            )
    act_order = [a["joint"] for a in acts]
    expected = [e.mjcf_joint("r") for e in joint_map]
    if act_order != expected:
        mismatches.append(f"actuator order {act_order} != {expected}")
    mass = urdf_mass_sum(official_urdf("right", root=root))
    if abs(mass - spec.skeleton_mass_kg) > 1e-4:
        mismatches.append(f"bare mass {mass} != spec skeleton {spec.skeleton_mass_kg}")
    cover_path = official_urdf("right", variant="cover", root=root)
    cover_mass = urdf_mass_sum(cover_path) if cover_path.is_file() else None
    expected_cover = float(spec.raw["sim_cover_mass_kg"]["value"])
    if cover_mass is not None and abs(cover_mass - expected_cover) > 1e-4:
        mismatches.append(f"cover mass {cover_mass} != spec {expected_cover}")
    expected_mount = float(spec.raw["mount_mass_kg"]["value"])
    if abs(mount_mass - expected_mount) > 1e-4:
        mismatches.append(f"mount mass {mount_mass} != spec {expected_mount}")

    pad_sites = [s for s in sites if s["name"].endswith("_tip") and "imu" not in s["name"]]
    if len(pad_sites) != 5:
        mismatches.append(f"expected 5 fingertip sites, got {len(pad_sites)}")

    compat = {}
    for name, rel in HAND2_COMPAT.items():
        names = _compat_joint_names(root, rel)
        if names is None:
            compat[name] = "missing"
            continue
        expected_names = [e.mjcf_joint("r") for e in joint_map]
        compat[name] = "ok" if names == expected_names else f"joint_mismatch {names}"
        if names != expected_names:
            mismatches.append(f"{name} joint names drifted vs 2.3")

    return {
        "mjcf": str(mjcf_r),
        "n_joints": len(joints),
        "n_actuators": len(acts),
        "sites": sites,
        "wrist_offset": wrist,
        "mount_mass_kg": mount_mass,
        "skeleton_mass_kg": mass,
        "cover_mass_kg": cover_mass,
        "sha256": file_sha256(mjcf_r),
        "compat": compat,
        "mismatches": mismatches,
        "ok": not mismatches,
    }


def main() -> None:
    report = ingest()
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
