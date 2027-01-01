# PHASE 2 — whole-robot assembly

## Done

- `assets/engineai/meta/t800_joints.yaml` from Native SDK URDF (25 revolute)
- `assets/dexhand2/meta/mount_transform.yaml` with official 2.3 mount→wrist offset
- Official adapter-flange STEP path recorded (`hand2/hand2_3/attachment/`)
- `assets/combined/assemble.py` **exits** until T800 flange SE(3) is filled
- `sim/payload.py` mass/CoM API for later SONIC load randomization
- `docs/HW_INTEGRATION.md` updated for hybrid power/Ethernet + 11–13 V

## Blocked

Cannot weld a combined MJCF/USD that pretends the flange transform is known.
T800 has no wrist pitch/roll in this URDF — see ADR-001.
Identity weld is forbidden for policy eval.
