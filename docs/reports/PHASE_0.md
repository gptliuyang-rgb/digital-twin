# PHASE 0 — spec intake and contracts (2027-01-01)

## Done

- Frozen `interface/command_schema_v1.yaml` (75-D command, 6D Zhou, heading frame)
- Frozen `interface/frames.yaml` (T800 `LINK_WRIST_END_*` as SONIC wrist; Hand 2.3 root `{l,r}_mount`)
- `assets/dexhand2/meta/dexhand2_spec.yaml` retargeted to official **Hand 2.3** (`hand2/hand2_3`, tag v2026.12.21)
- Remaining calibration / mount / CoM fields are still `REQUIRED_INPUT`
- `joint_name_map.yaml` (doc / MJCF joint / MJCF actuator / SDK label / index) — joint names unchanged vs 2.1/2.2
- `interface/schema.py` with `SpecIncompleteError`, flatten/unflatten, import-time topology checks
- `docs/SPEC_INTAKE.md`

## Tests

See `make test`. `validate_repo_spec()` raises `SpecIncompleteError` listing open fields (expected).

## Open

P0 list is in SPEC_INTAKE.md. Nothing was invented. Newly filled from official 2.3 docs (not P0 unknowns): curb 0.855 kg, Bare 0.6874 kg, Cover 0.7832 kg, no-load joint speeds, MIT_V2 power-on kp=kd=0, hybrid connector.

## Human input needed (P0)

Friction, stiffness, hardware torque, hardware kp/kd, command-to-motion latency, wrist CoM, T800 flange SE(3), safety rate limits, live pad radius, tactile-or-not on the actual unit.
