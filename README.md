# digital-twin

Simulation-side digital twin for **EngineAI T800 + Wuji Hand 2.3 (DexHand2)** industrial tasks: dual-arm box carry, stacking, and handheld QR scan.

This repository is the **P1 digital-twin layer**: frozen command contracts, official-asset ingest, a sim/real shared hand controller, and L0–L2 eval harnesses. It does **not** train SONIC or a VLA, and it does **not** report grasp success until contact parameters are measured.

Policy client code under `runtime/` and `vla/client/` does not import MuJoCo or Isaac. Only `sim/*_backend` / `hand/backends/mujoco_backend.py` talk to a simulator.

## Layout

```
interface/     command_schema_v1.yaml, frames.yaml, schema.py
assets/        dexhand2 spec + official ingest; T800 joint table
hand/          controller, coupling, primitives, backends, calibration
runtime/       safety filter, temporal ensemble, latency compensation
vla/           adapters + policy client (no sim imports)
sim/           payload, QR scanner, sensor delay/JPEG
eval/          L0–L2 harnesses
docs/          SPEC_INTAKE, DECISIONS, HW_INTEGRATION, RUNBOOK
```

## Quick start

```bash
python3 -m pip install -e ".[dev]"
./scripts/bootstrap_resources.sh
make test
make ingest-official
make build-assets
make check-drift
```

`make check-spec` is **supposed to fail** until the P0 `REQUIRED_INPUT` fields in `docs/SPEC_INTAKE.md` are filled. That is intentional.

## Facts already taken from official sources

Wuji Hand 2.3 Beta (wuji-description **v2026.12.21**): 20 independent revolute DoF, no coupling, product curb **0.855 kg ± 5%** (pad+skin+harness+breakout+mount+flange), sim Bare **0.6874 kg** / Cover **0.7832 kg**, mount **0.0621 kg**, root `{l,r}_mount`, MIT_V2 @ 1 kHz (kp=kd=0 until set), 11–13 V, hybrid power/Ethernet with RJ45/XT30 breakout. Official MJCF kp/kv are **not** a Hand 2 sys-id. Official pad collision is a convex hull of `*_tip_sensor_frame`; `make build-assets` replaces those hulls with 3 spheres.

T800 Native SDK URDF: 25 revolute DoF, wrists are dummy `LINK_WRIST_END_*` frames on elbow yaw. T800 Pro is different (wrist pitch/roll + built-in hands).

Hand 2.1 / 2.2 remain in the upstream tree as joint-identity compat checks. `hand2_beta1` was deleted 2026-10-12.

## Next human inputs

See `docs/SPEC_INTAKE.md`. The blockers for an honest twin are pad–cardboard friction, pad stiffness, hardware torque/gains, command-to-motion latency, wrist CoM, and the T800 flange SE(3).
