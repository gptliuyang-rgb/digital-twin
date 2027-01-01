# DexHand2 / Wuji Hand 2 parameter intake

This file is the human-facing list of every `REQUIRED_INPUT` in the frozen
contracts. Official product docs and `wuji-description` **v2026.12.21**
(`hand2/hand2_3`) already answered topology, curb/sim masses, communication,
no-load joint speeds, and joint limits.
**Do not invent the remaining numbers.**

Priority:

- **P0** — blocks a correct digital twin (dynamics, contact, command timing, mount).
- **P1** — blocks contact calibration / sim2real claims.
- **P2** — can wait until L3 vision or real backend bring-up.

## P0

| Field | Why it blocks | How to get it | Worst-case substitute if you cannot get it |
|---|---|---|---|
| `friction_vs_cardboard_static/dynamic` | Grasp success is a friction problem. Official soft body / skin is not a frozen production spec. | E1 incline test (`hand/calibration/PROTOCOL.md`) | Do **not** publish a success rate. Run the 3×3 μ/stiffness scan and report range only. |
| `normal_stiffness_n_per_m` | Sets MuJoCo `solref`/`solimp` and Isaac material. Official pad collision is a convex hull; wrong stiffness makes sphere pads still wrong. | E2 compression test | Same 3×3 scan. Label results "uncalibrated". |
| `motor_max_torque_nm` (hardware) | Specs: per-joint output limits are configurable; factory defaults must be read back from the device. MJCF `forcerange` is sim-only. | E3 grasp-limit test / ask Wuji FAE | Use MJCF `sim_actuator_forcerange_nm` **only** inside sim, never as a payload rating. |
| `hardware_kp` / `hardware_kd` | Official MJCF kp/kv are not Hand 2 sys-id. 2.3 MIT_V2 powers on with kp=kd=0. | Step / chirp identification, or FAE | Gain scan 3×3 (`eval/configs/gain_scan.yaml`). Report range. Do not copy MJCF kp/kv or a 2.2 factory 5.0/0.1 onto `hardware_kp`. |
| `command_latency_ms` | Finger ring is 1 kHz; unmodelled delay wrecks grasp timing. Specs "< 1 ms" is **network RTT**, not motion latency. | Scope / SDK timestamp vs motion | Ring-buffer sweep 5–40 ms; do not pick one value. |
| `com_in_wrist_frame_m` | Curb 0.855 kg vs Bare URDF 0.6874 kg vs Cover URDF 0.7832 kg. Missing ~0.072 kg (harness/skin/fasteners) has unknown CoM. | Hang the physical hand from the wrist flange, measure. | Use Cover URDF CoM and **do not** attach the 0.0718 kg delta. Do not train SONIC until measured. |
| `t800_wrist_to_hand_mount.{pos,quat}` | SONIC tracks `LINK_WRIST_END_*` (T800) or `LINK_WRIST_ROLL_*` (T800 Pro). A constant SE(3) bias here is a constant VLA error. Official adapter-flange STEP exists; T800 flange CAD does not. | Assemble Hand 2.3 adapter-flange STEP against T800 wrist flange CAD | Identity transform **only** for kinematic bring-up; forbidden for policy eval. |
| `controller_safety.max_delta_q_rad` / `velocity_limit_rad_s` | Safety filter is shared sim/real. Datasheet no-load speeds are **not** this limit. | From firmware / SDK effort+rate limits, then 50% margin | Soft-clip to `joint_limits_rad` only; log that rate limits are unset. |
| `fingertip_geometry_radius_m` | Live pad radius. Derived spheres are mesh geometry of `*_tip_sensor_frame.STL`. | Caliper the pad / E2 | Keep the STL-fitted mesh radius as geometry-only. Do not copy it into this field. |
| `hardware_has_tactile` | 2.3 overview is a non-tactile prototype; sim still has `tip_sensor_frame` links. Wrong assumption changes the observation spec. | Ask FAE / look at the unit | Assume non-tactile (`has_tactile: false`) until contradicted. |

P0 count in the table: 10 line-items (friction is one physical experiment producing two coefficients).

## P1

| Field | Why | How |
|---|---|---|
| `fingertip_material` | Documents which pad was on the unit during E1/E2 | Read the batch card |
| `soft_body_batch_id` / `skin_batch_id` / `skin_present` / `firmware_version` | Beta pads change; calibration is batch-bound. Firmware min for 2.3 is v3.2.0. | Photograph + SDK `info.firmware_version` |
| `gear_ratio` | Direct-drive ⇒ likely 1, but do not assume load curves | FAE. Do not fill 1.0 yourself. |
| `nid` vs `sdk_index` | State frames are variable-length and keyed by `nid` | Dump one `joint_states` frame on hardware |
| `tcp_frame` / `gun_tcp_frame` offsets | Grasp and scan poses | CAD of scanner + grasp definition |

## P2

| Field | Why | How |
|---|---|---|
| `image_latency_ms` | L3 VLA closed loop | Instrument camera pipeline |
| Camera `calib_real.yaml` | Visual sim2real | Kalibr / manufacturer |
| `human_to_hand_scale` | Retargeting | Official `wuji-retargeting` default, then measure |
| T800 vs T800 Pro | T800 URDF has **no wrist pitch/roll** (25 revolute DoF). T800 Pro has wrist + built-in 7DoF hands we will replace. | Team decision. Record in `docs/DECISIONS.md`. |
| Wrist camera extrinsics | 2.3 adds wrist-camera mounting holes; we still have no calibrated camera. | Calibrate after the camera is fitted |

## Already answered (do not re-ask)

| Item | Value | Source |
|---|---|---|
| Default sim revision | Hand 2.3 (`hand2/hand2_3`), tag v2026.12.21 | wuji-description README / release 2026-12-21 |
| Fingers / active DoF / total DoF | 5 / 20 / 20 | Specs |
| Coupling | none, C = I | Specs + MJCF (no mimic/tendon) |
| Product curb mass | 0.855 kg ± 5% (pad+skin+harness+breakout+mount+flange) | Specs |
| Sim Bare mass | 0.6874 kg (27 inertial tags, includes 0.0621 kg mount + 5 pads) | `hand2_3/body/urdf/right.urdf` |
| Sim Cover / Glove mass | 0.7832 kg (+0.0958 kg, 21 rigid pad links) | load-model table + URDF |
| Control | MIT_V2 default (kp=kd=0 until set), 1000 Hz × 20, FOC, 11–13 V, hybrid connector + RJ45/XT30 breakout | Specs |
| Backdrivable | true | Specs |
| No-load joint speeds | thumb 15/17.5/28/45; others mcp_flex 15, mcp_abd 9.5, pip 38, dip 35 rad/s @ 12 V | Specs |
| Joint limits | MJCF `range=` | `hand2_3/body/mjcf/right.xml` |
| Joint order | THJ/FFJ/MFJ/RFJ/LFJ 0–3 ≡ sdk 0–19 | MJCF actuators + SDK `JointHandle.index` |
| Tactile on 2.3 overview | not provided (non-tactile prototype) | About page |
| Factory IP | L 192.168.1.110 / R 192.168.1.111 :50001 (discovery :50000) | Specs |
| Network RTT | < 1 ms | Specs (not `command_latency_ms`) |
| Sim kp/kv / forcerange | filled, **not Hand 2 sys-id** | Official MJCF |
| Fingertip sites (2.3) | thumb ≈ (0, −0.00144, −0.02927) m; others z ≈ −0.02585 m in distal frame | Official MJCF |
| Hand-side mount→wrist | pos `[0.00300091572531, −1.6677e-05, −0.0285013256338]` m | 2.3 Bare MJCF |
| T800 wrist links | `LINK_WRIST_END_L/R` | engineai `config/t800/model/default.yaml` |
| Firmware / SDK floor | firmware ≥ v3.2.0, SDK/CLI ≥ v2026.12.7 | About page |

## Official gaps this repo must close (not missing parameters — missing *models*)

1. Fingertip pad collision is a **convex hull** of `*_tip_sensor_frame` (`make build-assets` replaces with 3 spheres, condim=4).
2. Drive gains in MJCF/USD are not a Hand 2.3 sys-id. MIT_V2 hardware starts at kp=kd=0.
3. Soft body / skin not a frozen production spec; Cover variant is rigid bodies, not deformable.
4. Curb 0.855 kg vs Cover URDF 0.7832 kg: harness/skin/fasteners missing from sim CoM.
5. External interface is now a hybrid power/Ethernet connector + breakout. Keep the backend swappable.
6. T800 wrist flange ↔ Hand 2.3 `{l,r}_mount` SE(3) is a mechanical design task. Adapter-flange STEP **is** in `hand2/hand2_3/attachment/`.
