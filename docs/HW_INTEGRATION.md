# Hardware integration — T800 + Wuji Hand 2.3

## Mechanical

| Side | Asset | Status |
|---|---|---|
| Hand mount STEP | `wuji-description/hand2/hand2_3/attachment/*-mount_hand2_3_step.STEP` | present |
| Adapter STEP | `.../wuji-hand2-description-{left,right}-adapter_hand2_3_step.STEP` | present |
| Adapter-flange STEP | `.../wuji-hand2-description-adapter-flange_hand2_3_step.STEP` | present (ISO 9409-1-50-4-M6) |
| Hand mount→wrist MJCF offset | `r_wrist` under `r_mount` at `[0.00300091572531, -1.6677e-05, -0.0285013256338]` m | filled |
| T800 wrist flange CAD | Native SDK URDF dummy sphere on `LINK_WRIST_END_*` | **missing as a real flange** |
| T800 ↔ Hand SE(3) | `assets/dexhand2/meta/mount_transform.yaml` | REQUIRED_INPUT |
| Wrist camera holes | 2.3 palm/wrist has camera mounting holes | camera not in this twin yet |
| Impact-separation adapter | Official gen-1 `Impact-Resistant-Adapter` is a design reference | design task |

Recommend an impact-separation variant for stacking collisions. Nylon/PETG print is acceptable for a prototype flange (same idea as the Unitree G1 STL adapter).

**Do not emit an identity weld for policy eval.**

## Electrical / network

Wuji Hand 2.3:

- Power: **11–13 V DC** (nominal 12 V). ≥ 200 W per hand (official adapter 12 V 20 A). Never reverse or apply 24 V.
- Hand-side connector: hybrid power/Ethernet (2 power + 5 signal). Included breakout (~152 mm) to **RJ45 + XT30**. The breakout is a static service cable — do not dynamically flex it.
- Comms: 100BASE-TX via the breakout RJ45, static IP, no DHCP
- Factory IP: left `192.168.1.110`, right `192.168.1.111`, data UDP `50001`, discovery UDP `50000`
- Network RTT claimed < 1 ms (not command-to-motion latency)
- Palm cooling fan: always on, not removable. Do not block the palm inlet or mount-side outlet.
- Firmware ≥ v3.2.0, SDK/CLI ≥ v2026.12.7

T800:

- Confirm an internal Ethernet port and a 12 V rail that can feed **two** 20 A hands, or add a switch + DC-DC.
- Two hands ⇒ two IPs on one subnet with the control PC / Orin.
- Hybrid connector means the next hardware rev can change pinout; `hand/backends/real_backend.py` must stay the only place that talks to the SDK.

## Software

- Real backend: `hand/backends/real_backend.py` (Wuji SDK `joint_command` / `joint_states` / `mit_params`)
- Control law: MIT `τ = kp(qd−q)+kd(dqd−dq)+τ_ff` in `hand/controller.py`
- MIT_V2: **set kp/kd before enable**. Power-on defaults are 0/0.
- Do not use joint current as contact force (official usage constraints)

## Mass that WBC must see

| Item | kg |
|---|---|
| Sim Bare (incl. mount 0.0621 + 5 pads) | 0.6874 |
| Sim Cover / Glove | 0.7832 |
| Product curb (pad+skin+harness+breakout+mount+flange) | 0.855 ± 5% |
| Two hands, curb | ~1.71 |
| Curb − Cover (harness/skin/fasteners, unknown CoM) | 0.0718 each |

Until `com_in_wrist_frame_m` is measured, do not train a load-aware SONIC tracker and claim it matches the robot.
