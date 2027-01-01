# PHASE 4–7 — scene, calibration, VLA glue, eval

## Phase 4

- Parameterised box + Euro pallet constants
- QR PNG generator; `simulate_scan` geometry gate + OpenCV/pyzbar decode
- Sensor calib YAML is REQUIRED_INPUT; delay + JPEG helpers exist
- Scan envelope heatmap not run (needs renderer)
- 2.3 wrist-camera holes exist mechanically; no camera calib yet

## Phase 5

- E1–E3 protocol written
- `fit_params.py` / `validate_sim.py` refuse uncalibrated specs

## Phase 6

- 6D/quat/RPY conversions with round-trip tests
- Heading-frame helper
- Temporal ensemble (SO(3) slerp on rot6d slices)
- Latency index into action chunks
- `data/build_modality.py` bound to `joint_order`

## Phase 7

- L0 flags a swapped finger channel
- L1 limit/coupling checks
- L2 blocked while uncalibrated
- Gain scan config `eval/configs/gain_scan.yaml` (3×3 on MJCF kp/kv scales)
- L3 reserved
