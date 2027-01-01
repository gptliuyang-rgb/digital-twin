# PHASE 1 — official asset ingest (Hand 2.3)

## Done

- `assets/dexhand2/build/ingest_official.py` checks MJCF joint order, limits, Bare/Cover mass, mount mass vs spec; 2.1/2.2 joint-name identity
- `assets/dexhand2/build/gen_derived.py` disables official `*_tip_sensor_frame` hulls and injects 3 mesh-fit spheres (`condim=4`), distal sphere pinned so the fingertip site is on the surface (gate 2 mm)
- Identity `hand/coupling.py`
- `scripts/check_upstream_drift.py` pin: commit `21af8a04` tag **v2026.12.21**

## Not done (blocked)

- MuJoCo 10 s no-jitter run in CI (optional extra `.[sim]`, not installed by default)
- Hardware gain identification (scan config is in `eval/configs/gain_scan.yaml`)
- Deformable pad / skin (official Cover is rigid)

## Official baseline (wuji-description v2026.12.21)

- 20 actuators, 5 fingertip sites, 15 contact excludes, Bare mass 0.6874 kg, Cover 0.7832 kg, mount 0.0621 kg
- Root `{l,r}_mount`; no `_with_mount` files
- Pad STLs `*_tip_sensor_frame.STL` **are** group-2 collision hulls upstream — derived assets replace them
- 2.3 overview is a non-tactile prototype; sim still has sensor-frame links
