[中文](README.zh.md) | English

# Sharpa 01 SE Thumb Retargeting

## Pico 4 → Right Sharpa: hardware launch

**Config:** [`example/config/adaptive/pico4/pico4_sharpa_hand.yaml`](example/config/adaptive/pico4/pico4_sharpa_hand.yaml). This config enables the nonlinear boost for positive J1 commands. The AVP1 replay below uses a separate config.

With the project dependencies and Sharpa Python SDK installed, activate your Python environment and run from the repository root. In **relay mode**, start the relay in a separate terminal if it is not already running:

```bash
python example/input/pico4_daemon.py
```

Then start right-hand teleoperation:

```bash
python example/teleop_real.py \
  --input pico4 --robot sharpa --hand right --optimizer adaptive \
  --pico4-mode relay \
  --config config/adaptive/pico4/pico4_sharpa_hand.yaml
```

`--config` is resolved relative to `example/`, so the argument omits that prefix. If you connect Pico directly, use `--pico4-mode direct` instead and do not run the local relay at the same time. Omitting `--config` with these input, robot, and optimizer options selects the same file.

The curve boosts positive J1 (CMC_FE) angles after filtering: `+5° → +7.8°`, `+30° → +37.4°`, and `+90° → +92.7°`. The relative gain is highest for small positive angles and returns to 1 at the joint limit. Zero, negative angles, J5, and all other joints remain unchanged. Under `retarget.thumb_positive_curve.right`, lower `boost` for a gentler response or set `enabled: false` to restore the original output. The curve has been tested offline, not retested on Pico hardware.

## AVP1 thumb retargeting and four-view replay

The [Sharpa MediaPipe Adaptive config](example/config/adaptive/mediapipe/mediapipe_sharpa_hand.yaml) disables fingertip opposition optimization to preserve the tracked pose targets. It softly favors negative **J2 (CMC_AA)**, positive **J3 (MCP_FE)**, and positive **J5 (IP)** for redundant solutions. J1 and J4 have no sign preference. This config does not enable the Pico J1 curve.

Run from the repository root:

```bash
python example/teleop_sim.py --input replay --file example/data/avp1.pkl \
  --robot sharpa --hand right --optimizer adaptive

# Render the source skeleton and simulation side by side (requires FFmpeg).
python example/test/render_sharpa_skeleton_replay.py
```

The replay shows pose tracking; it does not validate object-grasp stability. Only preview images, not generated test videos, are included.

![AVP1 source skeleton and Sharpa simulation from four views](example/output/sharpa_avp1_source_vs_current_4views_h264.png)

![Sharpa right thumb joints and rotation directions](example/output/sharpa_right_thumb_joint_directions.png)
