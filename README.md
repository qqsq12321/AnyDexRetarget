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

### Assessment and this change

The repository's Pico input parser selects 21 positions from the 26 joints supplied by Pico and translates them to the wrist origin; it does not synthesize a pinch pose. Thus, it is plausible that Pico's upstream tracker estimates the thumb too close to the other fingers, but that cannot be confirmed from this code alone and should be checked against the incoming skeleton. A confirmed issue in the old Pico Adaptive config is that it computed pinch alpha from fingertip distances and enabled contact loss, which deliberately biases the retarget solution toward a pinch when tips approach.

This Pico-specific config now disables pinch alpha/contact and sets the thumb FullHandVec weight to zero. Index, middle, ring, and pinky retain FullHandVec vector loss; the thumb has no input-dependent target, so J1 can remain at its initial angle. The positive-J1 output curve does not generate movement from zero. Use the opt-in B+ config below for thumb tracking. If the upstream Pico skeleton itself places the thumb near the other fingers, disabling retarget pinch loss will not correct those source coordinates, but it prevents the optimizer from further reinforcing the pinch.

The curve boosts positive J1 (CMC_FE) angles after filtering: `+5° → +7.8°`, `+30° → +37.4°`, and `+90° → +92.7°`. The relative gain is highest for small positive angles and returns to 1 at the joint limit. Zero, negative angles, J5, and all other joints remain unchanged. Under `retarget.thumb_positive_curve.right`, lower `boost` for a gentler response or set `enabled: false` to restore the original output. The curve was verified offline; the new loss configuration has not yet been retested on Pico hardware.

## Adaptive + thumb joint preferences

The [Adaptive + Thumb config](example/config/adaptive/pico4/pico4_sharpa_hand_adaptive_thumb.yaml) preserves stock Pico Adaptive calibration, filtering, and pinch/contact behavior. At larger fingertip distances all five fingers use FullHandVec; near contact it retains the stock adaptive blend. The only overlays are the post-filter positive J1 curve (`boost: 0.216`) and soft IK preferences for negative J2 and positive J3. It does not use the B+ independent thumb tip target or replace the default config.

Pass `--config config/adaptive/pico4/pico4_sharpa_hand_adaptive_thumb.yaml` to the hardware command above. To compare it against the stock Pico config on the bundled AVP1 sample without recording video:

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute \
  --upstream-dir /path/to/original/AnyDexRetarget --modes stock_pico adaptive_thumb
python example/test/replay_sharpa_thumb_comparison.py --view --modes stock_pico adaptive_thumb
```

### Replay using the AVP calibration

[AVP Adaptive + Thumb](example/config/adaptive/avp/avp_sharpa_hand_adaptive_thumb.yaml) layers the same J1 / J2 / J3 changes on the original **AVP** calibration and objective. Compare it against stock AVP Adaptive using only the bundled `avp1.pkl` and AVP configs:

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute \
  --upstream-dir /path/to/original/AnyDexRetarget --modes stock_avp avp_adaptive_thumb
python example/test/replay_sharpa_thumb_comparison.py --view --modes stock_avp avp_adaptive_thumb
```

### `fullhandvec`: track all five chains throughout

[`fullhandvec.yaml`](example/config/adaptive/avp/fullhandvec.yaml) uses FullHandVec as the only landmark tracking loss for all five fingers, even near contact. Compared with AVP Adaptive + Thumb, it disables the adaptive blend and pinch contact loss while preserving AVP calibration, smoothing, and the J1/J2/J3 adjustments. No upstream checkout, Pico data or video recording is needed:

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute --modes avp_adaptive_thumb fullhandvec
python example/test/replay_sharpa_thumb_comparison.py --view --modes avp_adaptive_thumb fullhandvec
```

## B+: thumb tip tracking with J1 boost and J2− / J3+ preference

For [B+](example/config/adaptive/pico4/pico4_sharpa_hand_thumb_tracking.yaml), pass `--config config/adaptive/pico4/pico4_sharpa_hand_thumb_tracking.yaml` to the hardware command above. B+ preserves B's wrist-to-thumb-tip target and fixed scale without using intermediate thumb landmarks. Pinch/contact and thumb FullHandVec stay off; the other four fingers keep FullHandVec. The positive J1 boost is applied after filtering; the extra amplification is 1.2× the previous B+ curve (`boost: 0.216`). The IK softly favors negative J2 and positive J3 without imposing a direction on J4 or J5. Lower `thumb_positive_curve.right.boost` if the J1 boost displaces the fitted tip too much. The default Pico config was not replaced; hardware validation is still pending.

Compare B+ with the stock repo interactively, without rendering a video. Point `--upstream-dir` to the pristine repo at `d46f4b6ffd479e954d36e94f56916aa1ae7d1ac8`. `stock_replay` uses the stock replay default; `stock_pico` uses the stock Pico Adaptive config. Both run the original optimizer and YAML:

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute --upstream-dir /path/to/original/AnyDexRetarget
python example/test/replay_sharpa_thumb_comparison.py --view
```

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
