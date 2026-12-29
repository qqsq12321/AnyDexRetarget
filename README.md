[中文](README.zh.md) | English

# AnyDexRetarget

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

High-precision hand pose retargeting system. Supports three optimizers, multiple dexterous hands, and multiple hand-tracking input sources for simulation and reality.

## Demo

### Simulation Retargeting

https://github.com/user-attachments/assets/0950b2b0-ecd4-4270-abf6-5729dc05c6cb

### Quest 3 Hand-Arm Teleoperation

https://github.com/user-attachments/assets/4bcac46b-a603-4c0c-9d70-83d4351c9811

### Apple Vision Pro Teleoperation

https://github.com/user-attachments/assets/dccdb649-4a20-422a-979c-2b1301e8836b

### Pico 4 + Linker L20 Teleoperation

https://github.com/user-attachments/assets/f6d87bf8-281f-4665-9023-111c90308ce2

### Pico 4 + Gaia Hand20 Teleoperation

https://github.com/user-attachments/assets/e3a2432a-129f-4b76-98c7-a4834b7240ba

## Related Projects

- [vr_teleop](https://github.com/qqsq12321/vr_teleop) - VR hand-tracking teleoperation for **robot arms**. Covers Kinova Gen3, Realman RM65 (single and dual arm), Piper, DexForce, and Aloha in simulation and/or on real hardware, and pulls in AnyDexRetarget as a submodule for the dexterous-hand part. Use it when you need arm motion as well as finger retargeting.

## Features

- **14 Robot Hands**: Shadow, Wuji, Allegro, Inspire, Ability, Leap, SVH, LinkerHand L21, Linker L20, ROHand, Unitree Dex5, Sharpa, Gaia Hand20, and BrainCo Revo3
- **Three Optimizers**: `adaptive` (pinch-aware, default), `vector` (key-vector matching), and `dexpilot` (adaptive distance projection for grasping)
- **High-Precision Pinch**: Adaptive optimization for accurate finger-to-thumb contact
- **Real-time Performance**: Analytical gradients + NLopt SLSQP (~2ms per frame)
- **Multiple Input Sources**: Apple Vision Pro, Meta Quest 3, PICO cameras (UmeTrack / FAH), Noitom PNS-G gloves, Tachin (途见科技) EMF gloves, laptop camera (MediaPipe), recorded data replay

## Table of Contents

- [Related Projects](#related-projects)
- [Supported Robots](#supported-robots)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Citation](#citation)
- [Acknowledgement](#acknowledgement)
- [Contact](#contact)

## Supported Robots

Config files are organized by **optimizer type** and **input source**:

```
example/config/
├── adaptive/          # AdaptiveOptimizerAnalytical (default)
│   ├── mediapipe/     # camera / video / replay input
│   ├── avp/           # Apple Vision Pro input
│   ├── quest3/        # Meta Quest 3 input
│   ├── pico4/         # Pico 4 input
│   ├── pico_umetrack/ # PICO stereo cameras + UmeTrack (Hand repo)
│   ├── pico_fah/      # PICO left camera + FAH-S
│   ├── noitom/        # Noitom PNS-G gloves
│   └── tachin/        # Tachin (途见科技) Pro-E EMF gloves
└── vector/            # KeyVectorOptimizer
    ├── mediapipe/
    ├── avp/
    ├── quest3/
    ├── pico4/
    ├── pico_umetrack/
    ├── pico_fah/
    ├── noitom/
    └── tachin/
```

| Robot | `--robot` value | Config suffix | Description |
|-------|------------------|---------------|-------------|
| **Shadow Hand** | `shadow` | `shadow_hand` | Shadow Hand with MuJoCo Menagerie meshes (default sim target) |
| **Wuji Hand** | `wuji` | `wuji_hand` | Wuji Hand, 5 fingers / 20 DOF |
| **Allegro Hand** | `allegro` | `allegro_hand` | Allegro Hand, 4 fingers / 16 DOF |
| **Inspire Hand** | `inspire` | `inspire_hand` | Inspire Hand with mimic joints |
| **Ability Hand** | `ability` | `ability_hand` | Ability Hand with mimic joints |
| **Leap Hand** | `leap` | `leap_hand` | Leap Hand, 4 fingers / 16 DOF |
| **SVH Hand** | `svh` | `svh_hand` | Schunk SVH Hand with mimic joints |
| **LinkerHand L21** | `linkerhand_l21` | `linkerhand_l21` | LinkerHand L21 |
| **Linker L6** | `linker_l6` | `linker_l6` | Simulation only, left/right, 6 independent + 5 coupled joints |
| **Linker L20** | `linker_l20` | `linker_l20` | DexForce Linker L20, 5 fingers / 21 revolute joints with mimic joints |
| **ROHand** | `rohand` | `rohand` | ROHand |
| **Unitree Dex5** | `unitree_dex5` | `unitree_dex5_hand` | Unitree Dex5 |
| **Sharpa Hand** | `sharpa` | `sharpa_hand` | Sharpa Wave Hand, 5 fingers / 22 DOF |
| **Gaia Hand20** | `gaia` | `gaia_hand20` | Gaia Hand20, 5 fingers |
| **Revo3 Hand** | `revo3` | `revo3_hand` | BrainCo Revo3 Hand, 5 fingers / 21 DOF |

> **Note on Noitom configs:** Only `shadow_hand`, `wuji_hand`, and `inspire_hand` have been roughly calibrated for Noitom input. If you need to fine-tune the mapping accuracy between your hand and the robot hand, run `debug_skeleton.py` to visualize four skeletons side-by-side: **Blue** = raw input, **Yellow** = uniformly scaled by `pinch_scaling`, **Green** = after segment scaling, **Red** = retargeted FK result. Compare the skeleton sizes and adjust the corresponding YAML config parameters (`scaling`, `segment_scaling`, `key_vectors[].scale`, etc.) accordingly.
>
> ```bash
> cd example
> python test/debug_skeleton.py --robot inspire --input noitom --noitom-local-ip 192.168.5.25
> ```
>
> **Note on Tachin configs:** The `tachin/` configs are initial copies of the Noitom calibrations with `mediapipe_rotation` reset to zero. Run `calibrate_rotation.py` and `debug_skeleton.py` with `--input tachin` to tune them for your glove and robot hand.

### Linker L6 Simulation

Run from the repository root after activating your environment:

```bash
python example/test/view_model.py --model linker_l6_right
python example/test/view_model.py --model linker_l6_left
python example/teleop_sim.py --robot linker_l6 --input pico4 --hand right
python example/teleop_sim.py --robot linker_l6 --input pico_umetrack --hand right
python example/test/debug_skeleton_vector.py --robot linker_l6 --input pico_umetrack --hand right
python example/test/frame_view.py --source pico --live --frame world   # multi-source skeleton/world viewer, see example/test/README.md
python example/teleop_sim.py --robot linker_l6 --optimizer vector --input replay --hand left
python example/test/verify_linker_l6_mapping.py
```

L6 includes both hands and baseline configurations for all three optimizers
and six input families, including Pico UmeTrack. Input-specific rotation/scaling
still needs calibration.
This is pose-tracking simulation, not hardware or calibrated contact dynamics.
Asset provenance, the left thumb source-limit fix, and model regeneration
instructions are in `assets/linker_l6/README.md`.

## Repository Structure

```text
├── anydexretarget/
│   ├── retarget.py                        # High-level unified interface
│   ├── robot.py                           # Pinocchio robot wrapper
│   ├── mediapipe.py                       # MediaPipe coordinate transforms
│   └── optimizer/                         # Optimizer implementations
│       ├── base_optimizer.py              # Base optimizer with FK/Jacobian
│       ├── analytical_optimizer.py        # AdaptiveOptimizerAnalytical
│       ├── key_vector_optimizer.py        # KeyVectorOptimizer
│       ├── dexpilot_optimizer.py          # DexPilotOptimizer
│       ├── robot_configs.py               # Robot link/URDF configurations
│       └── utils.py                       # TimingStats, LPFilter, Huber loss
├── example/
│   ├── teleop_sim.py                      # MuJoCo simulation demo
│   ├── teleop_real.py                     # Real hardware control
│   ├── input/                             # Input device modules
│   │   ├── cli.py                         # Shared --input / per-device options
│   │   ├── landmark_utils.py              # Shared MediaPipe landmark processing
│   │   ├── camera.py / video.py / ...     # Input devices
│   │   ├── noitom.py                      # Noitom PNS-G glove input
│   │   ├── tachin.py                      # Tachin (途见科技) EMF glove input
│   │   └── third_party/tachin/            # Tachin EMF SSE reader + QnBot SDK bridge
│   ├── output/                            # Retarget-output post-processing, one script per hand type
│   │   ├── real/                          # Real hardware drivers (drivers_wuji.py, drivers_shadow.py, ...)
│   │   └── sim/                           # MuJoCo simulation qpos mapping (mujoco_output.py)
│   ├── test/                              # Debug, visualization, and calibration tools
│   │   ├── debug_skeleton.py              # Skeleton comparison viewer
│   │   ├── calibrate.py                   # Unified calibration entrypoint
│   │   ├── calibrate_rotation.py          # mediapipe_rotation calibration
│   │   ├── calibrate_scaling.py           # segment_scaling calibration
│   │   └── calibrate_pinch_scaling.py     # pinch_scaling calibration
│   ├── config/
│   │   ├── adaptive/                      # AdaptiveOptimizerAnalytical configs
│   │   │   ├── avp/                       # Apple Vision Pro
│   │   │   ├── quest3/                    # Meta Quest 3
│   │   │   ├── mediapipe/                 # Camera / video / replay
│   │   │   ├── pico4/                     # Pico 4
│   │   │   ├── pico_umetrack/             # PICO stereo cameras + UmeTrack
│   │   │   ├── pico_fah/                  # PICO left camera + FAH-S
│   │   │   ├── noitom/                    # Noitom PNS-G gloves
│   │   │   └── tachin/                    # Tachin (途见科技) EMF gloves
│   │   ├── vector/                        # KeyVectorOptimizer configs (same layout)
│   │   └── dexpilot/                      # DexPilotOptimizer configs (same layout)
│   └── data/                              # Sample recordings
├── assets/                                # Robot URDF / MuJoCo assets
└── requirements.txt
```

## Installation

### Prerequisites

- Python >= 3.10
- (Optional) Apple Vision Pro with [Tracking Streamer](https://apps.apple.com/us/app/tracking-streamer/id6478969032) app
- (Optional) Meta Quest 3 with [Hand Tracking Streamer](https://github.com/wengmister/hand-tracking-streamer) app
- (Optional) Noitom PNS-G gloves with [Axis Studio](https://www.noitom.com.cn/axis-studio) (Windows)
- (Optional) Tachin (途见科技) Pro-E EMF glove with the Tachin acquisition service, QnBot SDK under `~/.tachin-q/*/builtin`, and `g++`

### Install

```bash
# GitHub
git clone https://github.com/qqsq12321/AnyDexRetarget.git
# or Gitee
git clone https://gitee.com/gx_robot/AnyDexRetarget.git
cd AnyDexRetarget

# (Recommended) Create and activate a conda virtual environment
conda create -n anydex python=3.10 -y
conda activate anydex

# Install pinocchio via conda (recommended, pre-built binaries)
conda install -c conda-forge pinocchio

# Install other dependencies
pip install -r requirements.txt
pip install -e .
```

### Troubleshooting

**macOS MuJoCo**: Use `mjpython` instead of `python`:
```bash
mjpython example/teleop_sim.py --input video --file example/data/right.mp4
```

## Quick Start

The repository currently includes:

- `example/data/right.mp4`: sample input video
- `example/data/avp1.pkl`: optional recorded hand-tracking replay

### Simulation

```bash
cd example

# Run the included sample video (adaptive optimizer, default)
python teleop_sim.py --input video --file data/right.mp4 --robot shadow --hand right

# Gaia Hand20 (right/left both supported)
python teleop_sim.py --input video --file data/right.mp4 --robot gaia --hand right

# Pico 4 direct mode (PC broadcasts itself and accepts the headset connection)
python teleop_sim.py --input pico4 --pico4-mode direct --robot gaia --hand right

# Pico 4 relay mode (default; run input/pico4_daemon.py in another terminal first)
python teleop_sim.py --input pico4 --robot gaia --hand right

# PICO stereo cameras + UmeTrack (position/rotation filtered): starts the sibling Hand
# repo's tools/start_pico_on_demand_filtered.sh and tails its landmarks.jsonl; configs in config/*/pico_umetrack/
python teleop_sim.py --input pico_umetrack --robot linker_l20 --hand right

# Replay a landmarks.jsonl recorded by the Hand repo
python teleop_sim.py --input pico_umetrack --file /path/to/landmarks.jsonl --robot linker_l20 --hand right

# PICO left camera + FAH-S: starts the FAH repo's pico_camera_tool/pico-camera live in the FAH
# Python environment and tails its predictions.jsonl; configs in config/*/pico_fah/ (Sharpa only)
python teleop_sim.py --input pico_fah --robot sharpa --hand right

# Replay a predictions.jsonl recorded by FAH pico-camera live
python teleop_sim.py --input pico_fah --file /path/to/predictions.jsonl --robot sharpa --hand right

# Switch to KeyVector optimizer
python teleop_sim.py --input video --file data/right.mp4 --robot shadow --hand right --optimizer vector

# Switch to DexPilot optimizer
python teleop_sim.py --input video --file data/right.mp4 --robot shadow --hand right --optimizer dexpilot

# Replay the optional sample recording
python teleop_sim.py --input replay --file data/avp1.pkl --robot shadow --hand right

# Real-time with laptop camera (MediaPipe)
python teleop_sim.py --input camera --robot shadow --hand right

# Real-time with Vision Pro
python teleop_sim.py --input avp --avp-ip <vision-pro-ip> --robot shadow --hand right

# Real-time with Quest 3 (via Hand Tracking Streamer)
python teleop_sim.py --input quest3 --quest3-port 9000 --robot shadow --hand right

# Real-time with RealSense
python teleop_sim.py --input realsense --show-video --robot shadow --hand right

# Noitom PNS-G gloves
python teleop_sim.py --input noitom --noitom-local-ip 192.168.5.25 --robot inspire --hand right

# Tachin (途见科技) EMF glove: configure the glove data port and open a session
python teleop_sim.py --input tachin --tachin-serial-port /dev/ttyACM0 --robot sharpa --hand right

# Tachin EMF glove: subscribe to a session already opened in the Tachin app
python teleop_sim.py --input tachin --robot sharpa --hand right

# Replay your own recording (.pkl)
python teleop_sim.py --input replay --file path/to/record.pkl --robot shadow --hand right
```

### Real Hardware

`teleop_real.py` provides real-hardware output drivers for **Wuji Hand**, **Shadow Hand** (TCP bridge), **Inspire Hand** (serial), **Gaia Hand20** (official HandSDK), **Linker L20** (RS485), **Sharpa Wave** (Python SDK), and **BrainCo Revo3** (official `bc-revo3-sdk`).

```bash
cd example

# Live Vision Pro -> Wuji Hand (adaptive)
python teleop_real.py --robot wuji --input avp --avp-ip <vision-pro-ip> --hand right

# Live Vision Pro -> Wuji Hand (vector optimizer)
python teleop_real.py --robot wuji --input avp --avp-ip <vision-pro-ip> --hand right --optimizer vector

# Noitom PNS-G gloves -> Inspire Hand
python teleop_real.py --robot inspire --input noitom --hand right --noitom-local-ip 192.168.5.25

# Pico 4 relay -> right Gaia Hand20
python teleop_real.py --robot gaia --input pico4 --hand right --pico4-mode relay \
  --gaia-port /dev/ttyACM0

# Replay the optional sample recording -> Wuji Hand
python teleop_real.py --robot wuji --input replay --file data/avp1.pkl --hand right

# Same, with the DexPilot optimizer
python teleop_real.py --robot wuji --input replay --file data/avp1.pkl --hand right --optimizer dexpilot

# Linux USB permission (Inspire / Gaia examples)
sudo chmod a+rw /dev/ttyUSB0
sudo chmod a+rw /dev/ttyACM0
```

#### Gaia Hand20 setup

Install the Gaia HandSDK wheel matching the Python version and host architecture. For the recommended Python 3.10 Linux x86_64 environment:

```bash
conda activate anydex
pip install /path/to/gaia_hand/02.HandSDK/packages/02.Linux/x86_64/v1.1.1/handsdk-1.1.1-cp310-cp310-manylinux_2_35_x86_64.whl
python -c "import hand; print('Gaia HandSDK OK')"
```


### Command Reference

The input options below are shared by `teleop_sim.py`, `teleop_real.py`, `debug_skeleton.py`, and the `calibrate_*.py` scripts (`example/input/cli.py`).

#### Input Source

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | `video` (sim) / `replay` (real) | `avp` / `quest3` / `pico4` / `pico_umetrack` / `pico_fah` / `noitom` / `tachin` / `camera` / `realsense` / `video` / `replay` |
| `--file FILE` | `data/right.mp4` (video) / `data/avp1.pkl` (replay) | File for `video` / `replay` input |
| `--hand` | `right` | Hand side (`left`/`right`) |
| `--show-video` | off | Show RGB / landmark preview for camera-based inputs (and the FAH preview window for `pico_fah`) |

#### Device Connection

Only the options of the selected `--input` device are used.

| Option | Default | Description |
|--------|---------|-------------|
| `--avp-ip` | `192.168.50.127` | Vision Pro IP |
| `--quest3-port` | `9000` | Quest 3 HTS listener port |
| `--quest3-protocol` | `udp` | Quest 3 HTS transport protocol (`udp`/`tcp`) |
| `--pico4-mode` | `relay` | `relay` (via `input/pico4_daemon.py`) or `direct` (PC TCP server) |
| `--pico4-relay-host` / `--pico4-relay-port` | `127.0.0.1` / `63902` | Relay mode: daemon address |
| `--pico4-port` / `--pico4-broadcast-port` | `63901` / `29888` | Direct mode: TCP listen port / UDP broadcast port |
| `--pico-umetrack-root` | sibling `../Hand` | pico_umetrack: Hand repository path |
| `--pico-umetrack-port` | `8765` | pico_umetrack: local port the headset streams to via adb reverse (change it if taken) |
| `--pico-umetrack-duration` | `600` | pico_umetrack: capture duration (1..3600 s) |
| `--pico-umetrack-headless` | off | pico_umetrack: hide the Hand stereo preview window |
| `--pico-fah-root` | `~/yisheng/FAH` | pico_fah: FAH repository path |
| `--pico-fah-python` | `~/anaconda3/envs/fah/bin/python` | pico_fah: Python of the FAH environment (torch / CUDA) |
| `--pico-fah-duration` | `600` | pico_fah: session duration (1..3600 s) |
| `--pico-fah-gesture` | `keep` | pico_fah: `keep` leaves PICO system gestures on; `auto` switches them off via the enterprise settings UI and restores them |
| `--pico-fah-install` | off | pico_fah: reinstall the camera APK before starting |
| `--noitom-local-ip` | `192.168.5.25` | Noitom: local IP (this machine) |
| `--noitom-local-port` | `8000` | Noitom: local UDP port |
| `--noitom-server-ip` | `192.168.5.33` | Noitom: Axis Studio IP (Windows) |
| `--noitom-server-port` | `9000` | Noitom: Axis Studio port |
| `--tachin-url` | `http://127.0.0.1:5000` | tachin: Tachin service base URL |
| `--tachin-serial-port` | none | tachin: glove data serial port (e.g. `/dev/ttyACM0`); configures Pro-E EMF and opens a session released on exit |
| `--tachin-sn` | empty | tachin: glove firmware serial number, retry fallback for `--tachin-serial-port` |
| `--tachin-device-set` | `0` | tachin: device pack id when subscribing to an existing session |
| `--tachin-sdk-root` | auto-detect `~/.tachin-q/*/builtin` | tachin: QnBot SDK root with `include/` and `lib/` |
| `--tachin-calibration` | SDK `dynamic_openxr_hand_system.yaml` | tachin: QnBot `hand_system.yaml` |
| `--tachin-timeout` | `10` | tachin: seconds without a raw EMF frame before failing |

#### Playback & Recording

| Option | Default | Description |
|--------|---------|-------------|
| `--speed` | `1.0` | Playback speed for `video` / `replay` |
| `--no-loop` | off | Stop at the end of the file instead of looping |
| `--record` | off | Record input data (teleop scripts only) |
| `--record-file FILE` | auto-generated | Recording output path |

#### Optimizer

| Option | Default | Description |
|--------|---------|-------------|
| `--optimizer` | `adaptive` | Optimizer type: `adaptive`, `vector`, or `dexpilot` |
| `--config` | auto-select | Configuration file (overrides `--robot` and `--optimizer`) |

#### Robot Hand & Output

| Option | Default | Description |
|--------|---------|-------------|
| `--robot` | `shadow` (sim) / `wuji` (real) | Robot hand type; real output supports `wuji`, `shadow`, `inspire`, and `gaia` |
| `--headless` | off | Run simulation without GUI viewer |
| `--save-sim FILE` | - | Save offscreen simulation video |
| `--save-qpos FILE` | - | Save target / simulated qpos trajectory |

### Debug & Visualization Tools

#### debug_skeleton.py

Compare four hand skeletons in the MuJoCo viewer to debug retargeting issues:

- **Blue**: Raw MediaPipe skeleton (after coordinate transform, before scaling)
- **Yellow**: Raw skeleton uniformly scaled by `pinch_scaling`
- **Green**: Full-hand target skeleton from `segment_scaling`
- **Red**: Robot FK skeleton (retargeting result)

```bash
cd example

# With camera input
python test/debug_skeleton.py --robot leap --input camera

# With video file
python test/debug_skeleton.py --robot leap --input video --file data/right.mp4

# With optional sample recording, compare optimizers
python test/debug_skeleton.py --robot shadow --input replay --file data/avp1.pkl --optimizer adaptive
python test/debug_skeleton.py --robot shadow --input replay --file data/avp1.pkl --optimizer vector

# With RealSense D435
python test/debug_skeleton.py --robot sharpa --input realsense --hand right

# With Vision Pro
python test/debug_skeleton.py --robot sharpa --input avp --avp-ip 192.168.5.32 --hand right

# With Noitom PNS-G gloves
python test/debug_skeleton.py --robot inspire --input noitom --noitom-local-ip 192.168.5.25

# With Noitom + KeyVector optimizer
python test/debug_skeleton.py --robot inspire --input noitom --optimizer vector --noitom-local-ip 192.168.5.25

# With your own recorded data
python test/debug_skeleton.py --robot shadow --input replay --file path/to/record.pkl
```

#### calibrate.py

Unified calibration entrypoint. Select the calibration behavior by the first argument and use `--robot` to choose the hand type:

```bash
cd example

# Calibrate input rotation from a live device
python test/calibrate.py rotation --robot linker_l20 --input pico4 --hand right

# Calibrate input rotation from a trusted recording; the filename must contain
# its original source name, such as avp, pico4, noitom, quest3, or mediapipe
python test/calibrate.py rotation --robot wuji --input replay --file data/avp1.pkl --hand right --trust-pkl

# Calibrate full-hand segment_scaling
python test/calibrate.py scaling --robot linker_l20 --input pico4 --hand right --write

# Calibrate pinch_scaling from open-hand index reach
python test/calibrate.py pinch --robot linker_l20 --input pico4 --hand right --write

# Batch pinch_scaling for every adaptive config under one input source
python test/calibrate.py pinch --input pico4 --hand right --all-robots --write
```

Adaptive configs expose `pinch_scaling` for the active pinch pair's tip-position target, `alpha` for the maximum pinch blend, and `w_contact` for an extra fingertip contact objective. With `alpha: 1.0`, a fully detected pinch uses the tip objective without residual full-hand target influence. When the detected pinch alpha is non-zero, contact loss penalizes the distance between the thumb tip and the non-thumb fingertip with the largest alpha:

```text
L_contact = w_contact * alpha * ||thumb_tip - partner_tip||²
```

Increasing `w_contact` improves fingertip contact, but values that are too high can distort the overall hand posture.

#### calibrate_scaling.py

Calibrate `segment_scaling` for any robot hand and input source. Collects data while the user holds their hand flat, then computes the ratio between robot FK and human bone distances.

```bash
cd example

# Calibrate with RealSense
python test/calibrate_scaling.py --robot sharpa --input realsense

# Calibrate with video
python test/calibrate_scaling.py --robot shadow --input video --file data/right.mp4

# Calibrate with Vision Pro
python test/calibrate_scaling.py --robot wuji --input avp --avp-ip 192.168.5.32

# Calibrate with Noitom
python test/calibrate_scaling.py --robot inspire --input noitom

# Calibrate with Quest 3
python test/calibrate_scaling.py --robot shadow --input quest3
```

#### visualize_scaling.py

Visualize how `scaling` and `segment_scaling` parameters affect MediaPipe keypoints.

```bash
cd example

python test/visualize_scaling.py --robot leap --input video --file data/right.mp4 --hand right
python test/visualize_scaling.py --robot allegro --input replay --file data/avp1.pkl --hand right
```

## API Reference

### Basic Usage

```python
from anydexretarget import Retargeter

# Load from config file
retargeter = Retargeter.from_yaml("config/adaptive/mediapipe/mediapipe_shadow_hand.yaml", hand_side="right")

# Retarget: (21, 3) MediaPipe keypoints -> joint angles
qpos = retargeter.retarget(raw_keypoints)

# With verbose output
qpos, info = retargeter.retarget_verbose(raw_keypoints)
print(f"Cost: {info['cost']:.4f}")
print(f"Pinch alphas: {info.get('pinch_alphas')}")  # adaptive only
```

### Advanced Usage

```python
# Direct optimizer access
optimizer = retargeter.optimizer

# Compute cost for given pose
cost = optimizer.compute_cost(qpos, mediapipe_keypoints)

# Get timing statistics
stats = optimizer.get_timing_stats()
print(f"Average time: {stats.get_avg()['total_ms']:.2f} ms")
```

## Citation

```bibtex
@software{anydexretarget2025,
  title={AnyDexRetarget},
  author={Shiquan Qiu},
  year={2025},
  url={https://github.com/qqsq12321/AnyDexRetarget},
}
```

## Acknowledgement

- [MuJoCo](https://mujoco.org/) - Physics simulation
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) - Shadow Hand models
- [dex-retargeting](https://github.com/dexsuite/dex-retargeting) - Retargeting algorithms
- [DexPilot](https://arxiv.org/abs/1910.03135) - Vision-based teleoperation
- [VisionProTeleop](https://github.com/Improbable-AI/VisionProTeleop) - Apple Vision Pro streaming
- [wuji-retargeting](https://github.com/wuji-technology/wuji-retargeting) - Wuji retargeting

## Contact

For questions, please open an issue on [Gitee](https://gitee.com/gx_robot/AnyDexRetarget/issues) / [GitHub](https://github.com/qqsq12321/AnyDexRetarget/issues) or contact the author via 932851972@qq.com.
