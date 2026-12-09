# frame_view：多来源手部骨架 / 世界系查看器

用同一个 MuJoCo 窗口查看三种输入来源的手部骨架，实时和回放都支持。无物理、无 mesh：
每个关节一个 mocap 球，每根手指骨一节 mocap 胶囊，蓝色渐变天空 + 格子地面。

## 三种来源

| 来源 | `--source` | 数据 | 关节数 | 录制坐标系 | 单位 |
|---|---|---|---|---|---|
| PICO 原生（头显 `XR_EXT_hand_tracking`） | `pico` | `pico_hands.jsonl` | 每手 26 | OpenXR local（房间系） | 米 |
| FAH（左目单目模型） | `fah` | `predictions.jsonl` | 每手 21 | 左目系（x 右 y 下 z 前） | 米 |
| UmeTrack（PC 双目模型） | `ume` | `landmarks.jsonl` | 每手 21 | 左目系（OpenCV） | 毫米 |

`--frame camera` 看左目系，`--frame world` 看房间系；`pico` 只有 `world`（它本身就是房间系）。
`fah` / `ume` 转世界系需要相机外参与头姿，见下文。

## 实时（一条命令、一个窗口）

```bash
cd <AnyDexRetarget>

# PICO 原生
python example/test/frame_view.py --source pico --live --frame world

# FAH
python example/test/frame_view.py --source fah --live --frame world --backbone s

# UmeTrack
python example/test/frame_view.py --source ume --live --frame world
```

本进程是唯一的窗口：它拉起采集端（headless，不开采集端自己的窗口），再跟随其输出文件。
关闭窗口或 `Ctrl+C` 会给子进程发 SIGINT，由子进程停相机、恢复 PICO 系统手势。

| 来源 | 拉起的命令 |
|---|---|
| `pico` / `fah` | `<FAH>/pico_camera_tool/pico-camera live --no-window --head-pose --gesture keep` |
| `ume` | `bash <Hand>/tools/start_pico_dual_umetrack.sh 3600 headless` |

实时录制目录默认 `example/test/output/<时间戳>_<source>_live`，用 `--session` 指定其它位置。

## 回放

```bash
# PICO 原生
python example/test/frame_view.py --source pico --file <会话目录或 pico_hands.jsonl> --frame world

# FAH
python example/test/frame_view.py --source fah --session <会话目录或 predictions.jsonl> --frame world

# UmeTrack
python example/test/frame_view.py --source ume --file <会话目录或 landmarks.jsonl> --frame world
```

## 参数

| 参数 | 说明 |
|---|---|
| `--frame {camera,world}` | 坐标系，默认 `world` |
| `--session <目录>` | FAH 录制目录；`--live` 时是录制位置 |
| `--file <路径>` | `pico` / `ume` 的数据文件或会话目录 |
| `--backbone {s,b,l,h}` | 仅 `fah --live`，默认 `l`，实时建议 `s` |
| `--single out.png` | 只渲染一帧离屏图（第一帧有手的）后退出 |
| `--render out.mp4` | 导出视频而不是开窗口 |
| `--seconds <N>` | 回放只放前 N 秒 |
| `--ume-port <端口>` | UmeTrack 采集端口，默认 8767 |
| `--hand-root` / `--fah-root` | 被拉起的仓库位置，默认 `~/yisheng/Hand`、`~/yisheng/FAH` |
| `--fah-python` | FAH 使用的解释器，默认 `~/anaconda3/envs/fah/bin/python` |

## 坐标变换

- 相机系 → MuJoCo：`[[1,0,0],[0,0,1],[0,-1,0]]`（世界 x = 相机 x，y = 相机 z，z = −相机 y）
- 房间系 → MuJoCo：`[[1,0,0],[0,0,-1],[0,1,0]]`
- `fah` / `ume` 回放转世界系：`calibration_session.json` 的相机外参把点放入设备系，再用同目录
  `pico_hands.jsonl` 中时间戳最近的头姿转到房间系（`stream_metadata.json` 作为外参回退）

## 已知问题与坑

1. **UmeTrack 的世界系基准与另外两个不同**：实时用的是 `pico_comparison.camera_from_base_m`，
   其对齐状态为 `assumes_SDK_xr_device_equals_VIEW_unverified`；与"相机外参 + 头姿"那条路最大差约 0.79 m。
   `camera_from_base_m` 缺失时，实时会退回画左目系并打印一次提示。
2. **端口**：Hand 默认 8765，常被其它服务占用，这里改用 8767；FAH live 用 8766。
   三种来源不要同时跑——`pico` 和 `ume` 用的是同一个 APK 的 `ProbeActivity`。
3. **`stereo_hand` 未安装**：Hand 的启动脚本不设 `PYTHONPATH`，查看器启动时会注入 `<Hand>/src`。
4. **企业助手占前台时无法启动**：头显里 `com.picovr.enterpriseassistant` 在前台时，系统返回
   `VDM disallowStartActivity`，`am start` 被拒，表现为采集端一直连不上。退到主界面再跑。
5. **双手**：每只手有固定槽位（左 0、右 1），空槽停到 100 m 外而不是隐藏，避免画面跳动。
6. `--live` 不支持 `ume --file` 之类的组合；`--single` / `--render` 只用于回放。
