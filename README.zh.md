中文 | [English](README.md)

# Sharpa 01 SE 拇指重定向

## Pico 4 → Sharpa 右手：真机启动

**配置文件：** [`example/config/adaptive/pico4/pico4_sharpa_hand.yaml`](example/config/adaptive/pico4/pico4_sharpa_hand.yaml)。这是启用 J1 正向非线性放大的配置；下方 AVP1 回放使用的是另一份配置。

装好项目依赖和 Sharpa Python SDK、激活 Python 环境后，从仓库根目录运行。使用 **relay 模式**时，如果中继还没启动，先在另一个终端运行：

```bash
python example/input/pico4_daemon.py
```

然后启动右手遥操作：

```bash
python example/teleop_real.py \
  --input pico4 --robot sharpa --hand right --optimizer adaptive \
  --pico4-mode relay \
  --config config/adaptive/pico4/pico4_sharpa_hand.yaml
```

`--config` 的相对路径以 `example/` 为基准，所以命令里的配置路径不带 `example/` 前缀。已经用 **direct 模式**直连 Pico 的话，把 `--pico4-mode relay` 改成 `--pico4-mode direct`，不要同时运行本机中继。省略 `--config` 时，上面的输入、手型和优化器选项也会选中同一份配置。

### 方案评估与本次调整

仓库的 Pico 输入解析会从 Pico 提供的 26 个关节点中取出 21 个位置并平移到手腕坐标系；这里没有额外生成“捏合”姿势。因此，**Pico 原生追踪是否把拇指/手指估计得过于靠近**，是合理的怀疑，但仅凭本仓库代码无法确认，仍需检查输入骨架本身。当前更明确的问题是旧 Pico Adaptive 配置启用了按指尖距离计算的 pinch alpha 和接触损失，它会在检测到指尖靠近时额外把优化目标推向 pinch。

本次只针对下面这套 Pico 配置关闭 pinch alpha/接触目标，并将拇指 FullHandVec 权重设为 0：食指、中指、无名指、小指仍受 FullHandVec 向量损失约束。这份旧配置没有随输入变化的拇指目标，J1 会保持初始位置；正向放大曲线无法给零角度产生运动。要让拇指跟随末端，改用下面的 B+ 配置。Pico 上游输入若已把拇指识别成靠近其他手指，关闭 retarget pinch loss 不会修复骨架坐标本身，但会避免优化器再人为强化 pinch。

J1（CMC_FE）的正角度在滤波后放大：例如 `+5° → +7.8°`、`+30° → +37.4°`、`+90° → +92.7°`。小角度的倍率更高，到关节上限时回到 1 倍。负角度、零位、J5 和其他关节不变。在 `retarget.thumb_positive_curve.right` 下可调低 `boost`，或设 `enabled: false` 恢复原输出。曲线此前已离线验证，尚未做上述新 loss 配置的 Pico 真机复测。

## Adaptive + 拇指关节偏好

[Adaptive + Thumb 配置](example/config/adaptive/pico4/pico4_sharpa_hand_adaptive_thumb.yaml)以原仓 Pico Adaptive 为底：保留原来的缩放、旋转、滤波和 pinch/contact。指尖离得远时，五指都靠 FullHandVec 跟踪关节链；接近时沿用原版的自适应混合。区别只有 J1 的正向非线性放大（滤波后，`boost: 0.216`）和 IK 中 J2 负向、J3 正向的软偏好。不启用 B+ 的独立拇指末端目标，也不替换现有默认配置。

真机启动时，把上面命令的 `--config` 改为 `config/adaptive/pico4/pico4_sharpa_hand_adaptive_thumb.yaml`。用同一份 AVP1 在 MuJoCo 比较原版 Pico Adaptive 和新版（不录视频）：

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute \
  --upstream-dir /path/to/original/AnyDexRetarget --modes stock_pico adaptive_thumb
python example/test/replay_sharpa_thumb_comparison.py --view --modes stock_pico adaptive_thumb
```

### 用 AVP 标定回放同一方案

[AVP Adaptive + Thumb](example/config/adaptive/avp/avp_sharpa_hand_adaptive_thumb.yaml) 保留原仓 **AVP** 的缩放、旋转及自适应目标，只叠加相同的 J1 / J2 / J3 调整。用内置 `avp1.pkl` 比较原仓 **AVP Adaptive** 与修改版，不读取 Pico 数据，也不套用 Pico 标定：

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute \
  --upstream-dir /path/to/original/AnyDexRetarget --modes stock_avp avp_adaptive_thumb
python example/test/replay_sharpa_thumb_comparison.py --view --modes stock_avp avp_adaptive_thumb
```

### `fullhandvec`：五指全程跟踪关节链

[`fullhandvec.yaml`](example/config/adaptive/avp/fullhandvec.yaml) 不根据指尖距离切换跟踪目标，五指始终只用 FullHandVec 做骨架跟踪。相比 AVP Adaptive + Thumb，仅关闭自适应切换及 pinch 接触损失；AVP 标定、平滑和 J1/J2/J3 调整均保持一致。对比不需要原仓代码或 Pico 数据，也不录视频：

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute --modes avp_adaptive_thumb fullhandvec
python example/test/replay_sharpa_thumb_comparison.py --view --modes avp_adaptive_thumb fullhandvec
```

## B+：拇指末端跟踪 + J1 放大 / J2− / J3+

使用 [B+ 配置](example/config/adaptive/pico4/pico4_sharpa_hand_thumb_tracking.yaml) 时，把上方遥操作命令的 `--config` 参数改为：

```text
config/adaptive/pico4/pico4_sharpa_hand_thumb_tracking.yaml
```

B+ 保留 B 的腕部→拇指尖位置目标及固定尺度，不依赖拇指中间点；关闭 pinch/contact 和拇指 FullHandVec，保留四指 FullHandVec。J1 在滤波后做正向非线性放大，额外放大量在前一版 B+ 基础上再乘 1.2（`boost: 0.216`）；IK 中 J2 和 J3 分别软偏向负角和正角，不锁定关节。J4、J5 无额外方向偏好。J1 输出放大可能改变最终指尖位置，可用 `thumb_positive_curve.right.boost` 调整。B+ 是显式选用的配置，未替换默认 Pico 配置，未验证实机。

用内置 AVP1 对比原仓方案与 B+（只缓存仿真轨迹，不生成视频）。`--upstream-dir` 指向提交 `d46f4b6ffd479e954d36e94f56916aa1ae7d1ac8` 的原始仓库目录，使用原仓的优化器和原始 YAML：`stock_replay` 是原仓自带回放默认方案，`stock_pico` 是原仓 Pico Adaptive 方案。

```bash
python example/test/replay_sharpa_thumb_comparison.py --compute --upstream-dir /path/to/original/AnyDexRetarget
python example/test/replay_sharpa_thumb_comparison.py --view
```

## AVP1 拇指重定向及四视角回放

[Sharpa MediaPipe Adaptive 配置](example/config/adaptive/mediapipe/mediapipe_sharpa_hand.yaml)关闭指尖对合优化，保留人手轨迹目标；对冗余解施加 **J2（CMC_AA）负向、J3（MCP_FE）正向、J5（IP）正向**的软偏好。J1 和 J4 无符号偏好。该配置不启用上面的 J1 放大曲线。

在仓库根目录运行：

```bash
python example/teleop_sim.py --input replay --file example/data/avp1.pkl \
  --robot sharpa --hand right --optimizer adaptive

# 并排渲染源骨架和仿真手的四个视角（需 FFmpeg）
python example/test/render_sharpa_skeleton_replay.py
```

回放用于观察姿态映射，不代表已验证物体抓取稳定性。仓库只附预览图，不附本分支生成的测试视频。

![AVP1 源骨架与 Sharpa 仿真四视角对比](example/output/sharpa_avp1_source_vs_current_4views_h264.png)

![Sharpa 右手拇指关节与旋转方向](example/output/sharpa_right_thumb_joint_directions.png)
