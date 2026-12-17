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

本次只针对下面这套 Pico 配置关闭 pinch alpha/接触目标，并将拇指 FullHandVec 权重设为 0：食指、中指、无名指、小指仍受 FullHandVec 向量损失约束；拇指不再被指尖/关节链向量目标拉动，J1 因而更自由。其余关节仍有时间平滑正则；J1 正向输出非线性放大仍保留。Pico 上游输入若已把拇指识别成靠近其他手指，关闭 retarget pinch loss 不会修复骨架坐标本身，但会避免优化器再人为强化 pinch。

J1（CMC_FE）的正角度在滤波后放大：例如 `+5° → +7.8°`、`+30° → +37.4°`、`+90° → +92.7°`。小角度的倍率更高，到关节上限时回到 1 倍。负角度、零位、J5 和其他关节不变。在 `retarget.thumb_positive_curve.right` 下可调低 `boost`，或设 `enabled: false` 恢复原输出。曲线此前已离线验证，尚未做上述新 loss 配置的 Pico 真机复测。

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
