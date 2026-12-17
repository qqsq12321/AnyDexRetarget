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

J1（CMC_FE）的正角度在滤波后放大：例如 `+5° → +7.8°`、`+30° → +37.4°`、`+90° → +92.7°`。小角度的倍率更高，到关节上限时回到 1 倍。负角度、零位、J5 和其他关节不变。在 `retarget.thumb_positive_curve.right` 下可调低 `boost`，或设 `enabled: false` 恢复原输出。J1 曲线已离线验证，未做 Pico 真机复测。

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
