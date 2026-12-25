# T800 Pro · 3 Hz 髋部基础 Chirp

2026-12-24 · 仅在 PACE 完成离线回放。保留原始 Chirp 和 PD Stand，未发布到部署端。此处的 A / B / C 仅是数据文件的版本后缀，三者都是基础 Chirp，未运行 IDTD 或重新拟合。

**建议保留原版作为主基线。** 3 Hz 减幅版适合观察高频响应。Pitch 在现有 PD 下跟踪衰减明显，等幅版也没能提高整段惯量信息。Yaw 等幅版可作为补充惯量实验，但其速度、力矩、跟踪误差都高于原版。

![减幅指令、仿真跟踪与两版 3 Hz 响应对照](hip_chirp_3hz.png)

## 设计

每组 500 Hz、11,000 帧。前后各静止 1 s，中间 20 s 由 17 s 的 0.1 → 3 Hz 线性扫频和 3 s 的恒定 3 Hz 组成。首尾各 2 s 余弦渐变，因此 18–19 s 有三个完整的 3 Hz 周期。减幅版按瞬时频率平滑缩小摆幅，系数为 `(1+(f/fc)^8)^(-1/8)`，Pitch 的 fc 为 1.55 Hz，Yaw 为 1.78 Hz。等幅版仅保留起止渐变。两组全程保留各自原始 22 轴 PD 和所有保持指令。

| 关节 | 中心与方向 | Kp / Kd | 原版上限 | 减幅版 3 Hz 幅度 | 等幅版 3 Hz 幅度 |
|---|---|---|---:|---:|---:|
| Hip Pitch · J00 / J06 | −0.45 rad，双侧同相，Roll ±0.42 | 240 / 22.8458 | 1.75 Hz | ±0.0568 rad | ±0.11 rad |
| Hip Yaw · J02 / J08 | 0 rad，双侧镜像，Pitch −0.18，Roll ±0.35 | 25 / 1 | 2 Hz | ±0.1658 rad | ±0.28 rad |

## 仿真结果

拆手保腕、固定骨盆、近似支架、力矩延迟 4 ms。Pitch 采用 12 月 23 日维修后第 99 代，Yaw 采用 12 月 21 日维修前实录对应的第 102 代。每组使用各自拟合时的其余关节先验。从扫频实录首帧编码器角度、零速度开始，不含 PD Stand 入场与回位。原版回放对实录的 RMSE 分别为 0.12970° 和 0.92734°，复现历史最优。下表为跟踪指令的误差，按下一帧编码器与当前指令配对，取 20 s 激励段双侧 RMS。其余峰值覆盖 22 s。

| 关节 / 版本 | 指令峰速 rad/s | 仿真峰速 rad/s | 峰值力矩 Nm | 跟踪 RMSE | 3 Hz 指令 / 响应峰峰值 |
|---|---:|---:|---:|---:|---|
| Pitch 原版 | 1.09 | 0.87 | 47.56 | 5.83° | — |
| Pitch 减幅 | 1.07 | 0.84 | 45.64 | 5.59° | 6.51° / 0.82° |
| Pitch 等幅 | 2.07 | 0.87 | 48.33 | 6.26° | 12.61° / 1.80° |
| Yaw 原版 | 3.17 | 3.07 | 6.51 | 7.73° | — |
| Yaw 减幅 | 3.13 | 2.87 | 6.20 | 8.22° | 19.00° / 9.12° |
| Yaw 等幅 | 5.28 | 3.44 | 7.30 | 9.98° | 32.09° / 19.06° |

减幅版降低了峰速，但指令峰值加速度仍由 Pitch 的 11.1 增至 20.2 rad/s²、Yaw 的 36.7 增至 58.9 rad/s²。六组主回放未见接触或关节方向超限。目标和仿真姿态逐帧检查腿部视觉及碰撞几何，50 Hz 距离抽样的最小支架间隙约 8.0 mm 和 8.5 mm，在髋壳与立柱之间。支架尺寸、固定方式和真实负载存在误差，不能从扫频段结果推断完整实机过程安全。

## 辨识信息

以同关节原版为 100%。分别计算单侧 4×4 FIM 的条件信息比，再对左右平均。使用完整 22 s 和 1× 标准差分，触边时取向内单侧差分。另回放 2、6 ms 延迟。共 105 个固定参数场景。数据只反映所选参数点与差分步长下的局部响应。

| 版本 | Armature | Viscous | Friction | Bias |
|---|---:|---:|---:|---:|
| Pitch 减幅 | 54.4% | 41.9% | 44.8% | 100.6% |
| Pitch 等幅 | 64.8% | 43.7% | 43.6% | 100.6% |
| Yaw 减幅 | 89.4% | 64.4% | 58.5% | 92.5% |
| Yaw 等幅 | 190.6% | 106.3% | 63.3% | 90.4% |

同样总时长内扩频缩短了中低频驻留时间。原版和 3 Hz 的差值同时包含扫速和频率分配变化，不能只归因于上限。若继续验证 Pitch，优先保留原版并追加独立高频段，单独评估增量信息。

## 使用方法

在 env_isaaclab 环境、PACE 仓库根目录运行。需要本机基准实录、历史最优和模型。默认 GUI 预览减幅版，追加 `--variant constant` 看等幅版，追加 `--variant original` 看原版。

```bash
export PACE_ROOT="$PWD"
export PYTHONPATH="$PWD/source/pace_sim2real:${PYTHONPATH:-}"
python scripts/pace/t800pro_hip_chirp.py --preview hip_pitch
python scripts/pace/t800pro_hip_chirp.py --preview hip_yaw
```

如需完整复算，以下命令会重写本实验的离线结果。

```bash
python scripts/pace/t800pro_hip_chirp.py --headless
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/pace/t800pro_hip_chirp.py --analyze
```

[仿真脚本](../../scripts/pace/t800pro_hip_chirp.py) · [指标](../reports/t800pro_real/hip_chirp_3hz/metrics.csv) · [分侧 FIM](../reports/t800pro_real/hip_chirp_3hz/fim.csv) · [延迟](../reports/t800pro_real/hip_chirp_3hz/delays.csv) · [支架](../reports/t800pro_real/hip_chirp_3hz/geometry.csv)

本机 CSV 为 22 轴离线参考值，时间单位 s，角度单位 rad。原始 NPZ 和 CSV 在 Git 忽略的本机报告目录中。

- Hip Pitch [减幅](../reports/t800pro_real/hip_chirp_3hz/hip_pitch_3hz_tapered.csv) / [等幅](../reports/t800pro_real/hip_chirp_3hz/hip_pitch_3hz_constant.csv)
- Hip Yaw [减幅](../reports/t800pro_real/hip_chirp_3hz/hip_yaw_3hz_tapered.csv) / [等幅](../reports/t800pro_real/hip_chirp_3hz/hip_yaw_3hz_constant.csv)
