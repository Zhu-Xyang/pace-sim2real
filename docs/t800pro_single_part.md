# T800 Pro 分组扫频

本分支通过 `--task Isaac-Pace-T800Pro-v0` 选择 T800 Pro。省略参数仍运行 S800。以下命令在 PACE 根目录、已安装 Isaac Lab 的 Python 环境中执行，只运行仿真。

## 准备模型

```bash
python scripts/pace/prepare_t800pro.py
python -m unittest discover -s scripts/pace -p 'test_*.py'
python scripts/joint_order_validation.py --task Isaac-Pace-T800Pro-v0
```

原始模型已从 `../datasets/robots/t800pro` 完整复制到 [assets_robot/t800pro/original](../assets_robot/t800pro/original)。[pd_stand.yaml](../assets_robot/t800pro/pd_stand.yaml) 是 EngineAI SDK 的 `assets/config/t800pro/pd_stand/robot.yaml` 快照。准备脚本默认读取这两份仓库内资源，支持 `--source` 和 `--stand` 指定其他路径。换模型后重新运行准备脚本。

### USD 文件位置

Isaac Lab 通过 `UrdfFileCfg` 在首次创建环境时转换并载入 USD。转换缓存和派生 URDF 均由 Git 忽略。下表路径均相对 `assets_robot/t800pro/`。主 USD 引用了同级 `configuration/` 下的几何和物理层，移动时要保留整个目录。

| 用途 | 主 USD |
| --- | --- |
| 默认 22 关节扫频和拟合 | `usd_locked/serial_t800pro_pace_22dof.usd` |
| 26 关节手腕保持诊断 | `usd_wrist_diagnostic/serial_t800pro_pace_26dof.usd` |

在新工作区运行上面的关节检查即可生成 22 关节 USD。以下命令生成 26 关节 USD，并做短时诊断。

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --headless --no-plot --group arms --wrist_diagnostic --duration 1 --rest 0.1 --ramp 0.1
```

无 GPU 时，关节检查、采集、拟合和批量脚本均可加 `--device cpu`。CPU 验证建议用 `--num_envs 8` 运行拟合，单次采集保持默认的 1 个环境。

本次核对的源模型与 SDK 中的 `assets/resource/robot/t800pro` 共 149 个文件，逐文件 SHA-256 一致。原始 `serial_t800pro.urdf` 的 SHA-256 为 `1af5bd084a22048be8ab9743bd16fdb74fcf7de378f48636daa68278e2d03ef7`。

| 版本 | 可动关节 | 固定方式 |
| --- | ---: | --- |
| 原始串联模型 | 43 | 两个足部固定关节原样保留 |
| 分组扫频 | 22 | 固定腰、双腕、手指和头，保留双腿 12 个和肩肘 10 个关节 |
| 手腕保持诊断 | 26 | 在 22 关节版本上恢复四个腕关节，目标保持在零位 |

两份派生 URDF 都保留原始质量 85.2270224 kg、惯量、关节轴及限位。网格引用换为同一模型包内的 OBJ，去除缺失的材质引用。44 对网格在应用 DAE 变换后的双向最近顶点误差均小于 0.001 mm。手腕 armature 在模型包的 `logs.md` 记作 0.05，实际 `xml/serial_links.xml` 为 0.005。仿真取 XML 值，默认 22 关节模型的腕部已固定。

## 运行扫频

先对腿和手臂各采集 1.2 秒，并用 8 个仿真环境回放注入真值。两组日志都应出现 `✓ PASS`。

```bash
python scripts/pace/run_s800_groups.py --task Isaac-Pace-T800Pro-v0 \
    --smoke --check_only --delay_steps 4
```

去掉 `--smoke` 可检查完整扫频，建议同时加 `--num_envs 8`。批量实验使用独立时间戳目录 `data/t800pro_sim/` 和 `logs/pace/t800pro_groups/`。批量脚本沿用默认 3 步延时，以上命令显式设为 4 步，与单独采集的默认值相同。

单独扫双侧髋俯仰，并检查对应数据的真值回放。

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --headless --no-plot --group legs --trajectory_profile legacy --leg_sweep hip_pitch
python scripts/pace/fit.py --task Isaac-Pace-T800Pro-v0 \
    --headless --group legs --leg_sweep hip_pitch --floor_test --num_envs 8
```

- 两条命令中的 `hip_pitch` 可同时换成 `hip_roll`、`hip_yaw`、`knee_pitch`、`ankle_pitch`、`ankle_roll`、`hips` 或 `knee_ankle`。
- 整腿或手臂扫频只需 `--group legs` 或 `--group arms`，省略 `--leg_sweep` 和 `--trajectory_profile`。手腕保持诊断可在手臂采集时加 `--wrist_diagnostic`，其 26 列数据不适用于默认 22 关节拟合。
- 单独采集默认在 `data/t800pro_sim/` 写入 PT 和轨迹 JSON。拟合会校验机型、URDF 摘要、关节顺序和激励集合。旧 S800 数据即使列名相同也不能混用。裸参数向量没有机型标识，使用 `--warm_start` 前需确认来源。

### 悬吊仿真的左右腿反相扫频

髋俯仰和膝俯仰仍分两次采集。加 `--anti_phase` 后，右侧激励相对中心取反，左侧及其余关节的目标不变。两侧使用同一条带淡入淡出的扫频波形，起止均回到各自中心。该选项仅用于 T800 Pro 默认悬空姿态，不能和支架、膝外旋姿态或录制回放选项组合。

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep hip_pitch --anti_phase
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep knee_pitch --anti_phase
```

同相仍为默认。反相数据文件名增加 `_anti_phase` 后缀，拟合时使用相同的 `--leg_sweep` 并加 `--anti_phase` 即可选中。回放已有记录时由 `--replay_recording` 直接读取其目标，无需再次指定反相。

| 单独激励 | 左右中心和幅值（rad） | 仿真跨腿间隙下界 | 动态合力 RMS（同相 → 反相） | 偏航力矩 RMS（同相 → 反相） |
| --- | --- | --- | --- | --- |
| 髋俯仰 | 中心 0，左 +0.50、右 −0.50 | 84.1 mm | 323.3 → 95.8 N | 约 0 → 53.4 N·m |
| 膝俯仰 | 中心 1.925，左 +0.40、右 −0.40 | 106.6 mm | 209.1 → 71.2 N | 约 0 → 15.5 N·m |

以上为 CPU 仿真的对照结果，两组反相数据的真值回放均为 8/8 通过。用 22 关节 URDF 和 Pinocchio 逆动力学估算固定基座受力，使用仿真响应的位置和速度，以速度中心差分计算加速度。取中间 20 秒扫频段，对各轴分量去均值后计算合力的均方根及偏航力矩的均方根。反相降低了前后反力和俯仰力矩，同时引入侧向反力、横滚和偏航力矩。模型未包含吊绳和机身自由摆动，结果不能直接换算为吊点张力或真机摆幅。

### 使用 Isaac Sim 图形窗口

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep hip_pitch
```

省略 `--headless` 即可显示仿真窗口。默认在保存数据后显示诊断图，关闭图窗后程序退出。加 `--no-plot` 可跳过诊断图，保留仿真窗口。

当 Linux 用户的 inotify 实例耗尽时，Isaac Sim 可能在初始化 RTX 材质监听时以 `Aborted (core dumped)` 退出。采集、拟合和关节检查脚本通过 [kit_startup.py](../scripts/pace/kit_startup.py) 默认关闭本进程的 MDL 材质和扩展文件热重载，不修改系统限制。修改这些文件后需重启脚本。日志仍可能出现目录变更通知不可用的警告。采集和拟合支持通过 `--kit_args` 显式覆盖这两项设置。

## 本机验证记录

Isaac Lab 在 CPU 上完成下列验证。完整采集使用 200 Hz、22 秒、4 步指令延时。真值回放只检查仿真与数据是否一致。

| 分组 | 帧数 | 回放损失最小值（rad²） | 通过环境数 |
| --- | ---: | ---: | ---: |
| 双腿 | 4400 | 3.195e-15 | 8/8 |
| 双臂 | 4400 | 9.080e-15 | 8/8 |
| 双侧髋俯仰 | 4400 | 1.898e-15 | 8/8 |

六种双侧单关节扫频均完成了 4400 帧采集，激励集合和腿间间隙检查通过。六组最小包围盒间隙约 2.91 cm，出现在髋外展扫频中。

双腿和双臂还完成了短程两代 CMA-ES 拟合及报告导出，尚未评估参数收敛。

GPU 图形窗口下完成双侧髋俯仰扫频（`--no-plot`），22 秒共 4400 帧，实际响应的跨腿间隙下界为 71.6 mm。其他分组仅在 CPU 上验证，未运行真机测试。

本机无 GPU 的 Isaac Sim 进程在生成 USD 后偶发退出段错误，分别出现在 26 关节诊断保存完成后、22 关节核对打印通过后。复用缓存重跑两条命令均正常退出，26 关节完整 22 秒采集也正常结束。根因尚未定位。遇到非零退出码应检查日志和输出完整性，重新验证通过后再使用数据。

## 仿真假设

- 固定基座高度 1.20 m，悬空、无物理地面。200 Hz 采样，默认 0.1–4 Hz 线性扫频 20 秒，前后各静止 1 秒。默认指令延时 4 步为人为注入的 20 ms，编码器偏置为 0。
- 使用 T800 Pro 的 URDF 力矩和速度限值及 MJCF armature。扫频 PD、阻尼和摩擦初值、拟合边界沿用 S800 实验。单独扫髋俯仰时，髋外展和旋转用 T800 Pro 站立增益保持。单独扫髋旋转时，髋俯仰和外展用站立增益保持。单独扫膝时保留膝扫频增益与低踝增益。
- 针对默认支架方向，`hip_pitch` 采用左负右正的 0.30 rad 髋旋转保持，`hip_yaw` 和 `hips` 的髋外展中心分别为 0.40 和 0.32 rad，`knee_pitch` 的幅值为 0.40 rad。
- 腿部和全身采集检查目标及仿真响应的跨腿包围盒间隙、离地高度和腿部限位。默认间隙 2 cm，包含相邻帧中点。检查不能覆盖整机、自碰撞或真机入场路径。支架仿真需用 `--fixture_plan` 指定实际几何。未验证真机控制、支架尺寸或实机增益。
