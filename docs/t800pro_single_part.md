# T800 Pro 分组扫频

本分支通过 `--task Isaac-Pace-T800Pro-v0` 选择 T800 Pro。省略参数仍运行 S800。本分支两款机型的新采集均为 **500 Hz**。先采普通 Chirp，保留一组固定 PD 和完整原始记录。完成基线拟合与独立验证后再设计 IDTD 激励。

## 拆手采集与肘部轨迹

T800 Pro 新建的 22 关节预演默认使用 `no_hands`。双腕仍在零位固定，保留前臂、腕俯仰连杆和腕滚转坐标系，删除手指及掌部的几何、质量和惯量。原 URDF 将掌部合入腕滚转连杆，未单列裸腕安装板。模型暂将该连杆视为无负载固定坐标系，每侧减重 0.7225629 kg，整机 83.7818966 kg。若有实测裸腕惯量或拆手版 URDF，应据此复核肩肘辨识结果。

- 单扫肩部、肘旋转或腿部时，肘俯仰目标为 PD Stand 零位。激励肘俯仰时，默认中心 −0.45 rad、幅值 0.45 rad，目标范围 [−0.90, 0] rad。起止静止段在中心。缩放模式按原规则缩放激励。显式计划和回放沿用原指令。
- SDK 新计划要求拆手版预演。使用原命令重新预演，旧文件不会自动改变。SDK 保留 43 轴控制接口，拆手后的硬件通道和反馈状态需要另外核对。
- 回放和拟合按记录的 `hand_configuration`、模型名和 URDF 摘要匹配。历史无标记记录按带手版处理。26 关节腕部诊断仍是带手模型，缺少裸腕滚转惯量，不能用于拆手记录的腕部拟合。

## 2026-12-24 髋部 3 Hz 基础 Chirp 仿真

[轨迹与结果](t800pro_maintenance/hip_chirp_3hz.md) · [PACE 离线脚本](../scripts/pace/t800pro_hip_chirp.py)

在仓库根目录的 env_isaaclab 环境运行。新版复用已归档实录的中心、相位、22 轴 PD 和历史最优参数，直接从扫频预备姿态回放。默认预览高频减幅版，另可指定 `--variant original` 或 `--variant constant`。原有 data_collection 频率上限和导出目录保持不变。

```bash
export PACE_ROOT="$PWD"
export PYTHONPATH="$PWD/source/pace_sim2real:${PYTHONPATH:-}"
python scripts/pace/t800pro_hip_chirp.py --preview hip_pitch
python scripts/pace/t800pro_hip_chirp.py --preview hip_yaw
```

## 2026-12-21 支架复测预演

**从站立零位入场存在干涉。** 按共用 [S800 支架几何](../scripts/pace/fixtures/s800_stand_placeholder.json) 和 T800 Pro 拆手模型检查，双腿零位时左右脚与中央底座、髋部与立柱相交。以下命令只运行 Isaac Lab，直接从扫频中心开始。不要把扫频段通过当作入场通过。

在仓库根目录使用 `env_isaaclab`，按下节设置 `PACE_ROOT` 和 `PYTHONPATH`。

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep hip_pitch --fixture
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep hip_yaw --fixture
```

| 单扫项目 | 目标范围（rad） | 其余腿部保持角（rad） | 新旧指令峰速（旧 → 新，rad/s） | 仿真峰速（rad/s） | 仿真峰值跟踪误差（rad） |
| --- | --- | --- | ---: | ---: | ---: |
| hip_pitch | −0.45 ± 0.11，两侧同相 | 外展左 +0.42、右 −0.42，旋转、膝、踝为零 | 11.35 → 1.09 | 0.95 | 0.262 |
| hip_yaw | 0 ± 0.28，左右镜像 | 俯仰 −0.18，外展左 +0.35、右 −0.35，膝、踝为零 | 12.71 → 3.17 | 2.64 | 0.389 |

峰速按完整 500 Hz 计划的相邻指令差分计算，反馈峰速和相对上一帧指令的误差来自新支架仿真。12 月 20 日的实机数据没有 hip_pitch，旧值取自 12 月 18 日预演。hip_yaw 在扫频记录阶段保存 9,116 帧后因跟踪误差保护中止，左侧已记录峰值误差 0.8496 rad，阈值 0.85 rad，已记录实测峰速 9.20 rad/s，速度阈值 12 rad/s。触发停机的一帧未写入。没有修改 PD 或 SDK 保护。

- 正向单扫支架髋俯仰时激励上限为 1.75 Hz，悬吊髋俯仰和髋旋转为 2 Hz，含 `--grouped_sweep`。可用 `--max_frequency` 进一步降低。保留 0.1 Hz 起始频率、20 s 扫频和两端各 1 s 静止。目标和仿真实际姿态都要求髋俯仰不大于零、髋外展不向内。无支架时单扫髋俯仰仍默认左右反相。历史记录回放保留原始目标。
- `--fixture` 使用相对骨盆位置相同的三块支架几何，基座高 1.076 m。默认指令延迟仿真中，两组各 11,000 帧均无支架接触，跨腿间隙下界分别为 125.5、66.6 mm。减幅前的两组 CPU 真值回放均为 8/8 通过。拟合支架髋俯仰数据时请显式传入 `--data` 路径或使用 `--no-anti_phase`。
- 支架髋俯仰保持直膝目标，每侧外展从 0.30 增到 0.42 rad。本次幅值从 0.13 减至 0.11 rad，目标范围从 [−0.58, −0.32] 收至 [−0.56, −0.34] rad，指令峰速从 1.47 降至 1.09 rad/s。仿真响应的脚与后挡板最小网格距离从 161 增至 182 mm，髋俯仰壳体与立柱仍只有约 8 mm。悬吊髋俯仰保留 −0.40 ± 0.18 rad，每侧外展 0.30 rad。
- **减幅前的力矩延迟压力测试未通过。** 本次扫频前的保持姿态未变，未重测力矩延迟。 在 PD 输出端假设 8 ms 延迟时，新姿态下保持零位的髋旋转在扫频前就出现振荡，峰速达 23.19 rad/s，旧姿态约 0.035 rad/s。假设 12 ms 时两种姿态都振荡。髋部实际延迟未知。不能据默认仿真的间隙判定可上机。
- 本地结果在 `data/t800pro_sim/retest_20261221/` 下，`stand_reduced/` 为本轮髋俯仰，`stand_wide/` 为减幅前的髋俯仰，`stand/` 为髋旋转和旧髋俯仰。各目录的 `check_stand.py` 通过 Pinocchio 和 hpp-fcl 核对单组离线导出、腿部碰撞体及可视网格。SDK 批量同步使用 `data/t800pro_sim/hip_pitch_stand_chirp_500.pt` 和 `hip_yaw_stand_chirp_500.pt`，其余九组仍使用 `<关节名>_chirp_500.pt`。2026-12-21 已同步到本机 SDK 的 `tools/sys_id/t800pro_500hz/plans/`。髋俯仰、髋旋转、踝俯仰均标记待现场复核。全部计划禁用硬件，未部署到控制板。
- 从双腿零位到中心各取 201 个插值姿态，两组均检出干涉。另测已外展 ±0.25 rad 的假设起点到中心，抽样无相交。该起点超出当前 SDK 髋俯仰入场的站立姿态容差 0.15 rad，未验证如何到达、保持或退出该姿态。髋旋转从实测姿态入场。需要另行验证支架上的初始姿态和入退场路径。以上只检查离散姿态，未覆盖整机、标定误差或动态入场。

本轮 `ankle_pitch` 和 `ankle_roll` 单扫采用悬吊，不传 `--fixture` 或 `--fixture_plan`。此前 `ankle_pitch` 在入场阶段因预测 PD 力矩超限中止，仍需复核入场姿态和跟踪误差。

## 第一版 500 Hz 基线

在本工作区的独立终端运行。先按下节准备模型。设置当前终端的导入路径，避免共用的 Isaac Lab 环境加载另一份 PACE 源码。

```bash
conda activate env_isaaclab
cd /home/samsung/Humanoid/pace-sim2real
export PACE_ROOT="$PWD"
export PYTHONPATH="$PWD/source/pace_sim2real${PYTHONPATH:+:$PYTHONPATH}"
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --headless --no-plot --group legs --trajectory_profile legacy --leg_sweep hip_roll \
    --output t800pro_sim/hip_roll_chirp_500.pt
```

默认 0.1–4 Hz，扫频 20 s，前后各静止 1 s，淡入淡出各 2 s。每 2 ms 一个样本，共 11,000 帧，末帧 21.998 s。仿真默认注入 10 步即 20 ms 指令延时，真实部署不注入。批量命令与单独采集的默认步数已统一。500 Hz 是采集频率，扫频上限仍可按关节指定。

预演成功后，在同一终端生成 SDK 离线审核目录。需要安装 PyTorch 的 Python 环境。导入 22 关节的实际目标、激励集合、PD 和限值，校验原始 URDF 摘要、机型、采样网格、波形及腿部几何检查结果。被拒绝的预演、旧的 200 Hz 预演、26 关节诊断和录制回放均不可作为新 T800 Pro 计划。

```bash
SDK=/home/samsung/Humanoid/engineai_robotics_native_sdk
python "$SDK/tools/sys_id/prepare_chirp.py" \
    --pace-preview "$PACE_ROOT/data/t800pro_sim/hip_roll_chirp_500.pt" \
    --output "$SDK/logs/sys_id/experiments/t800pro_hip_roll_500"
```

上述命令只生成文件，硬件许可默认关闭。SDK 记录的是发布当行目标前的反馈快照和控制循环单调时钟，无法证明硬件每帧都有新反馈。实机采集前还要单独核对部署版本、固定装置、入场姿态、保持增益及控制板时序。历史髋俯仰和膝俯仰基线的膝中心分别为 2.10 和 1.925 rad。12 月 21 日的髋俯仰改用直膝，见上节。

旧版离线静态检查使用 1.20 m 固定基座、零偏置、各组默认轨迹和相邻帧中点。六组双侧单关节目标均通过 2 cm 跨腿间隙检查。间隙下界依次为髋俯仰 87.26、髋外展 96.12、髋旋转 40.15、膝俯仰 62.43、踝俯仰 104.25、踝翻滚 104.25 mm。这些结果只覆盖目标轨迹几何，未验证 500 Hz 动态响应、支架或真机。

### 数据返回与拟合时钟

T800 Pro 真机所有关节的拟合默认使用 Torque Delay（PD 输出侧）。每对关节共享一个自由辨识的延迟，左右编码器 bias 分别辨识。SDK 导出记录中的 `command` 标签保持原样，实际使用的模型可在启动日志的 `[delay]` 和结果 `config.pt` 的 `fit.delay_mode` 中核对。复现旧真机对照时可显式传入 `--delay_mode command`。仿真数据仍按录制时的延迟模型回放。

膝关节搜索范围对照实验在原拟合命令中加入 `--viscous_max 5 --friction_max 8`，并使用独立的 `--log_dir`。这两个参数仅扩大所选关节的上界，保留原始搜索区间中点作为默认初始均值。不要同时放大 `--bounds_scale`。左右膝的 bias 仍在 ±0.1 rad 内独立搜索。

完整采集后用 SDK 的 `tools/sys_id/export_pace.py <记录目录> --output <新文件.pt>` 导出，并查看同名 `.quality.json`。保留原始目录。旧 S800 的 200 Hz 数据继续按 5 ms 读取，不做插值。后续使用 `fit.py --task Isaac-Pace-T800Pro-v0 --group legs --leg_sweep hip_roll --data <文件.pt>` 时，新数据按 500 Hz 回放，每个采样点执行一次 PD 和一次物理步进。`--multirate`（别名 `--s800_multirate`）只用于旧 S800 的 200 Hz 真机记录。

| 回放方式 | 物理频率 | PD 频率 | 每个样本物理步数 | 延时一步 |
| --- | ---: | ---: | ---: | ---: |
| T800 Pro / S800 新记录 | 500 Hz | 500 Hz | 1 | 2 ms |
| 旧数据普通回放 | 200 Hz | 200 Hz | 1 | 5 ms |
| 旧数据多频率回放 | 1000 Hz | 500 Hz | 5 | 1 ms |

延迟搜索保持 0–50 ms。新数据使用整数步 0–25，`--fix_delay 5` 表示 10 ms，15 ms 不能精确表示。跨频率导入旧参数时，用 `--input_delay_step_ms 1`、`2` 或 `5` 指定源单位，程序按原执行器取整后的实际延迟换算，无法精确换算时会报错。省略时默认按当前回放步长解释。这里的修改在 T800 分支内共享给两款机型，运行 Step 5 的另一工作区保持原样。

### 2026-12-20 维修前采集与零偏对照

现场反馈表明，这台测试机已长期使用，机况较差。实际零位偏差可能较大。磨损、传动间隙、迟滞以及摩擦随负载或温度的变化也可能由本次 PACE 的 Bias、摩擦、黏性阻尼、Armature 和等效延迟共同补偿。仅凭一次扫频和参数触边无法确定成因。维修后记录换件和标定情况，优先复采相同 PD、姿态与手端负载下的基准 Chirp。

本机报告位于 `docs/reports/t800pro_real/README.md`。固定零偏实验使用 `--fix_bias 0 --delay_mode torque --opt_delay --max_iterations 150`，按 Knee Pitch Wide、Shoulder Yaw、Elbow Pitch 顺序分别拟合。仅膝使用上述扩展范围。每组优化七维，两侧 Bias 均退出搜索。比较自由组和固定组第 150 代以及前 150 代最低误差，同时检查其他参数是否贴近边界。即使误差明显上升，仍需独立零位标定才能确认真实偏差。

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
| 默认 22 关节拆手扫频和拟合 | `usd_locked/no_hands/serial_t800pro_pace_22dof_no_hands.usd` |
| 历史带手 22 关节回放 | `usd_locked/serial_t800pro_pace_22dof.usd` |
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
| 拆手分组扫频 | 22 | 保留双腕固定坐标系，移除掌部负载和手指 |
| 历史带手分组扫频 | 22 | 固定腰、双腕、手指和头，保留双腿 12 个和肩肘 10 个关节 |
| 手腕保持诊断 | 26 | 在 22 关节版本上恢复四个腕关节，目标保持在零位 |

两份带手派生 URDF 都保留原始质量 85.2270224 kg、惯量、关节轴及限位。网格引用换为同一模型包内的 OBJ，去除缺失的材质引用。44 对网格在应用 DAE 变换后的双向最近顶点误差均小于 0.001 mm。手腕 armature 在模型包的 `logs.md` 记作 0.05，实际 `xml/serial_links.xml` 为 0.005。仿真取 XML 值，默认 22 关节模型的腕部已固定。

## 运行仿真扫频

先对腿和手臂各采集 1.2 秒，并用 8 个仿真环境回放注入真值。两组日志都应出现 `✓ PASS`。

```bash
python scripts/pace/run_s800_groups.py --task Isaac-Pace-T800Pro-v0 \
    --smoke --check_only --delay_steps 10
```

去掉 `--smoke` 可检查完整扫频，建议同时加 `--num_envs 8`。批量实验使用独立时间戳目录 `data/t800pro_sim/` 和 `logs/pace/t800pro_groups/`。批量和单次采集都默认 10 步延时。

单独扫双侧髋俯仰，并检查对应数据的真值回放。

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --headless --no-plot --group legs --trajectory_profile legacy --leg_sweep hip_pitch
python scripts/pace/fit.py --task Isaac-Pace-T800Pro-v0 \
    --headless --group legs --leg_sweep hip_pitch --floor_test --num_envs 8
```

- 两条命令中的 `hip_pitch` 可同时换成 `hip_roll`、`hip_yaw`、`knee_pitch`、`ankle_pitch`、`ankle_roll`、`hips` 或 `knee_ankle`。
- 整腿或手臂扫频只需 `--group legs` 或 `--group arms`，省略 `--leg_sweep` 和 `--trajectory_profile`。手腕保持诊断可在手臂采集时加 `--wrist_diagnostic`，其 26 列数据不适用于默认 22 关节拟合。
- 上肢单对肩肘和整组肩肘扫频均保持双腿自然下垂，12 个腿部关节目标为零，保持增益取自 T800 Pro 的 `pd_stand`。录制回放和显式轨迹文件保留原目标。旧的抬腿预演须重新生成才能导入 SDK。
- 单对肩肘在采集和拟合时使用相同的 `--group arms --arm_sweep shoulder_pitch`，也可换成 `shoulder_roll`、`shoulder_yaw`、`elbow_pitch` 或 `elbow_yaw`。
- 单独采集默认在 `data/t800pro_sim/` 写入 PT 和轨迹 JSON。拟合会校验机型、URDF 摘要、关节顺序和激励集合。旧 S800 数据即使列名相同也不能混用。裸参数向量没有机型标识，使用 `--warm_start` 前需确认来源。

### 悬吊仿真的左右腿反相扫频

悬吊单扫髋俯仰默认反相，单扫膝俯仰默认同相。可用 `--anti_phase` 或 `--no-anti_phase` 指定。反相时右侧激励相对中心取反，左侧及其余关节的目标不变。两侧使用同一条带淡入淡出的扫频波形，起止均回到各自中心。该选项仅用于 T800 Pro 默认悬空姿态，不能和支架、膝外旋姿态或录制回放选项组合。

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep hip_pitch --anti_phase
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep knee_pitch --anti_phase
```

未指定 `--output` 时，反相文件名增加 `_anti_phase` 后缀。拟合使用相同的默认相位规则，显式传入 `--data` 时默认沿用记录的相位。回放已有记录时由 `--replay_recording` 直接读取其目标，无需再次指定反相。

| 单独激励 | 左右中心和幅值（rad） | 仿真跨腿间隙下界 | 动态合力 RMS（同相 → 反相） | 偏航力矩 RMS（同相 → 反相） |
| --- | --- | --- | --- | --- |
| 髋俯仰 | 中心 0，左 +0.50、右 −0.50 | 84.1 mm | 323.3 → 95.8 N | 约 0 → 53.4 N·m |
| 膝俯仰 | 中心 1.925，左 +0.40、右 −0.40 | 106.6 mm | 209.1 → 71.2 N | 约 0 → 15.5 N·m |

以上为历史 200 Hz CPU 仿真的对照结果，两组反相数据的真值回放均为 8/8 通过。用 22 关节 URDF 和 Pinocchio 逆动力学估算固定基座受力，使用仿真响应的位置和速度，以速度中心差分计算加速度。取中间 20 秒扫频段，对各轴分量去均值后计算合力的均方根及偏航力矩的均方根。反相降低了前后反力和俯仰力矩，同时引入侧向反力、横滚和偏航力矩。模型未包含吊绳和机身自由摆动，结果不能直接换算为吊点张力或真机摆幅。

### 使用 Isaac Sim 图形窗口

```bash
python scripts/pace/data_collection.py --task Isaac-Pace-T800Pro-v0 \
    --group legs --trajectory_profile legacy --leg_sweep hip_pitch
```

省略 `--headless` 即可显示仿真窗口。采集时每 20 ms 仿真时间渲染一次，500 Hz 时每 10 个物理步渲染一次，实际播放速度取决于机器负载。默认在保存数据后显示诊断图，关闭图窗后程序退出。加 `--no-plot` 可跳过诊断图，保留仿真窗口。

当 Linux 用户的 inotify 实例耗尽时，Isaac Sim 可能在初始化 RTX 材质监听时以 `Aborted (core dumped)` 退出。采集、拟合和关节检查脚本通过 [kit_startup.py](../scripts/pace/kit_startup.py) 默认关闭本进程的 MDL 材质和扩展文件热重载，不修改系统限制。修改这些文件后需重启脚本。日志仍可能出现目录变更通知不可用的警告。采集和拟合支持通过 `--kit_args` 显式覆盖这两项设置。

## 历史 200 Hz 本机验证记录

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

- 固定基座高度 1.20 m，悬空、无物理地面。500 Hz 采样，默认 0.1–4 Hz 线性扫频 20 秒，前后各静止 1 秒。默认指令延时 10 步为人为注入的 20 ms，编码器偏置为 0。
- 使用 T800 Pro 的 URDF 力矩和速度限值及相应负载模型及 MJCF armature。扫频 PD、阻尼和摩擦初值、拟合边界沿用 S800 实验。单独扫髋俯仰时，髋外展和旋转用 T800 Pro 站立增益保持。单独扫髋旋转时，髋俯仰和外展用站立增益保持。单独扫膝时保留膝扫频增益与低踝增益。
- 正向单扫 `hip_pitch`、`hip_yaw` 的范围和频率见支架复测预演。`hips` 的髋外展中心为 ±0.32 rad，`knee_pitch` 的幅值为 0.40 rad。
- 腿部和全身采集检查目标及仿真响应的跨腿包围盒间隙、离地高度和腿部限位。默认间隙 2 cm，包含相邻帧中点。检查不能覆盖整机、自碰撞或真机入场路径。除上述共用支架的两组外，T800 Pro 支架仿真需用 `--fixture_plan` 指定几何。
