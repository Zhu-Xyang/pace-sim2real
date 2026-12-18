# S800 真机数据拟合 · PACE + SPI

所有关节共用 [fit_spi.py](../scripts/pace/fit_spi.py)。在项目根目录使用安装好 PACE 和 Isaac Lab 的 Python 环境。默认无界面运行。输入可以是采集目录或导出的完整 `.pt` 文件。

## 用现有数据拟合

先用 `--check` 检查数据、关节、先验和并行环境数。该选项只用 CPU，去掉后会启动拟合。

```bash
python scripts/pace/fit_spi.py --check --data data/s800_real/*_hip_roll_low_kp data/s800_real/*_hip_roll_high_kd
```

同一关节有多份记录时，在 `--data` 后依次列出。所有训练记录共享一套电机参数，仿真使用各自的全身指令、PD 增益及初始状态。下面的命令用两份 Hip Roll 数据联合拟合，保留第三份做全程回放。后者是同波形、不同增益的验证，历史全程几何间隙检查未通过，解读误差时需要同时查看检查结果。

```bash
python scripts/pace/fit_spi.py \
  --data data/s800_real/*_hip_roll_low_kp data/s800_real/*_hip_roll_high_kd \
  --validate data/s800_real/*_hip_roll_scale_90_hang
```

换成其他关节只需要改输入。第一条使用膝关节记录的全部激励关节，第二条从两份手臂记录中只辨识双侧肘屈伸，并留出另一份完整记录。

```bash
python scripts/pace/fit_spi.py --data data/s800_real/*_knee_scale_50
python scripts/pace/fit_spi.py --data data/s800_real/*_arm_scale_20 data/s800_real/*_arm_scale_25 \
  --joint elbow_pitch --validate data/s800_real/*_4676_arm
```

| 选项 | 用途 |
|---|---|
| `--joint` | 默认自动选择录制时的激励关节。可填 `elbow_pitch`、`J16_ELBOW_PITCH_L` 或逗号分隔的多个类型或全名。 |
| `--validate` | 可选的留出记录。不会进入优化。没有留出数据时只报告训练记录的连续回放误差。 |
| `--warm-start` | 指定 PACE 完整参数张量，如以往的 `historical_best_params.pt` 或本工具的 `best.pt`。需保证关节顺序一致。省略时从 `data/priors/` 选对应 XML 先验。 |
| `--delay-mode` | `torque`（默认）延迟 PD 后的限幅力矩，`command` 延迟 PD 前的目标指令。拟合和自动验证使用同一模式。 |
| `--delay-ms` | 默认固定为 10 ms，覆盖输入张量最后一维。启用自由搜索时该值为初值。 |
| `--free-delay` | 将一个全局延迟加入 CMA-ES，与选中关节的电机参数一起辨识。范围 0–50 ms，分辨率 1 ms。 |
| `--full-weight W` | 启用完整扫频覆盖和按时间均衡计分。W 是整段 MSE 的权重，取 0 到 1。省略此选项可复现旧版纯分段方法。 |
| `--clips`、`--horizon-ms` | 默认每份记录 64 个窗口，时长在 50–2000 ms 之间分层均匀抽取。可用 `--horizon-ms 500 500` 固定窗口。 |
| `--iterations`、`--population` | 默认 100 代、每代 32 个候选。使用分段时并行环境数为种群数 × 训练记录数 × 窗口数。 |
| `--probe` | 仅用初始参数计算指定的损失，不更新参数。需要 Isaac Lab。 |
| `--output` | 可指定新目录，默认写到 `logs/pace/spi/<关节类型>_<时间>/`，保留历次结果。 |

22 自由度腿部模型支持髋、膝、踝的六类单关节扫频。26 自由度手臂模型默认拟合双侧 10 个肩肘关节，四个腕关节按记录保持。两类模型分开运行。所选关节必须在所有输入记录中都受到激励。手臂原始目录还需要保留用于核对采集完成状态的 `status.yaml`。中断、截断、重复采集和不同关节表的混合输入会报错。

## 整段与分段混合拟合

例如只拟合 High Kd，Low Kp 和 High Kp 在拟合结束后单独验证。去掉 `--check` 才开始优化。

```bash
python scripts/pace/fit_spi.py --check --joint hip_roll \
  --data data/s800_real/chirp_1795764620485501818_3070_hip_roll_high_kd \
  --validate data/s800_real/chirp_1795765000649766666_3531_hip_roll_low_kp \
             data/s800_real/chirp_1795764238602810761_2467_hip_roll_high_kp \
  --iterations 200 --full-weight 0.5 --clips 64 --horizon-ms 50 2000
```

每一代对同一批候选参数分别回放整条记录和多个窗口，按指定权重加权两个位置 MSE，最后才开方显示角度。整段从首帧位置、零速度开始，包含首尾静止期，中间不重置。分段只给扫频区间计分。每个采样时刻的权重相同，同一时刻的各窗口预测平分该权重。窗口起点对齐 PD 时钟，最长窗口放在末尾，遇到缺口时延长相应窗口。上述三条记录的计分区间均为第 200 到 4199 帧（从零计数），共 4000 帧。

指定 `--full-weight 0` 可单测均衡分段，指定 `--full-weight 1` 可单测整段。启用此选项时各训练记录须有相同扫频区间，窗口数量、时长和静止期须能覆盖全部帧并重建延迟历史。条件不足时检查会报错。验证记录不受训练窗口的限制。混合模式复用仿真场景，每代多运行一次连续回放。

## Step 4.1　指令延迟与力矩延迟

复用上面的单工况示例，设置 `--full-weight 0 --delay-mode command --delay-ms 10 --iterations 200 --population 32 --seed 331`。其余两条记录只用于验证。与 `logs/pace/spi/hip_roll_balanced_200` 下的同名工况对照。每次只改变延迟位置和输出目录，使用相同的 XML 先验和窗口计划。

两种模式都以 1 ms 更新一个队列，以 2 ms 更新 PD，以 5 ms 更新目标并采样。指令模式使用过去的目标和当前反馈，PD 输出直接保持到下一次更新。5 ms 时发布的目标延迟 10 ms 后在 15 ms 到达，下一个 PD 更新时刻为 16 ms。分段重启用窗口之前的记录恢复历史。连续回放的起点之前没有记录，延迟队列以第一条可用输入填充。

每次拟合的 `config.json` 会保存 `timing.delay_mode`。单独的 `best.pt` 只保存参数值和延迟数值，重新回放时要显式匹配延迟模式。旧的 Hip Roll 专项批量回放程序固定使用力矩延迟，不能直接用它评价指令延迟结果。优先比较各次自动生成的 `validation.csv`。

## Step 4.2　自由延迟对照

在 Step 4.1 的相同工况、窗口和先验下追加 `--free-delay`。分别指定 `--delay-mode torque` 和 `--delay-mode command`。每次只有一个延迟生效，双侧 Hip Roll 共用该值。每个工况单独拟合 200 代，另外两份记录只做连续验证。例如先检查 High Kp 的指令延迟组。

```bash
python scripts/pace/fit_spi.py --check --joint hip_roll \
  --data data/s800_real/chirp_1795764238602810761_2467_hip_roll_high_kp \
  --validate data/s800_real/chirp_1795765000649766666_3531_hip_roll_low_kp \
             data/s800_real/chirp_1795764620485501818_3070_hip_roll_high_kd \
  --delay-mode command --free-delay --delay-ms 10 --iterations 200 \
  --population 32 --seed 331 --full-weight 0 --clips 64 --horizon-ms 50 2000
```

每个窗口预加载之前 50 ms 的历史，候选参数各自取整到毫秒后使用对应的队列深度。优化器初始延迟尺度为 5 ms。连续验证使用历史最优参数及其延迟。自由辨识时 `config.json` 的 `delay_ms` 仅记录初值，查看最终结果用 `parameters.csv`。每代的 `history.csv` 包含当代最佳的 `delay_ms` 和历史最佳的 `best_delay_ms`。

## 进度与输出

终端会打印本次输出目录。查看其中的 `status.txt` 或 `history.csv` 跟踪进度。历史最优的选中关节参数写入 `parameters.csv`，完整 PACE 物理参数张量写入 `best.pt`，关节顺序和窗口计划写入 `config.json`。训练结束后自动从每份记录的第一帧开始连续回放，输出 `validation.csv`。比较时区分 `train` 与 `held_out`。腿部的几何列是保守的包围盒筛查，不能直接判定真机接触。

`history.csv` 的 `rmse_deg`、`clip_deg`、`full_deg` 对应当代综合评分最优的同一候选，未启用的分项留空。`best_deg` 和 `best_generation` 为历史最佳综合误差及其代数。比较不同方法时使用 `validation.csv` 中相同记录的连续回放误差。

仿真沿用 1000 Hz 物理、500 Hz PD、200 Hz 实测指令和反馈。每段重新写入实测位置与速度并重建延迟队列，逐帧计算关节位置均方误差。各记录等权。每个选中的关节有独立的 Armature、Viscous、Friction 和 Bias，其他关节保留先验。旧版分段对各窗口的有效帧等权，记录时长不同时取共同的有效时间范围。全程验证按各自原始长度计分。

## 历史实验

高低增益、延迟、FIM 和 IDTD 轨迹搜索均保留在 [Hip Roll 实验归档](../scripts/pace/experiments/hip_roll/README.md)。当前拟合直接使用真机数据，不需要先跑这些实验。
