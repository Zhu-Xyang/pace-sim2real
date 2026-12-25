# T800 Pro 维修前后对照

[交互清单与对比表](../t800pro_experiments.html#maintenance) · [维修前 22 轴参数与 FIM](pre_axes.csv) · [13 份实录索引](recordings.csv) · [三组旧 IDTD 候选](pre_idtd.csv)

[12 月 25 日维修后环路整形](loop_shaping/README.md) · [查看交互曲线](../t800pro_experiments.html#loop-shaping) · 覆盖 11 对关节。9 对有维修后完整拟合，09 和 10-80 暂用维修前参数预估。复采固定原波形，仅更换被扫轴 PD。优先核对肩 Yaw。

[12 月 23 日维修后实录与拟合清单](post_20261223.md) · 4 组 Chirp 和 3 组 IDTD 均已完成 200 代，02 Wide 也已完成。

[肩部维修前后对照与 FIM](shoulders_20261223.md) · 01 / 02 均完成 200 代。右 Yaw 的等效阻力变化最值得复核，Roll 双侧拟合惯量同向下降。旧 IDTD 候选在新参数上的复核单列待办。

[12 月 25 日研究记录 · 扫频与策略 PD、减速器、左髋维修与训练频带](control_to_policy/README.md) · [22 轴增益](control_to_policy/gains.csv) · [左髋做功](control_to_policy/hip.png) · [A1 目标角频谱](control_to_policy/policy.png)

[肩 Yaw 时频交互图](shoulder_yaw_response/index.html) · [读图与复核](shoulder_yaw_response/README.md) · 12 月 25 日复核，右肩相位滞后增加，2.8 Hz 激励下 PACE 低估三次谐波。

[12 月 24 日踝部补采](post_20261224.md) · [晚间下肢 IDTD](idtd_20261224.md) · 基础 Chirp 6/6，IDTD 7/9，耦合 Chirp 0/4。剩余项目见[采集清单](../../logs/t800pro_real/post_20261224/checklist.csv)。

本次维修更换右 Shoulder Yaw 和左 Hip Pitch 电机。右臂从 Shoulder Roll 卸下，右 Shoulder Roll 列为拆装复核。其余关节暂时保留原结论，若发现校零、线束、负载或跟踪出现变化再扩大范围。维修日期、换件具体范围和校准记录待现场补录。

## 先读维修前基线

维修前实录来自 2026-12-20 和 21 日。采用 500 Hz、双侧同名关节同时激励、拆手保腕、22 秒各 11,000 帧。以原始搜索范围、自由 Bias ±0.1 rad、Torque Delay 和前 200 代历史最优为准。表中误差为左右合计的整段拟合 RMSE，延迟也由一对关节共享。原始日与拟合日志日期可以不同。

| 复测范围 | 参考侧 | 原始 Chirp A（Kp / Kd，频率上限） | 代次 | RMSE | 延迟 | 待复核候选 |
|---|---|---|---:|---:|---:|---|
| 右 Shoulder Yaw 换件 | 左 | 90 / 0.4，4 Hz | 198 | 0.21803° | 6 ms | C · CR24 |
| 右 Shoulder Roll 拆装 | 左 | 90 / 5.943，4 Hz | 194 | 0.14579° | 8 ms | C · CR24，仅诊断 |
| 左 Hip Pitch 换件 | 右 | 240 / 22.8458，1.75 Hz | 196 | 0.16091° | 8 ms | B · BF21 |

- **右 Shoulder Yaw** 的旧 Bias 接近 −0.1 rad。每 0.01 rad 偏移只产生约 0.00015° 的独立响应。先核对零位、D405 安装及走线，保留固定零偏或标定先验对照。单凭贴边或复测后的变化无法判断磨损。
- **右 Shoulder Roll** 的旧记录在 6.644 s 附近出现连续 15 步反馈重复，约 30 ms。完整采集不等于反馈有效。复采先排查三轴刷新，旧数值只供诊断。即使复测变好，也不能把改善全部归给拆装。
- **左 Hip Pitch** 旧惯量约 0.49999，已触及搜索上界。A 的上限为 1.75 Hz，惯量独立响应约 0.00116°。旧 B 保持原 PD，阻尼、摩擦条件信息分别约为 A 的 134% 和 166%。左髋换件后，还要用新左髋参数复核坐姿 Knee 全程，特别检查髋保持误差、扭矩、支架净空和回程。原仿真只覆盖 43 秒内层流程，SDK 新增的 54 秒完整模式还缺编译和闭环验证。
- **其他关节**的判断见 22 轴表最后一列。Hip Roll 也存在反馈重复。踝部仍按原计划改进激励和保持方案，不能将此前入场问题归为磨损。Hip Yaw 和 Ankle Pitch 各有一份中止实录，均排除在拟合基线之外。

## 整理和比较

1. 在交互清单的“维修前后对照”中填入现场条件、采集编号、部署版本和异常。使用同一原版 A 复采，分别记录双方，保留原始轨迹与 43 轴增益。尽量匹配温度、支架、负载、控制器和走线。三组原始实录的 trajectory.csv 与归档 SDK 基线逐字节一致，full_kp、full_kd 及关节顺序也已核对。
2. 新数据按实际日期与独立批次保存。建议以 `logs/t800pro_real/post_YYYYMMDD/`、`data/t800pro_real/YYYYMMDD/`、`logs/pace/t800pro_real_YYYYMMDD/` 和 `docs/reports/t800pro_real/post_YYYYMMDD/` 区分原始、导出、拟合、报告。同日多批再加序号。保存实录文件夹名、SHA256、拟合运行目录和历史最优代次。历史分析脚本可能使用固定日期、固定输出路径，重跑前先指向新批次。
3. 先用旧参数回放新 A，再按同预算拟合新 A。交互表中分别填入维修侧和参考侧，差值为维修后减维修前。参考侧可用来观察共同漂移，同一台机器上的参考侧并非完全独立的对照。结合重复性、换件记录和校零解释变化。
4. 新参数下重算左右独立 4×4 FIM，8×8 仅检查跨侧耦合。pre_axes.csv 的 independent_deg 为 1× 差分下按参考扰动计算的独立响应，单位为度。关节对的延迟和误差为方便筛选在左右行重复记录。宽边界和固定 Bias 试验单独看，勿与此表混用。
5. 在**同一套维修后模型**上分别回放原版 A 和旧候选。B 保留原 PD，C 使用配套增益。pre_idtd.csv 中四项比值以 1 为基准，HTML 转为以 100% 为基准，变化单位为百分点。复核分侧结果、五档步长、相邻延迟及跟踪、速度、扭矩、限位。仍有收益且通过复核的候选继续保留，有退化再局部优化。实机验证时，也要用维修后同期 A 与候选作比较。
6. 表格输入自动保存在浏览器，使用“保存副本”或 JSON 备份保存备注、进度及数值。“导出三组对比 CSV”用于分析。已采集部分维修后数据，空格表示结果待补。

## 查找原件

[本机独立快照](../../data/t800pro_real/maintenance/pre_20261220_21/) 中的路径与仓库内原路径对应。历史文件保留原内容，后续回查时以带日期的快照为准。

- [维修前清单](../../data/t800pro_real/maintenance/pre_20261220_21/docs/t800pro_experiments.html) 保存当时文档内置内容，浏览器里的个人备注仍在原清单的本地存储中。
- [原始记录](../../data/t800pro_real/maintenance/pre_20261220_21/logs/t800pro_real/) 与 [PACE 导出](../../data/t800pro_real/maintenance/pre_20261220_21/data/t800pro_real/) 可通过 recordings.csv 的相对路径定位。中止记录不关联 PT 或拟合。
- [拟合审计](../../data/t800pro_real/maintenance/pre_20261220_21/docs/reports/t800pro_real/p0_20261222/audit.csv)、[历史最优参数](../../data/t800pro_real/maintenance/pre_20261220_21/docs/reports/t800pro_real/fim_step51/anchors.csv)、[分侧 FIM](../../data/t800pro_real/maintenance/pre_20261220_21/docs/reports/t800pro_real/fim_step51/columns.csv)、[IDTD 原始对照](../../data/t800pro_real/maintenance/pre_20261220_21/docs/reports/t800pro_real/idtd_batch/summary.csv)、[部署候选](../../data/t800pro_real/maintenance/pre_20261220_21/sdk/) 均已留存。旧报告中的历史建议以当时机况为背景。
- [文件清单](../../data/t800pro_real/maintenance/pre_20261220_21/inventory.csv) 包含 832 个文件，约 1.86 GB。保留 SDK 候选所引用的预演输入。另有 [690 个未复制的 IDTD 中间数组](../../data/t800pro_real/maintenance/pre_20261220_21/intermediate_files_not_copied.csv) 留在原路径。快照在本机 data 下，Git 忽略此目录，不能代替异机备份。

在快照目录中运行 `sha256sum -c --quiet SHA256SUMS` 可验证归档完整性。
