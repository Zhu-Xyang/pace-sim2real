"""S800 upper-limb delay comparison. The fourth recording is validation only."""
import hashlib
import math

import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from wrist_diagnostic import configure, WRISTS

PRIOR = ROOT / "data/priors/arms_wrist26_unfitted_xml.pt"
SOURCES = {
    "scale20": "1793955352628295479_3311_arm_scale_20",
    "scale25": "1794225874866166321_1560_arm_scale_25",
    "scale50": "1794368469091108846_1710_arm_scale_50",
}
HOLDOUT = "nov18_3hz"
TARGETS = {**SOURCES, HOLDOUT: "1794987544464622149_4676_arm"}


def load_arms(cfg):
    data = {}
    for key, uid in TARGETS.items():
        path = ROOT / f"data/s800_real/chirp_{uid}/pace_arms_command_wrist26.pt"
        d = torch.load(path, map_location="cpu", weights_only=True)
        rec, quality = d["experiment"], d["quality"]
        status = path.with_name("status.yaml").read_bytes()
        if (b"result: complete" not in status.splitlines()
                or hashlib.sha256(status).hexdigest() != quality["source_sha256"]["status.yaml"]
                or quality.get("partial_diagnostic") or not quality["pre_step_state"]
                or quality["export_profile"] != "wrist_hold_26dof" or len(d["time"]) != 4400
                or rec["runtime_simulation"] is not False or "gt" in d or rec["group"] != "arms"
                or rec["physics_dt"] != .005 or rec["decimation"] != 1):
            raise ValueError(f"Unexpected recording: {path}")
        if not data:
            wi = d["joint_names"].index(WRISTS[0])
            configure(cfg, float(rec["kp"][wi]), float(rec["kd"][wi]))
        names = cfg.sim2real.joint_order
        ix = [i for i, name in enumerate(names) if "SHOULDER_" in name or "ELBOW_" in name]
        if (names != d["joint_names"] or len(ix) != 10 or set(d["excited"]) != {names[i] for i in ix}
                or not (rec["f1_per_joint"][ix] == (3 if key == HOLDOUT else 4)).all()):
            raise ValueError(f"Unexpected arm sweep: {path}")
        d["recording_path"] = str(path)
        data[key] = d
    return data, ix


def publish_arms(out, generation, best, joint_deg, ix, names, timing, cells, table, atomic):
    """Report per-joint parameters, replays and cross-condition dispersion."""
    params, cross, by_joint = [], [], []
    lines = [f"# S800 双臂 · Step 2.5 · 第 {generation} 代", "",
             "每次联合拟合两侧肩肘 10 个关节，共享一个力矩延迟。腕部不计分。",
             "三份 4 Hz 扫频记录的幅值、增益及腕部控制条件有差异。11 月 18 日的 3 Hz 记录只用于验证。", "",
             "|实验|来源|最佳代|延迟 ms|拟合 °|20 回放 °|25 回放 °|50 回放 °|3 Hz 验证 °|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    n = len(names)
    for j, (case, source) in enumerate(cells):
        score, best_gen, p = best[j]
        fit = math.degrees(math.sqrt(score / len(ix)))
        base = dict(case=case, source=source, generation=generation, best_generation=best_gen,
                    delay_ms=round(p[-1].item()), fit_deg=fit)
        for col, idx in enumerate(ix):
            params.append(dict(**base, joint=names[idx], armature=float(p[idx]), viscous=float(p[n+idx]),
                               friction=float(p[2*n+idx]), bias=float(p[3*n+idx])))
            if joint_deg is not None:
                by_joint.append(dict(**base, joint=names[idx], **dict(zip(TARGETS, joint_deg[j,:,col].tolist()))))
        values = ["—"] * len(TARGETS)
        if joint_deg is not None:
            rms = joint_deg[j].square().mean(-1).sqrt().tolist()
            cross.append(dict(**base, **dict(zip(TARGETS, rms))))
            values = [f"{v:.5f}" for v in rms]
        lines.append(f"|{case}|{source}|{best_gen}|{base['delay_ms']}|{fit:.5f}|" + "|".join(values) + "|")
    spread = []
    for case in dict.fromkeys(c for c, _ in cells):
        for i in ix:
            block = [r for r in params if r["case"] == case and r["joint"] == names[i]]
            for key in ("armature", "viscous", "friction"):
                values = [r[key] for r in block]
                spread.append(dict(case=case, generation=generation, joint=names[i], parameter=key,
                                   minimum=min(values), maximum=max(values), range=max(values)-min(values)))
    table(out/"parameters.csv", params)
    table(out/"spread.csv", spread)
    if cross:
        table(out/"cross_deg.csv", cross)
        table(out/"cross_joint_deg.csv", by_joint)
    lines.extend(["", timing, "", "回放误差为位置 RMSE。各关节参数和误差见 parameters.csv 和 cross_joint_deg.csv。"])
    atomic(out/"report.md", "\n".join(lines)+"\n")
