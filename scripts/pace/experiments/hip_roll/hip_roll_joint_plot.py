"""Plot the offline Hip Roll waveform / PD crossover from saved validation data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import numpy as np


LABELS = ("fixed", "fixed_at_joint", "joint_at_fixed", "joint")
NAMES = ("固定组基准", "只换增益", "只换轨迹", "同时更换")
METRICS = ("arm", "visc", "friction")
TITLES = ("惯量", "黏性阻尼", "库仑摩擦")
INK, MUTED, GRID = "#143449", "#526a7b", "#dbe6e9"
COLORS = ("#416492", "#96601d", "#7b5895", "#007d70")
CJK = Path("/usr/share/fonts/opentype/noto")


def read_designs(out):
    with np.load(out / "designs.npz") as d:
        labels = list(d["labels"].astype(str))
        if len(set(labels)) != len(labels):
            raise ValueError("Duplicate trajectory labels")
        idx = [labels.index(k) for k in LABELS]
        waves = d["commands"][idx].astype(float)
        gains = d["gains"][idx].astype(float)
    if waves.shape != (4, 4400) or gains.shape != (4, 2):
        raise ValueError("Expected 4400 samples and one Kp/Kd pair per design")
    if not (np.isfinite(waves).all() and np.isfinite(gains).all()):
        raise ValueError("Nonfinite waveform or gain")
    np.testing.assert_allclose(waves[[0, 2]], waves[[1, 3]])
    np.testing.assert_allclose(gains[[0, 1]], gains[[2, 3]])
    return waves, gains


def paired_ratios(path):
    """Ratio first, then summarize over common anchor, delay and step tuples."""
    data = {k: {} for k in LABELS}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["label"] not in data:
                continue
            key = (r["anchor"], float(r["delay_ms"]), float(r["scale"]))
            block = data[r["label"]]
            if key in block:
                raise ValueError(f"Duplicate row for {r['label']} {key}")
            block[key] = [float(r[m]) for m in METRICS]
    keys = sorted(data["fixed"])
    if len(keys) != 18 or any(sorted(block) != keys for block in data.values()):
        raise ValueError("Need 18 matched anchor / delay / step combinations per design")
    dims = [len(set(col)) for col in zip(*keys)]
    if dims != [3, 2, 3]:
        raise ValueError(f"Expected 3 anchors, 2 delays and 3 step sizes, got {dims}")
    values = np.array([[data[label][k] for k in keys] for label in LABELS])
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Conditional information must be positive for ratio plots")
    return values / values[:1]


def render_grid(out):
    """Display the preselected discrete gain sweep with the search screen applied."""
    with (out / "gain_grid.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    kp = sorted({float(row["kp"]) for row in data}, reverse=True)
    kd = sorted({float(row["kd"]) for row in data})
    labels = ("previous", "fixed", "joint")
    titles = ("上轮 IDTD 轨迹", "本轮固定组轨迹", "本轮联合组轨迹")
    values = np.full((3, len(kp), len(kd)), np.nan)
    seen = set()
    for row in data:
        key = (labels.index(row["label"]), kp.index(float(row["kp"])), kd.index(float(row["kd"])))
        if key in seen or row["feasible"] not in ("True", "False"):
            raise ValueError("Invalid gain grid row")
        seen.add(key)
        if row["feasible"] == "True":
            values[key] = float(row["score"])
    if len(seen) != 45 or values.shape != (3, 5, 3) or not np.isfinite(values).any():
        raise ValueError("Incomplete PD sweep")
    font = FontProperties(fname=CJK / "NotoSansCJK-Regular.ttc")
    bold = FontProperties(fname=CJK / "NotoSansCJK-Bold.ttc")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.9))
    fig.subplots_adjust(left=.066, right=.97, bottom=.215, top=.74, wspace=.24)
    fig.text(.033, .914, "同一条轨迹，改变 Kp 和 Kd 后的综合得分", color=INK,
             fontproperties=bold, fontsize=20)
    fig.text(.033, .846, "以高 Kp 下的上轮 IDTD 轨迹为 0 分。青色表示提升，棕色表示下降，灰色表示未通过搜索初筛。",
             color=MUTED, fontproperties=font, fontsize=12)
    cmap = LinearSegmentedColormap.from_list("scores", ["#964924", "#fffaf0", "#00796d"])
    cmap.set_bad("#e5ebef")
    lim = max(.1, np.nanmax(np.abs(values)))
    for ax, v, title in zip(axes, values, titles):
        ax.imshow(v, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
        ax.spines[:].set_visible(False)
        ax.set(xticks=range(len(kd)), xticklabels=[str(x) for x in kd],
               yticks=range(len(kp)), yticklabels=[f"{x:.0f}" for x in kp])
        ax.tick_params(axis="both", length=0, colors=MUTED, pad=6)
        ax.set_ylabel("Kp", rotation=0, labelpad=12, color=INK)
        ax.set_xlabel("Kd", color=INK)
        ax.set_title(title, fontproperties=bold, fontsize=14, color=INK, pad=10)
        for (i, j), x in np.ndenumerate(v):
            val = "—" if np.isnan(x) else ("0.00" if abs(x) < .005 else f"{x:+.2f}")
            ax.text(j, i, val, ha="center", va="center", fontsize=12,
                    color="white" if abs(x) > .61 * lim else INK)
    fig.text(.033, .048, "仅使用高 Kp 辨识参数，取 8 ms 和 10 ms 中较低的得分。格点用于分析增益影响，未参加候选重选。",
             color=MUTED, fontproperties=font, fontsize=11)
    fig.savefig(out / "gain_grid.png", dpi=150)
    plt.close(fig)


def render(out):
    waves, gains = read_designs(out)
    ratio = paired_ratios(out / "validation.csv")
    with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        status = {row["label"]: int(row["screen_pass"]) for row in csv.DictReader(f)}
    passed = np.array([status[k] for k in LABELS])
    lo, med, hi = np.quantile(ratio, [0, .5, 1], axis=1)
    font = {key: FontProperties(fname=CJK / f"NotoSansCJK-{key}.ttc")
            for key in ("Regular", "Bold")}

    fig = plt.figure(figsize=(15, 9.6), facecolor="white")

    def note(x, y, value, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, value, ha=align, va="center", color=color, fontsize=size,
                 fontproperties=font["Bold" if bold else "Regular"])

    def axis(rect):
        ax = fig.add_axes(rect)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, labelcolor=MUTED, pad=6)
        ax.set_axisbelow(True)
        return ax

    note(.045, .95, "S800   /   Hip Roll     轨迹与 PD 增益联合优化", 21, bold=True)
    note(.956, .95, "离线仿真    ·    22 s    ·    指令 200 Hz", 12, MUTED, align="right")
    note(.045, .899, "左侧关节的目标位置相对中心角 0.37 rad 的偏移，右侧采用镜像指令。两组使用相同的时间和角度刻度。", 12, MUTED)
    t = np.arange(waves.shape[1]) / 200
    for k, (r, label) in enumerate(((0, "固定增益组"), (3, "联合优化组"))):
        y = .732 - k * .145
        note(.045, y+.10, label, 14, COLORS[r], True)
        for j, symbol in enumerate(("Kp", "Kd")):
            note(.045, y+.061-.031*j, symbol, 11, MUTED)
            note(.078, y+.061-.031*j, f"{gains[r,j]:.3f}".rstrip("0").rstrip("."), 11)
        ax = axis([.196, y, .758, .124])
        ax.set(xlim=(0, 22), ylim=(-.30, .30), xticks=np.arange(0, 23, 2),
               yticks=[-.2, 0, .2], yticklabels=["−0.2", "0", "0.2"])
        ax.grid(color=GRID, lw=.75)
        ax.axhline(0, color="#adc4ce", lw=.8)
        ax.set_ylabel("rad", color=MUTED, labelpad=8)
        ax.tick_params(labelbottom=k == 1)
        ax.plot(t, waves[r]-.37, lw=1.6, color=COLORS[r])
    note(.974, .566, "秒", 10, MUTED)

    note(.045, .504, "更换轨迹和增益后，条件信息量如何变化？", 16, bold=True)
    note(.955, .504, "相对固定组的倍数    ·    大于 1 表示信息增加", 11, MUTED, align="right")
    bottom, height = .139, .254
    for i, (label, color) in enumerate(zip(NAMES, COLORS)):
        y = bottom + (3.5-i)*height/4
        note(.045, y+.009, label, 12, color, True)
        note(.045, y-.013, f"通过 {passed[i]}/6", 9.5, MUTED if passed[i]==6 else "#a44220")
        note(.141, y, "固定组" if i < 2 else "联合组", 11, align="center")
        note(.205, y, "固定组" if i % 2 == 0 else "联合组", 11, align="center")
    for x, title in ((.141, "轨迹"), (.205, "增益")):
        note(x, .433, title, 11, MUTED, True, "center")

    # All three axes use the same reciprocal range so 2x and 0.5x are equidistant.
    extent = max(.6, float(np.abs(np.log2(ratio[passed > 0])).max()) * 1.10)
    tick = 2 ** np.floor(np.log2(extent))
    positions = [-tick, 0, tick]
    for j, title in enumerate(TITLES):
        left, width = .25 + j*.244, .210
        ax = axis([left, bottom, width, height])
        note(left+width/2, .433, title, 13, INK, True, "center")
        ax.set(xlim=(-extent, extent), ylim=(-.5, 3.5), yticks=[],
               xticks=positions, xticklabels=[f"{2**p:.3g}×" for p in positions])
        ax.axvline(0, ls=(0, (3, 3)), lw=1, color="#879faa")
        for i, color in enumerate(COLORS):
            mn, mid, mx = lo[i, j], med[i, j], hi[i, j]
            y = 3-i
            if not passed[i]:
                ax.text(0, y, "未通过检查", color=MUTED, fontsize=11, fontproperties=font["Regular"],
                        ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none"))
                continue
            ax.plot(np.log2([mn, mx]), [y+.14, y+.14], color=color, lw=2.5,
                    alpha=.68, solid_capstyle="round")
            ax.scatter(np.log2(mid), y+.14, s=57, color=color, edgecolor="white", lw=.75, zorder=3)
            val = f"{mid:.2f}×"
            if i:
                val += f"    [{mn:.2f}, {mx:.2f}]"
            ax.text(0, y-.20, val, color=color, fontsize=10.5, ha="center", va="center")
    note(.045, .064, "每组在相同模型、延迟和差分步长下与固定组逐一配对，共 18 对。圆点为配对比值的中位数，横线和方括号表示最小值至最大值。", 11, MUTED)
    note(.045, .031, "通过数为 3 套模型 × 2 种延迟下的综合检查结果。固定组在一个工况的外展角略低于下限。零通过的组合不展示信息量。", 10, MUTED)
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)


def render_final(out):
    """Plot the selected local design and all paired comparisons with prior IDTD."""
    best = json.loads((out / "best.json").read_text())
    name = best["label"]
    with np.load(out / "designs.npz") as d:
        labels = list(d["labels"])
        waves = d["commands"][[labels.index("previous"), labels.index(name)]]
    with (out / "ratios.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] == name and r["reference"] == "previous"]
    assert len(rows) == 18 and best["pass_count"] == 6
    values = np.array([[float(r[k])*100 for r in rows] for k in METRICS])
    font = FontProperties(fname=CJK / "NotoSansCJK-Regular.ttc")
    bold = FontProperties(fname=CJK / "NotoSansCJK-Bold.ttc")
    fig = plt.figure(figsize=(12, 6.25), facecolor="white")
    fig.text(.05, .906, "S800 Hip Roll     /     局部复核入选轨迹", fontsize=19,
             fontproperties=bold, color=INK)
    fig.text(.95, .909, f'Kp  {float(best["kp"]):g}      Kd  {float(best["kd"]):g}      6/6  通过',
             fontsize=13, fontproperties=bold, color=COLORS[-1], ha="right")
    ax = fig.add_axes([.092, .547, .855, .268])
    t = np.arange(4400)*.005
    for wave, color, title in zip(waves, ("#8199b0", COLORS[-1]), ("上轮默认 IDTD", "本轮入选轨迹")):
        ax.plot(t, wave-.37, color=color, label=title, lw=1.75)
    ax.set(yticks=[-.2, 0, .2], ylim=(-.29, .29), xticks=np.arange(0, 23, 2), xlim=(0, 22))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=.7)
    ax.tick_params(length=0, labelcolor=MUTED, pad=5)
    ax.set_ylabel("rad", color=MUTED)
    ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.0), ncol=2, frameon=False, prop=font)
    fig.text(.05, .841, "左侧指令相对中心角 0.37 rad 的偏移，右侧镜像", color=MUTED, fontproperties=font)
    fig.text(.96, .51, "s", color=MUTED)
    fig.text(.05, .428, "条件信息量相对上轮的变化", fontsize=14, fontproperties=bold, color=INK)
    fig.text(.948, .428, "上轮为 100%    ·    每项 18 个配对", ha="right", color=MUTED, fontproperties=font)
    for i, (v, title) in enumerate(zip(values, TITLES)):
        x = .05+i*.31
        lo, mid, hi = np.quantile(v, [0., .5, 1.])
        fig.text(x, .342, title, color=INK, fontproperties=bold, fontsize=12)
        fig.text(x, .243, f"{mid:.1f}%", color=COLORS[-1], fontsize=26, weight="bold")
        fig.text(x, .172, f"范围   {lo:.1f}% – {hi:.1f}%", fontproperties=font, color=MUTED, fontsize=11)
    fig.text(.05, .062, "按模型、延迟和差分步长逐一配对，展示比值的中位数与范围。结果来自离线仿真，真机精度仍待验证。",
             fontproperties=font, color=MUTED, fontsize=10)
    fig.savefig(out / "selected.png", dpi=136)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    render(out)
    if (out / "gain_grid.csv").exists():
        render_grid(out)
    if (out / "refine" / "best.json").exists():
        render_final(out / "refine")
