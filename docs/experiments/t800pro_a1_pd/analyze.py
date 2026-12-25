"""Validate and summarize replay.py outputs. Times refer to post-step reference frames."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ("implicit_200", "implicit_500", "explicit_200", "explicit_500")


def load(mode, feedback):
    with np.load(ROOT / "traces" / f"{mode}_{feedback}.npz") as f:
        return dict(f)


def rms(a):
    return np.sqrt(np.mean(np.square(a, dtype=np.float64)))


def first(mask):
    hits = np.flatnonzero(mask)
    return (hits[0]+1)/50 if len(hits) else ""


def save(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k,v in row.items()})


def analyze():
    ref = load(MODES[0], "closed")
    summary, frames, joints = [], [], []
    for feedback in ("closed", "fixed"):
        for mode in MODES:
            d = load(mode, feedback)
            for key in ("frame", "names", "reference", "initial"):
                np.testing.assert_array_equal(d[key], ref[key])
            assert not d["reset"].any()
            if feedback == "fixed" and mode == "implicit_200":
                np.testing.assert_array_equal(d["q"], ref["q"])
            for key in ("actions", "target"):
                end = None if feedback == "fixed" else 1
                np.testing.assert_array_equal(d[key][:end], ref[key][:end])
            err = np.rad2deg(d["q"] - ref["reference"])
            gap = np.rad2deg(d["q"] - ref["q"])
            z, yaw = np.abs(d["dz"]), np.abs(d["yaw"])
            xy_cm = np.sqrt(np.maximum(d["anchor_m"]**2-z**2, 0))*100
            summary.append(dict(
                feedback=feedback, mode=mode, rmse_deg=rms(err), body_mm=d["body_m"].mean()*1000,
                rmse_first_500ms_deg=rms(err[:25]), body_first_500ms_mm=d["body_m"][:25].mean()*1000,
                vs_A1_first_20ms_deg=rms(gap[:1]), vs_A1_first_100ms_deg=rms(gap[:5]),
                vs_A1_first_500ms_deg=rms(gap[:25]), max_abs_dz_cm=z.max()*100,
                mean_xy_cm=xy_cm.mean(), max_xy_cm=xy_cm.max(), final_xy_cm=xy_cm[-1],
                max_yaw_deg=np.rad2deg(yaw.max()), yaw_over_045rad_s=first(yaw>.45), z_over_25cm_s=first(z>.25),
                first_z_drop_50cm_s=first(d["dz"]>.50),
            ))
            for i,k in enumerate(d["frame"]):
                frames.append(dict(feedback=feedback,mode=mode,time_s=k/50,rmse_deg=rms(err[i]),
                                   vs_A1_deg=rms(gap[i]),body_mm=d["body_m"][i]*1000,
                                   abs_dz_cm=z[i]*100,xy_cm=xy_cm[i],yaw_deg=np.rad2deg(yaw[i])))
            for j, joint in enumerate(d["names"]):
                joints.append(dict(feedback=feedback,mode=mode,joint=joint,rmse_deg=rms(err[:,j]),
                                   rmse_first_500ms_deg=rms(err[:25,j]),vs_A1_first_100ms_deg=rms(gap[:5,j])))
    save("summary.csv",summary)
    save("frames.csv",frames)
    save("joints.csv",joints)


def plot():
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    font = fm.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(), "axes.unicode_minus":False,
                         "text.color":"#173347","xtick.color":"#405b70","ytick.color":"#405b70"})
    fig, (left, right) = plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={"width_ratios":[1.45,1]})
    fig.subplots_adjust(left=.065,right=.97,bottom=.15,top=.71,wspace=.19)
    fig.text(.055,.91,"T800 Pro   /   固定 A1 权重，切换 PD 与物理频率",size=16,weight="bold")
    colors = ["#1b4a88","#309ca4","#c44d2a","#a67819"]
    labels = ["隐式 200 Hz（A1）","隐式 500 Hz","显式 200 Hz","显式 500 Hz"]
    a1 = load(MODES[0], "closed")
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dee6ed",lw=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
    for key,c,label in zip(MODES, colors, labels):
        closed = load(key,"closed")
        fixed = load(key,"fixed")
        t = closed["frame"]/50
        left.plot(t,abs(closed["dz"])*100, color=c, label=label, lw=1.6)
        gap = np.rad2deg(fixed["q"] - a1["q"])
        right.plot(t[:25]*1000,np.mean(gap[:25]**2,axis=1)**.5,color=c,lw=1.8)
    left.axhline(25,color="#546276",ls="--",lw=1)
    left.text(7.7,26.5,"25 cm",ha="right",color="#546276")
    left.set(xlim=(0,7.8),ylim=(-2,100),xlabel="时间（s）")
    right.set(xlim=(0,500),xlabel="时间（ms）")
    left.set_title("策略闭环   /   基座高度绝对误差（cm）",loc="left",pad=11)
    right.set_title("固定 A1 指令   /   与 A1 的关节角差异（RMS，°）",loc="left",pad=11)
    fig.legend(*left.get_legend_handles_labels(),loc="center left",bbox_to_anchor=(.05,.83),ncol=4,frameon=False)
    fig.savefig(ROOT / "comparison.png",dpi=155)


if __name__ == "__main__":
    analyze()
    plot()
