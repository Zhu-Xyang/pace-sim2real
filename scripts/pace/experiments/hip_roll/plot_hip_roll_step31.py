"""Rebuild the Step 3.1 figures from the archived matrices and CSVs."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT

OUT = ROOT/"docs/reports/s800_real/hip_roll_step31_20261216"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
REG, BOLD = (FontProperties(fname=FONT+k+".ttc") for k in ("Regular","Bold"))
INK, TEAL, BLUE, ORANGE = "#162e43","#007d74","#4467a7","#c15727"
plt.rcParams.update({"text.color": INK,"axes.labelcolor": INK,"xtick.color": INK,
                     "ytick.color": INK,"font.size": 11, "axes.unicode_minus":False})


def text(fig,x,y,s,size=12,bold=False):
    fig.text(x,y,s,fontsize=size,fontproperties=BOLD if bold else REG)


def panel(fig,x,y,title,subtitle):
    text(fig,x,y+.304,title,15,True)
    text(fig,x,y+.268,subtitle,11)
    ax=fig.add_axes([x+.037,y,.385,.236])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dce6ea",lw=.7)
    ax.tick_params(length=0,pad=6)
    return ax


def render(out):
    def read(name):
        with (out/(name+".csv")).open() as f:
            return list(csv.DictReader(f))
    info=[r for r in read("information") if r["step_factor"]=="1" and r["window"]=="full"]
    def select(h,c,target,g):
        return [r for r in info if (r["hz"],r["case"],r["target"],r["anchor"])==(str(h),c,target,g)]
    def avg(rows,col):
        return np.mean([float(r[col]) for r in rows])
    low="low_kp"
    fig=plt.figure(figsize=(14.5,9.6), facecolor="white")
    text(fig,.043,.938,"S800  /  Hip Roll     低 Kp 的惯量估计为何贴近下界？",22,True)
    text(fig,.043,.891,"同一批 200 Hz 真机记录，比较两套仿真时序。新时序采用 1000 Hz 物理步进和 500 Hz PD，图中使用自由延迟组。",13)
    ax=panel(fig,.043,.515,"01   低 Kp 的惯量信息始终低于高 Kd","固定同一套新参数比较 PD 工况，纵轴为左右平均条件信息。")
    x=np.arange(3)
    for t,shift,col,label in [(low,-.18,ORANGE,"低 Kp"),("high_kd",.18,TEAL,"高 Kd")]:
        v=[avg(select(1000,"A_free",t,g)[:2],"schur") for g in ("high_kp",low,"high_kd")]
        b=ax.bar(x+shift,v,.34,color=col,label=label)
        ax.bar_label(b,fmt="%.3f",padding=3,fontsize=10)
    ax.set_xticks(x,["高 Kp 参数","低 Kp 参数","高 Kd 参数"],fontproperties=REG)
    ax.set_ylim(0,1.45)
    ax.legend(loc="upper center",ncol=2,prop=REG,frameon=False)
    ax=panel(fig,.532,.515,"02   最难分开的是黏性阻尼和库仑摩擦","低 Kp 各自拟合点，控制其余连续参数后保留的信息比例。")
    x=np.arange(4)
    for h,c,shift,color in [(200,"legacy",-.18,BLUE),(1000,"A_free",.18,TEAL)]:
        rows=select(h,c,low,low)
        v=[100*avg(rows[k:k+2],"independent_fraction") for k in (0,2,4,6)]
        bars=ax.bar(x+shift,v,.34,color=color,label=f"{h} Hz")
        ax.bar_label(bars,fmt="%.1f%%",fontsize=9,padding=3)
    ax.set_ylim(0,126)
    ax.set_yticks([0,25,50,75,100])
    ax.set_xticks(x,["惯量","黏性阻尼","库仑摩擦","零偏"],fontproperties=REG)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.05),ncol=2,frameon=False)
    ax=panel(fig,.043,.102,"03   只换仿真时序，低误差区已经移动","固定其余参数，左右惯量同时取横轴值。纵轴为整段 RMSE（°）。")
    scans=read("mass_scan")
    for h,c,color,label in [(200,"legacy",BLUE,"200 Hz 旧参数"),(1000,"legacy",ORANGE,"1000 Hz 旧参数"),
                            (1000,"A_free",TEAL,"1000 Hz 新参数")]:
        rows=[r for r in scans if r["hz"]==str(h) and r["case"]==c and r["target"]==low][:6]
        ax.plot([float(r["both_armatures"]) for r in rows],[float(r["full"]) for r in rows],
                color=color,marker="o",ms=5,lw=2,label=label)
    ax.set_xticks([.01,.02,.04,.06,.08,.10])
    ax.set_xlabel("Armature (kg·m²)")
    ax.legend(frameon=False,prop=REG,loc="upper left")
    ax=panel(fig,.532,.102,"04   惯量替换的误差增量集中在中段","只把低 Kp 的左右惯量换为高 Kp 估计值。纵轴为 RMSE（°）。")
    rows=[r for r in read("armature_test") if r["case"]=="A_free" and r["target"]==low and r["anchor"]=="high_kp"]
    x=np.arange(3)
    for k,shift,col,label in [("target_rmse_deg",-.18,TEAL,"原惯量"),("changed_rmse_deg",.18,ORANGE,"替换惯量")]:
        vals=[float(next(r[k] for r in rows if r["window"]==w)) for w in ("first9","middle9_13","last9")]
        bars=ax.bar(x+shift,vals,.34,color=col,label=label)
        ax.bar_label(bars,fmt="%.4f",padding=3,fontsize=10)
    ax.set_xticks(x,["0–9 s","9–13 s","13–22 s"])
    ax.set_ylim(0,.275)
    ax.legend(loc="upper center",ncol=2,prop=REG,frameon=False)
    text(fig,.043,.022,"两套时序均在 GPU 复算。条件信息只用于同一参数的相对比较。贴近下界时使用向前差分。高 Kp 作为回放目标时结果不稳定，未用于图 01 排名。",10)
    fig.savefig(out/"summary.png",dpi=150)
    plt.close(fig)

    fig=plt.figure(figsize=(13.4,6.1))
    text(fig,.04,.913,"低 Kp  /  归一化 FIM 中的参数耦合",20,True)
    text(fig,.04,.852,"数值表示两列位置灵敏度的余弦。越接近 ±1，越难区分。左右侧参数分别列出，延迟固定在各自拟合值。",12)
    labels=["惯量 L","惯量 R","阻尼 L","阻尼 R","摩擦 L","摩擦 R","零偏 L","零偏 R"]
    with np.load(out/"matrices.npz") as mats:
        for x,h,c in [(.095,200,"legacy"),(.575,1000,"A_free")]:
            ax=fig.add_axes([x,.122,.384,.634])
            m=mats[f"{h}_{c}_low_kp_low_kp_1_full_cos"]
            ax.imshow(m,aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
            ax.set_title(f"{h} Hz",loc="left",pad=10,fontweight="bold")
            for r,k in np.ndindex(m.shape):
                ax.text(k,r,"1" if r==k else f"{m[r,k]:.2f}" if abs(m[r,k])>=.005 else "0",
                        color="white" if abs(m[r,k])>.55 else INK,ha="center",va="center",fontsize=10)
            ax.set_xticks(range(8),labels,fontproperties=REG,fontsize=10)
            ax.set_yticks(range(8),labels,fontproperties=REG,fontsize=10)
            ax.tick_params(length=0,pad=7)
            ax.spines[:].set_visible(False)
    text(fig,.04,.025,"相同的真机指令与反馈，分别使用旧版和新版的自由延迟拟合结果。对称元素重复显示，绝对值小于 0.005 显示为 0。",10)
    fig.savefig(out/"cosine.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    render(parser.parse_args().out)
