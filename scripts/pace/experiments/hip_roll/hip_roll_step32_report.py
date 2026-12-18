"""Summaries for the offline Hip Roll experiment. No simulator import or execution."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_step32 import OUT, TARGETS, GROUPS, table

LABELS = ("chirp", "matched", "default", "mixed")
DISPLAY = ("原始 Chirp", "等 RMS Chirp", "默认 IDTD", "差异化 IDTD")
INK = "#183347"
COLORS = ("#586b88", "#8995a5", "#b5582b", "#087761")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
REG, BOLD = (FontProperties(fname=FONT+k+".ttc") for k in ("Regular","Bold"))
plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK,"font.size": 10, "axes.unicode_minus": False})


def read(out,name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def select(rows,**kw):
    return [r for r in rows if all(str(r[k])==str(v) for k,v in kw.items())]


def summarize(out):
    rows=select(read(out,"validation"),window="full")
    cover=read(out,"coverage")
    motion=read(out,"motion")
    summaries=[]
    for label in LABELS:
        for t in GROUPS:
            info=select(rows,trajectory=label,target=t)
            check=select(motion,trajectory=label,target=t)
            assert len(info)==18 and len(check)==6
            self_model=select(info,case="B_10ms",anchor=t,scale="1.0")[0]
            own=select(cover,case="B_10ms",anchor=t,trajectory=label,target=t)[0]
            row=dict(trajectory=label,target=t,default_cost=own["default"],mixed_cost=own["mixed"],
                     arm_second=own["second"],pass_count=sum(r["passed"]=="True" for r in check),
                     min_gap_m=min(float(r["min_gap_m"]) for r in check),
                     peak_speed=max(float(r["peak_speed_rad_s"]) for r in check),
                     peak_torque=max(float(r["peak_torque_nm"]) for r in check),
                     repeat_shift=max(float(r["repeat_shift_deg"]) for r in check))
            for metric in ("arm","visc","friction","bias","cos","visc_fraction","friction_fraction"):
                values=[float(r[metric]) for r in info]
                row[metric]=float(self_model[metric])
                row[metric+"_median"]=float(np.median(values))
                row[metric+"_min"]=min(values)
                row[metric+"_max"]=max(values)
            summaries.append(row)
    table(out/"summary.csv",summaries)
    paired=[]
    for label in ("default","mixed"):
        for ref in ("chirp","matched"):
            for t in TARGETS:
                for key in ("arm","visc","friction","bias","cos"):
                    gains=[]
                    for r in select(rows,trajectory=label,target=t):
                        pair,=select(rows,trajectory=ref,target=t,case=r["case"],anchor=r["anchor"],scale=r["scale"])
                        if key=="cos":
                            gains.append(abs(float(pair[key]))-abs(float(r[key])))
                        else:
                            gains.append(float(r[key])/float(pair[key]))
                    paired.append(dict(trajectory=label,reference=ref,target=t,metric=key,
                                       measure="abs_cos_decrease" if key=="cos" else "ratio",
                                       wins=sum(a>(0 if key=="cos" else 1) for a in gains),
                                       total=len(gains),median=np.median(gains),minimum=min(gains),maximum=max(gains)))
    table(out/"paired.csv",paired)
    return summaries


def frame(ax):
    ax.spines[:].set_visible(False)
    ax.grid(color="#dfe6ea",lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)


def note(fig,x,y,text,size=11,bold=False):
    fig.text(x,y,text,fontproperties=BOLD if bold else REG,fontsize=size)


def plot(out,rows):
    fig=plt.figure(figsize=(13.6,9.1))
    note(fig,.043,.935,"S800   /   Hip Roll      四条激励轨迹的仿真对照",21,True)
    note(fig,.043,.89,"左侧指令相对中心 0.37 rad 的偏移，右侧镜像。等 RMS Chirp 与差异化轨迹的指令偏移均方根相同。",12)
    with np.load(out/"nominal.npz") as d:
        t=d["time"]
        for k,(name,display,color) in enumerate(zip(LABELS,DISPLAY,COLORS)):
            y=.765-.106*k
            ax=fig.add_axes([.18,y,.766,.087])
            ax.plot(t,d["command"][list(d["labels"]).index(name)]-.37,color=color,lw=1.35)
            ax.set_xlim(0,22)
            ax.set_ylim(-.29,.29)
            ax.set_yticks([-.2,0,.2])
            ax.set_xticks(np.arange(0,23,2))
            ax.tick_params(labelbottom=k==3)
            frame(ax)
            note(fig,.045,y+.036,display,12,True)
    note(fig,.95,.419,"秒",10)
    for j,(metric,title) in enumerate((("arm","惯量条件信息"),("cos","阻尼与摩擦的灵敏度余弦"))):
        x=.05+.48*j
        note(fig,x,.36,title+("   ↑" if not j else "   ↓"),14,True)
        ax=fig.add_axes([x+.098,.122,.312,.216])
        frame(ax)
        ax.grid(axis="y",visible=False)
        ax.set_yticks([3,2,1,0],DISPLAY,fontproperties=REG)
        ax.tick_params(axis="y",pad=11)
        ax.set_ylim(-.5,3.5)
        for i,(label,c) in enumerate(zip(LABELS,COLORS)):
            for off,marker,t in zip((.135,-.135),("o","D"),TARGETS):
                r,=select(rows,trajectory=label,target=t)
                y=3-i+off
                ax.plot([r[metric+"_min"],r[metric+"_max"]],[y,y],lw=2,color=c,alpha=.65)
                ax.scatter(r[metric+"_median"],y,marker=marker,s=38,color=c,zorder=3)
        if j==0:
            ax.set_xlim(left=0.)
        else:
            ax.set_xlim(min(r[metric+"_min"] for r in rows if r["target"] in TARGETS)-.025,
                        max(r[metric+"_max"] for r in rows if r["target"] in TARGETS)+.025)
    note(fig,.045,.052,"圆点为低 Kp，菱形为高 Kd。点为中位数，横线为六套参数、三档差分步长下的最小值至最大值。横线表示模型和步长敏感性。",11)
    note(fig,.045,.021,"全部为离线仿真。高 Kp 只用于运动范围检查及额外验证。两项指标分别反映信息强度和参数区分度。",10)
    fig.savefig(out/"comparison.png",dpi=150)
    plt.close(fig)


def plot_pool(out):
    rounds=json.loads((out/"config.json").read_text())["generations"]
    best=json.loads((out/"best.json").read_text())
    rows=[]
    for gen in range(1,rounds+1):
        with np.load(out/f"round_{gen}.npz") as data:
            values=data["info"].reshape(-1,2,4,2).mean(-1)
            relative=values/values[0]
            for i in range(1,len(values)):
                arm,visc,friction,bias=relative[i].min(0)
                rows.append(dict(generation=gen,index=i,passed=bool(data["feasible"][i]),
                                 min_outward=data["margin"][i],arm=arm,visc=visc,friction=friction,bias=bias,
                                 mixed=data["mixed"][i].max(),default=data["default"][i].max()))
    table(out/"candidate_ratios.csv",rows)
    fig=plt.figure(figsize=(11.4,6.6))
    note(fig,.055,.91,"轨迹搜索   /   惯量与摩擦的信息量能否同时提高？",18,True)
    note(fig,.055,.85,"每个点是一条候选，分母为同工况原始 Chirp。每个轴分别取低 Kp、高 Kd 中较小的比值。",11)
    ax=fig.add_axes([.098,.195,.84,.59])
    frame(ax)
    for passed,color in ((False,"#a6b3c1"),(True,"#128580")):
        sub=select(rows,passed=passed)
        ax.scatter([r["friction"] for r in sub],[r["arm"] for r in sub],s=23,color=color,
                   alpha=.74,edgecolors="none",label=("通过" if passed else "未通过")+f"筛选  {len(sub)}")
    ax.axvline(1,color=INK,lw=.9,ls="--")
    ax.axhline(1,color=INK,lw=.9,ls="--")
    ax.scatter(1,1,s=85,marker="X",color=INK,label="原始 Chirp",zorder=4)
    for key,color,display,shape in zip(("default","mixed"),("#b5582b","#764b9b"),DISPLAY[2:],("D","*")):
        _,gen,i=best[key]
        r,=select(rows,generation=gen,index=i)
        ax.scatter(r["friction"],r["arm"],color=color,marker=shape,s=145,
                   edgecolors="white",lw=1,zorder=5,label=display)
    ax.set_xlabel("库仑摩擦条件信息比值",fontproperties=REG,labelpad=6)
    ax.set_ylabel("惯量条件信息比值",fontproperties=REG,labelpad=6)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0,top=max(1.35,max(r["arm"] for r in rows)*1.3))
    ax.legend(prop=REG,ncol=5,loc="upper center",frameon=False,columnspacing=1)
    note(fig,.055,.055,"右上象限表示在两种 PD 下，两类参数的信息都高于原始 Chirp。筛选采用三种 PD 的物理角度范围，灰色点只作为诊断。",10)
    note(fig,.055,.02,"图中使用搜索阶段的单边差分。通过角度筛选不代表已经完成真机验证。",10)
    fig.savefig(out/"pool.png",dpi=150)
    plt.close(fig)


def complementary(out):
    """Two equal-duration recordings, same anchor and reset state. Sum information first."""
    result=[]
    with np.load(out/"fim.npz") as mats:
        for t in TARGETS:
            for c in ("B_10ms","A_free"):
                for g in GROUPS:
                    for scale in (.5,1.,2.):
                        key=f"_{c}_{t}_{g}_{scale}_full"
                        chirp=mats["chirp"+key]
                        twice=1/np.diag(np.linalg.inv(2*chirp))
                        for label in ("mixed","default","matched"):
                            combined=1/np.diag(np.linalg.inv(chirp+mats[label+key]))
                            ratios=combined.reshape(4,2).mean(1)/twice.reshape(4,2).mean(1)
                            result.append(dict(second=label,target=t,case=c,anchor=g,scale=scale,
                                               **dict(zip(("arm","visc","friction","bias"),ratios))))
    table(out/"two_records.csv",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    out=parser.parse_args().output
    plot_pool(out)
    plot(out,summarize(out))
    complementary(out)
