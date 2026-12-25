"""Offline snapshot for 2026-12-25. Reads real Chirps, SDK assets and existing A1 traces only."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.signal import periodogram, savgol_filter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CAP = ROOT / 'data/t800pro_real'
SDK = ROOT.parent / 'engineai_robotics_native_sdk'
TRACK = ROOT.parent / 'whole_body_tracking'
A2 = TRACK / 'logs/rsl_rl/t800pro_23dof_a2_explicit/2026-12-23_16-15-24_A2_dance2_subject5_68600_76400_t800pro_23dof_50hz_adjusted_seed42/params/sys_id_profile.json'
TRACE = ROOT / 'docs/experiments/t800pro_a1_pd/traces'
REAL = ['20261221/hip_pitch.pt','20261223/chirp/03_hip_pitch.pt']


def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),7) if isinstance(v,(float, np.floating)) else v for k,v in row.items()})


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def gains():
    policy = json.loads(A2.read_text())['controller']
    walk = yaml.safe_load((SDK/'assets/config/t800pro/rl_walking_example/default.yaml').read_text())
    walk = [sum(walk[k],[]) for k in ('joint_kp','joint_kd')]
    baseline, idtd, planned = {}, {}, {}
    for path in [*CAP.glob('2026122[01]/*.pt'), *CAP.glob('20261223/chirp/*.pt'),
                 *CAP.glob('20261224/ankle_hold/*.pt'), *CAP.glob('2026122[34]/idtd/*.pt')]:
        rec = load(path)
        e = rec['experiment']
        target = idtd if path.parent.name == 'idtd' else baseline
        for n in rec['excited']:
            i = rec['joint_names'].index(n)
            g = tuple(float(e[k][i]) for k in ('kp','kd','f1_per_joint'))
            if n in target:
                np.testing.assert_allclose(target[n],g)
            target[n] = g
    for path in (SDK/'tools/sys_id/t800pro_500hz/plans_idtd').glob('*/experiment.json'):
        plan = json.loads(path.read_text())
        for n in plan['excited']:
            i = plan['joint_names'].index(n)
            planned[n] = (plan['kp'][i],plan['kd'][i])
    rows = []
    for n,(p,d,limit) in sorted(baseline.items()):
        kp,kd = (policy[n][k] for k in ('stiffness','damping'))
        value = idtd[n][:2] if n in idtd else planned.get(n,('',''))
        idx = int(n[1:3])
        rows.append(dict(axis=n,chirp_kp=p,chirp_kd=d,chirp_hz=limit,bm_kp=kp,bm_kd=kd,
                         kp_ratio=p/kp,kd_ratio=d/kd,idtd_kp=value[0],idtd_kd=value[1],
                         idtd_source='recorded' if n in idtd else 'plan' if n in planned else 'none',
                         sdk_example_kp=walk[0][idx],sdk_example_kd=walk[1][idx]))
    assert len(rows)==22 and len(idtd)==14
    save('gains.csv',rows)
    return {n:g[2] for n,g in baseline.items()}


def policy_spectra(limits):
    rows = []
    for run in ['implicit_200', 'explicit_500']:
        with np.load(TRACE/(run+'_closed.npz')) as d:
            assert np.array_equal(d['frame'],np.arange(1,390)) and not d['reset'].any()
            for j,n in enumerate(d['names']):
                if n not in limits:
                    continue
                for key in ['reference','target','q']:
                    y = d[key][:,j].astype(float)
                    f,p = periodogram(y,fs=50,window='hann',detrend='constant',nfft=4096)
                    p /= p.sum()
                    rows.append(dict(run=run,axis=n,signal=key,chirp_hz=limits[n],std_deg=np.degrees(y.std()),
                                     peak_hz=f[p.argmax()],f90_hz=f[np.searchsorted(p.cumsum(),.9)],
                                     above_chirp_pct=100*p[f>limits[n]].sum(),above_3hz_pct=100*p[f>3].sum(),
                                     above_4hz_pct=100*p[f>4].sum()))
    save('policy_spectrum.csv',rows)
    return rows


def cycles(t,q,tau,level,lag):
    # Upward crossings on the plateau. Interpolate endpoints so the loop closes at exactly the same q.
    q = savgol_filter(q,25,2)
    ix = np.flatnonzero((t[1:]>=2)&(t[1:]<18)&(q[:-1]<=level)&(q[1:]>level))
    cross = ix + (level-q[ix])/(q[ix+1]-q[ix])
    for i,(a,b) in enumerate(zip(cross[:-1],cross[1:])):
        grid = np.r_[a,np.arange(np.floor(a)+1,np.ceil(b)),b]
        theta = np.interp(grid,np.arange(len(t)),q)
        drive = np.interp(grid-lag,np.arange(len(t)),tau)
        assert np.allclose(theta[[0,-1]],level)
        work = np.dot(np.diff(theta),.5*(drive[1:]+drive[:-1]))
        travel = abs(np.diff(theta)).sum()
        yield dict(cycle=i+1,start_s=t[0]+a/500,end_s=t[0]+b/500,hz=500/(b-a),
                   work_J=work,travel_rad=travel,proxy_Nm=work/travel)


def hip():
    pre,post = [load(CAP/f) for f in REAL]
    for k in ('joint_names','excited'):
        assert pre[k]==post[k]
    for group,keys in [(None,('des_dof_pos','time')),('experiment',('kp','kd'))]:
        a,b = (pre[group],post[group]) if group else (pre,post)
        for k in keys:
            assert torch.equal(a[k],b[k])
    t = pre['time'].numpy()-1
    np.testing.assert_allclose(t,np.arange(-500,10500)/500,atol=1e-8)
    active = (t>=0)&(t<20)
    phase = 2*np.pi*(.1*t+.5*.0825*t*t)
    design = np.column_stack([np.ones_like(t),t]+[fn(h*phase) for h in range(1,6) for fn in (np.cos,np.sin)])
    loops,checks,frf = [],[],[]
    for tag,rec in [('pre',pre),('post',post)]:
        for n in rec['excited']:
            i = rec['joint_names'].index(n)
            u,q,tau = (rec[k].numpy()[:,i].astype(float) for k in ('des_dof_pos','dof_pos','dof_torque'))
            err = np.rad2deg(np.mean((q[active]-u[active])**2)**.5)
            for level in [-.413,-.393,-.373,-.353,-.333]:
                for lag in [-4,0,4]:
                    rows = list(cycles(t,q,tau,level,lag))
                    if level==-.373 and lag==0:
                        assert len(rows)==13
                        loops.extend(dict(axis=n,period=tag,**r) for r in rows)
                    value = sum(r['work_J'] for r in rows)/sum(r['travel_rad'] for r in rows)
                    checks.append(dict(axis=n,period=tag,level_rad=level,shift_ms=lag*2,
                                       cycles=len(rows),proxy_Nm=value,tracking_rmse_deg=err))
            for f in np.arange(10,29)/20:
                x = t-(f-.1)/.0825
                take = abs(x)<2
                w = np.cos(np.pi*x[take]/4)[:,None]
                a = np.linalg.lstsq(w*design[take],w*np.column_stack((u,q,tau))[take],rcond=None)[0]
                cmd,obs,motor = a[2]-1j*a[3]
                assert abs(abs(cmd)-.11)<1e-5
                frf.append(dict(axis=n,period=tag,hz=f,gain=abs(obs/cmd),phase_deg=np.angle(obs/cmd,deg=True),
                                torque1_Nm=abs(motor)))
    save('hip_cycles.csv',loops)
    save('hip_robustness.csv',checks)
    save('hip_response.csv',frf)
    for r in checks:
        if r['level_rad']==-.373 and not r['shift_ms']:
            print(r)
    return loops


def chart(loops, spectra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D

    fg,sub,grid = '#122d41','#4a6374','#dbe6ed'
    blue,red = '#006ba6','#c34a20'
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
    plt.rcParams.update({'font.family':font,'font.size':11,'axes.titleweight':'bold','axes.titlelocation':'left',
                         'text.color':fg,'axes.labelcolor':sub,'axes.titlecolor':fg,'axes.edgecolor':grid,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.grid':True,'grid.color':grid,
                         'axes.axisbelow':True,'xtick.color':sub,'ytick.color':sub,'xtick.major.size':0,'ytick.major.size':0})
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.25))
    fig.subplots_adjust(top=.682,bottom=.224,left=.074,right=.975,wspace=.14)
    fig.text(.069,.91,'T800 PRO    /    HIP PITCH      ·      2026.12',color='#008373',weight='bold')
    fig.text(.069,.797,'维修后，左髋 13 个往复周期的单位行程做功均上升',size=19,weight='bold')
    fig.legend(handles=[Line2D([],[],label=lab,color=c,lw=2.2,marker='o') for lab,c in
                        [('维修前 12/21',blue),('维修后 12/23',red)]],
               frameon=False,loc='upper right',ncol=2,bbox_to_anchor=(.99,.974))
    for j,ax in enumerate(axes):
        axis=['J00','J06'][j]
        results=[]
        for tag,c in zip(['pre','post'],[blue,red]):
            rr=[r for r in loops if r['axis'][:3]==axis and r['period']==tag]
            ax.plot([r['cycle'] for r in rr],[r['proxy_Nm'] for r in rr],color=c,marker='o',lw=2,ms=5)
            results.append(sum(r['work_J'] for r in rr)/sum(r['travel_rad'] for r in rr))
        name=['左髋 J00 · 更换电机','右髋 J06 · 同期参照'][j]
        ax.set_title(f'{name}    |    {results[0]:.2f} → {results[1]:.2f} N·m',pad=10)
        ax.set(xlim=(.65,13.35),ylim=(3.5,7.75),xlabel='周期序号（由低频到高频）')
        ax.set_xticks(range(1,14))
    axes[0].set_ylabel('反馈力矩净做功 / 角行程  (N·m)')
    fig.text(.069,.053,'同一基础 Chirp，在相同角度切分完整往复周期。标题为按角行程加权的整体值。指标包含动态效应，不能当作静摩擦扭矩。',color=sub,fontsize=10)
    fig.savefig(OUT/'hip.png',dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(11.7,6.2))
    fig.subplots_adjust(left=.20,right=.924,top=.77,bottom=.156)
    fig.text(.043,.921,'T800 PRO    /    A1     ·     DANCE2  SUBJECT5     /     50 Hz',color='#008373',weight='bold')
    fig.text(.043,.836,'策略目标角中，有多少频谱功率超出基础 Chirp 上限？',size=18,weight='bold')
    sel=[r for r in spectra if r['run']=='implicit_200' and r['signal']=='target']
    names=sorted([r['axis'] for r in sel if r['axis'].endswith('_L')])
    series={r['axis'][4:]:r for r in sel}
    for off,side,c in [(-.173,'L',blue),(.173,'R',red)]:
        vals=[series[n[4:-1]+side]['above_chirp_pct'] for n in names]
        bars=ax.barh(np.arange(len(names))+off,vals,.31,color=c,label='左侧' if side=='L' else '右侧')
        ax.bar_label(bars,fmt='%.1f%%',fontsize=9,padding=5,color=c)
    ax.grid(axis='y',visible=False)
    ax.set_yticks(range(len(names)),[n[4:-2].replace('_',' ').title()+f"    {series[n[4:]]['chirp_hz']:g} Hz" for n in names])
    ax.set(xlim=(0,19),ylim=(10.65,-.65),xlabel='高于各轴基础扫频上限的目标位置功率占比  (%)')
    ax.legend(ncol=2,frameon=False,loc='lower right')
    fig.text(.043,.035,'仅 A1 原配置仿真回放，约 7.8 s。统计策略输出经缩放后的关节目标，不代表真机运动功率、工作负载或策略损失。',color=sub,fontsize=10)
    fig.savefig(OUT/'policy.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    chart(hip(),policy_spectra(gains()))
