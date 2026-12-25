"""Read-only T800 Pro paired linear-Chirp analysis. No simulator or optimizer.

Run from the PACE checkout: python scripts/pace/t800pro_chirp_response.py
The shoulder replay overlays use the archived fixed-parameter FIM results.
"""
from pathlib import Path
import csv
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / 'data/t800pro_real'
OUT = ROOT / 'docs/t800pro_maintenance/shoulder_yaw_response'
REPLAY = ROOT / 'docs/reports/t800pro_real/maintenance_20261223/shoulders'
INPUTS = {'pre': '20261220/shoulder_yaw.pt', 'post': '20261223/chirp/02_shoulder_yaw.pt'}
FREQ = np.arange(16, 67) / 20
AXES = ('J15', 'J29')
FS = 500
SLOPE = (4.0 - 0.1) / 20
MODELS = ('own', 'other', 'other_friction', 'other_viscous', 'other_drag', 'other_lag_only')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs():
    pair = {}
    for tag, name in INPUTS.items():
        d = torch.load(CAP / name, map_location='cpu', weights_only=True)
        e = d['experiment']
        names = d['excited']
        ix = [d['joint_names'].index(j) for j in names]
        require([n[:3] for n in names] == list(AXES) and e['runtime_simulation'] is False, 'Expected bilateral real Shoulder Yaw')
        require((e['arm_sweep'], e['sample_dt'], e['rest'], e['duration'], e['ramp'], e['f0']) ==
                ('shoulder_yaw', 1 / FS, 1, 20, 2, .1) and (e['f1_per_joint'][ix] == 4).all(), 'Unexpected sweep')
        if tag == 'pre':
            ref = d
        else:
            require(d['joint_names'] == ref['joint_names'] and e['urdf_sha256'] == ref['experiment']['urdf_sha256']
                    and all(torch.equal(d[k], ref[k]) for k in ['des_dof_pos', 'time'])
                    and all(torch.equal(e[k], ref['experiment'][k]) for k in ['kp', 'kd']), 'Unmatched commands, gains or model')
        t = d['time'].numpy() - e['rest']
        np.testing.assert_allclose(t, np.arange(-500,10500) / FS, atol=1e-8)
        phase = 2*np.pi*(.1*t + .5*SLOPE*t*t)
        amplitude = e['signed_amplitude_rad'][ix].numpy()
        envelope = .5 - .5*np.cos(np.pi*np.clip(np.minimum(t,20-1/FS-t)/2,0,1))
        expected = e['center_rad'][ix].numpy() + (envelope*np.sin(phase))[:, None]*amplitude
        signals = {k:d[v].numpy()[:,ix].astype(float) for k,v in
                   [('u','des_dof_pos'),('q','dof_pos'),('v','dof_vel'),('tau','dof_torque')]}
        np.testing.assert_allclose(signals['u'], expected, atol=2e-7, rtol=0)
        np.testing.assert_allclose(e['kp'][ix].numpy(), 90)
        np.testing.assert_allclose(e['kd'][ix].numpy(), .4)
        signals['error'] = signals['u'] - signals['q']
        path = REPLAY / tag / 'shoulder_yaw.npz'
        if path.exists():
            with np.load(path) as z:
                require(list(z['joint_names']) == names and np.array_equal(z['observed'],signals['q']), 'Mismatched archive')
                np.testing.assert_allclose(z['time'], t + 1, atol=1e-6)
                cases = z['cases'].tolist()
                predicted = z['predicted']
                for k in MODELS:
                    key = ('baseline' if tag == 'pre' else 'post') if k == 'own' else k
                    signals[k] = predicted[cases.index(key)].astype(float)
                np.testing.assert_allclose(rms_deg(signals['own'] - signals['q']), z['fitted_rmse'][0], atol=.0001)
        require(all(np.isfinite(v).all() for v in signals.values()), 'Nonfinite samples')
        pair[tag] = signals
    return t, phase, pair


def rms_deg(x):
    return np.rad2deg(np.sqrt(np.mean(x*x)))


def harmonics(t, phase, signals, freq, width, keep):
    """Local Hann-weighted regression with the exact swept phase. Return complex peak phasors."""
    center = (freq - .1) / SLOPE
    tau = t - center
    rows = (abs(tau) < width/2) & keep
    x = tau[rows]
    weight = np.cos(np.pi*x/width)[:,None]  # square root of Hann
    basis = [np.ones_like(x), x]
    for h in range(1,6):
        basis.extend([np.cos(h*phase[rows]), np.sin(h*phase[rows])])
    design = np.column_stack(basis) * weight
    require(np.linalg.cond(design) < 100, 'Insufficient local phase coverage')
    coeff = np.linalg.lstsq(design, weight * signals[rows], rcond=None)[0]
    return coeff[2::2] - 1j*coeff[3::2]


def analyze(t, phase, pair):
    time_rows, rows, repeats = [], [], []
    active = (t >= 0) & (t < 20)
    for tag, s in pair.items():
        for j, axis in enumerate(AXES):
            repeat = np.all(np.diff(np.stack([s[k][:,j] for k in ('q','v','tau')]),axis=1) == 0,axis=0)
            moving = active[:-1] & (abs(s['v'][:-1,j]) > .3)
            rep = repeat & moving
            repeats.append(rep)
            # Mark both ends of every moving repeated pair plus 10 samples on each side.
            time_rows.append(dict(period=tag,axis=axis,moving=int(moving.sum()),repeated=int(rep.sum()),
                                  tracking_rmse_deg=rms_deg(s['error'][active,j]),
                                  pre_post_rms_deg=rms_deg(pair['pre']['q'][active,j]-pair['post']['q'][active,j]),
                                  **{m+'_replay_rmse_deg':rms_deg((s['q']-s[m])[:,j]) for m in MODELS if m in s}))
    union = np.any(repeats,axis=0)
    masked = np.convolve(np.r_[union,False].astype(int), np.ones(22),mode='full')[10:10+len(t)] == 0
    unmasked = np.ones_like(t,dtype=bool)
    print('Masked points in 20 s:', sum(~masked & active))
    cols = [(tag,name,j) for tag,s in pair.items() for name in s for j in range(2)]
    data = np.column_stack([pair[tag][name][:,j] for tag,name,j in cols])
    for method,width,keep in [('main',3,unmasked), ('masked',3,masked), ('short',2,unmasked), ('long',4,unmasked)]:
        for f in FREQ:
            fit = harmonics(t,phase,data,f,width,keep)
            ph = dict(zip(cols,fit.T))
            for tag,s in pair.items():
                for j,axis in enumerate(AXES):
                    u = ph[tag,'u',j]
                    require(abs(u[0])>.17, 'Low input')
                    for channel in ('q',*MODELS):
                        if channel not in s or (method!='main' and channel!='q'):
                            continue
                        q = ph[tag,channel,j]
                        h = q[0]/u[0]
                        rows.append(dict(period=tag,axis=axis,method=method,output=channel,hz=f,
                                         time_s=(f-.1)/SLOPE,gain=abs(h),gain_db=20*np.log10(abs(h)),
                                         phase_deg=np.angle(h,deg=True),error_gain=abs(1-h),
                                         h3_percent=100*abs(q[2]/q[0]),h3_deg=np.rad2deg(abs(q[2])),
                                         h5_percent=100*abs(q[4]/q[0]),cmd_h3_percent=100*abs(u[2]/u[0]),
                                         tau1_Nm=abs(ph[tag,'tau',j][0]) if channel=='q' else None))
    return time_rows, rows


def series(rows,tag,axis='J29',output='q',method='main'):
    selected = [r for r in rows if (r['period'],r['axis'],r['output'],r['method']) == (tag,axis,output,method)]
    return {k:np.array([r[k] for r in selected]) for k in selected[0] if isinstance(selected[0][k],float)}


def save_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(float(v),8) if isinstance(v,float) else v for k,v in r.items()})


INK, SUB, GRID = '#122d41', '#4a6374', '#dce6ed'
PRE, POST, MODEL = '#006ba6', '#ca481e', '#008373'
CHINESE = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'


def figures(t, pair, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from scipy.signal import stft

    font = FontProperties(fname=CHINESE).get_name() if Path(CHINESE).exists() else 'sans-serif'
    plt.rcParams.update({'font.family':font, 'axes.unicode_minus':False, 'font.size':11,
                         'text.color':INK, 'axes.labelcolor':SUB, 'xtick.color':SUB,
                         'ytick.color':SUB, 'axes.edgecolor':GRID, 'axes.spines.top':False,
                         'axes.spines.right':False,'axes.axisbelow':True, 'axes.grid':True,
                         'grid.color':GRID, 'grid.linewidth':.7,'xtick.major.size':0, 'ytick.major.size':0,
                         'xtick.major.pad':6, 'ytick.major.pad':6, 'axes.titleweight':'bold'})
    def header(fig, name, title, note, model=False, cmd=False):
        fig.text(.064,.957,'T800 PRO    /    SHOULDER YAW      ·      '+name,color=MODEL,weight='bold',size=11,va='top')
        fig.text(.064,.914,title,weight='bold',size=20,va='top')
        fig.text(.064,.855,note,color=SUB,size=11.5,va='top')
        items=[(PRE,'维修前  12/20','-'),(POST,'维修后  12/23','-')]
        if model: items.append((MODEL,'维修后 PACE','--'))
        if cmd: items.insert(0,(INK,'共同指令','--'))
        fig.legend(handles=[Line2D([0],[0],label=l,color=c,linestyle=ls,lw=2.3) for c,l,ls in items],
                   loc='upper right',bbox_to_anchor=(.98,.977),frameon=False,ncol=len(items),columnspacing=1.6)
    def save(fig,stem,note):
        fig.text(.064,.022,note,fontsize=10.5,color=SUB)
        fig.savefig(OUT/(stem+'.png'),dpi=150,facecolor='white')
        plt.close(fig)
    def panel(ax,title):
        ax.set_title(title,loc='left',size=12,pad=9)
    def freq_axis(ax):
        ax.set_xlim(.8,3.3)
        ax.set_xticks([.8,1.2,1.6,2,2.4,2.8,3.2])
    def mark(ax,x,y,color):
        ax.plot(x,y,'o',color=color,ms=7,mec='white',mew=1.2,zorder=5)
    fig, axes = plt.subplots(2,2,figsize=(13.5,8.2),gridspec_kw={'width_ratios':[1.46,1]})
    fig.subplots_adjust(left=.064,right=.973,top=.743,bottom=.132,wspace=.153,hspace=.38)
    header(fig,'01    TIME','右肩换电机后，跟踪误差增大',
           '右 J29   ·   20 s 跟踪 RMSE   2.39° → 2.75°       |       左 J15 同期参照   2.50° → 2.42°       |       两次指令与 PD 增益相同',cmd=True)
    zoom = (9,10.5)
    for col,limits in enumerate(((0,20),zoom)):
        top,bot = axes[:,col]
        panel(top, ('右肩角度  (°)    /    全段激励','右肩角度  (°)    /    约 2 Hz 局部放大')[col])
        panel(bot, ('跟踪误差  (°)    /    指令减实测','跟踪误差  (°)    /    同一时间窗')[col])
        for ax in (top, bot):
            ax.set_xlim(*limits)
            ax.set_xticks(np.arange(0,21,2) if not col else np.arange(9,10.51,.25))
            if not col: ax.axvspan(*zoom,color='#d1eadf',alpha=.75,zorder=0)
        bot.set_xlabel('激励开始后的时间  (s)')
        top.set_ylim(-15,15)
        bot.set_ylim((-9,9) if not col else (-5.5,5.5))
        for tag,c in [('pre',PRE),('post',POST)]:
            s = pair[tag]
            top.plot(t,np.degrees(s['q'][:,1]),color=c,lw=1.25 if not col else 2.1)
            bot.plot(t,np.degrees(s['error'][:,1]),color=c,lw=1.25 if not col else 2.1)
        top.plot(t,np.degrees(pair['pre']['u'][:,1]),ls='--',color=INK,lw=1.0 if not col else 1.6)
    save(fig,'time','浅绿区域对应右列。时间从扫频激励开始计，已去掉两端各 1 s 定姿。RMSE 衡量实物跟随指令的误差。')

    fig, axes = plt.subplots(4,2,figsize=(13.5,11),sharex=True,sharey='row')
    fig.subplots_adjust(left=.064,right=.973,top=.762,bottom=.096,wspace=.112,hspace=.26)
    header(fig,'02    FREQUENCY','右肩相位滞后增加，左肩变化较小',
           '0.8–3.3 Hz 闭环位置响应   ·   3 s 局部加权估计   ·   圆点标记 2 Hz   ·   两侧分别相对各自的指令计算')
    keys=['gain_db','phase_deg','h3_percent','tau1_Nm']
    labels=['基波增益  (dB)','基波相位  (°)','三次 / 基波  (%)','反馈力矩基波  (N·m)']
    for col,axis in enumerate(['J29','J15']):
        panel(axes[0,col], ('右肩 J29   /   更换电机','左肩 J15   /   同期参照')[col])
        for j, key in enumerate(keys):
            ax = axes[j,col]
            freq_axis(ax)
            if col==0:ax.set_ylabel(labels[j],fontsize=11)
            ax.axvline(2,color='#b2c6d0',lw=1.1)
            for idx,(tag,c) in enumerate([('pre',PRE),('post',POST)]):
                y = series(rows,tag,axis)[key]
                ax.plot(FREQ,y,color=c,lw=2.15)
                mark(ax,2,y[24],c)
                ax.text(.035+idx*.165, .13 if j==1 else .84, f'{y[24]:.2f}',transform=ax.transAxes,
                        color=c,fontsize=12,weight='bold',va='center')
        axes[-1,col].set_xlabel('指令瞬时频率  (Hz)')
    for ax,limits in zip(axes[:,0],[(-.48,1.74),(-31,-6),(0,10.1),(0,4.6)]):
        ax.set_ylim(*limits)
    save(fig,'frequency','彩色数值为 2 Hz 的读数。相位越负，角度滞后越多。三次谐波对应输出频率 3f。力矩为 SDK 反馈估计值，仅作辅助。')

    fig,axes=plt.subplots(2,2,figsize=(13.5,8.9),gridspec_kw={'height_ratios':[1.1,1]})
    fig.subplots_adjust(left=.064,right=.973,top=.738,bottom=.128,wspace=.165,hspace=.45)
    header(fig,'03    HARMONICS','2.8 Hz 激励下，右肩的 8.4 Hz 分量强于 PACE 回放',
           '上排为实测角速度的短时频谱，共用色标。下排比较右肩实测与按维修后参数回放的角度响应。',model=True)
    for col,tag in enumerate(INPUTS):
        ax=axes[0,col]
        panel(ax,('维修前  /  右肩角速度','维修后  /  右肩角速度')[col])
        freq, tm, z = stft(pair[tag]['v'][:,1],fs=FS,nperseg=800,noverlap=780,nfft=2048,boundary=None,padded=False)
        pick = freq<=17
        ax.grid(False)
        mesh=ax.pcolormesh(tm-1,freq[pick],20*np.log10(np.maximum(2*abs(z[pick]),1e-8)),
                           cmap='magma',vmin=-44,vmax=14,shading='auto',rasterized=True)
        ax.set(xlim=(0,20),ylim=(0,15.5),xlabel='激励时间  (s)',ylabel='输出频率  (Hz)')
        ax.set_yticks([0,4,8,12,15])
        for h in [1,3,5]:
            tt=min(17,(14/h-.1)/SLOPE)
            ax.text(tt,h*(.1+SLOPE*tt)+.7,f'{h}f',color='white',weight='bold',fontsize=11,ha='center',
                    bbox={'facecolor':INK,'alpha':.75,'edgecolor':'none','pad':1.2})
        ax.plot((2.8-.1)/SLOPE,8.4,'o',mfc='none',mec='#affffd',ms=13,mew=1.4)
    cb=fig.colorbar(mesh,cax=fig.add_axes([.363,.798,.30,.011]),orientation='horizontal',ticks=[-40,-30,-20,-10,0,10])
    cb.ax.tick_params(labelsize=9,pad=1)
    fig.text(.678,.795,'dB  /  参考 1 rad/s',fontsize=10,color=SUB)
    for j,(key,title) in enumerate([('phase_deg','右肩基波相位  (°)'),('h3_percent','右肩角度三次 / 基波  (%)')]):
        ax=axes[1,j]
        panel(ax,title)
        freq_axis(ax)
        ax.set_xlabel('指令瞬时频率  (Hz)')
        ax.axvline(2.8,color='#a9bdc9')
        for tag,k,c,ls in [('pre','q',PRE,'-'),('post','q',POST,'-'),('post','own',MODEL,'--')]:
            if k not in pair[tag]:continue
            y=series(rows,tag,output=k)[key]
            ax.plot(FREQ,y,color=c,ls=ls,lw=2.1)
            mark(ax,2.8,y[40],c)
            if tag=='post':
                ax.text(.04,.14 if not j else .9 if k=='q' else .78,
                        (f'实测  {y[40]:.2f}' if k=='q' else f'PACE  {y[40]:.2f}'),color=c,
                        fontsize=11,weight='bold',transform=ax.transAxes if j else
                        matplotlib.transforms.offset_copy(ax.transAxes,fig=fig,y=0 if k=='q' else -16,units='points'))
    save(fig,'harmonics','圆圈标记 2.8 Hz 激励对应的位置。时频图中的 3f 随指令频率一起升高，单次上扫无法据此确定 8.4 Hz 处有结构模态。')


def interactive(t,pair,rows):
    """Refresh the offline viewer's data block, preserving its HTML and scripts."""
    payload = {}
    for j,axis in enumerate(AXES):
        obj = {}
        for tag,channel in [('pre','q'),('post','q'),('post','own'),('post','other_friction'),('post','other_lag_only')]:
            name = tag if channel=='q' else channel
            freq = series(rows,tag,axis,channel)
            obj[name] = {k:np.round(v,5).tolist() for k,v in freq.items()
                         if k in ('gain_db','phase_deg','h3_percent','tau1_Nm','error_gain')}
            obj[name]['angle']=np.round(np.rad2deg(pair[tag][channel][500:10500,j]),5).tolist()
        obj['cmd']=np.round(np.rad2deg(pair['pre']['u'][500:10500,j]),5).tolist()
        payload[axis]=obj
    file = OUT/'index.html'
    template = file.read_text(encoding='utf-8')
    tag = '<script type="application/json" id="signals">'
    start = template.index(tag)+len(tag)
    end = template.index('</script>',start)
    file.write_text(template[:start]+json.dumps(payload,separators=(',',':'),allow_nan=False)+template[end:],encoding='utf-8')


def main():
    t, phase, pair = inputs()
    require(all('own' in s for s in pair.values()), 'Expected the original shoulder FIM replay archives')
    times, response = analyze(t,phase,pair)
    OUT.mkdir(parents=True,exist_ok=True)
    save_csv('summary.csv',times)
    save_csv('response.csv',response)
    figures(t,pair,response)
    interactive(t,pair,response)
    print('Updated', OUT)


if __name__ == '__main__':
    main()
