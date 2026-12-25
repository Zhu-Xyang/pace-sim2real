"""T800 Pro 维修后单关节环路整形。只读历史最优解，离线计算，无仿真器或训练依赖。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
import torch
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/t800pro_maintenance/loop_shaping"
URDF = ROOT / "assets_robot/t800pro/urdf/serial_t800pro_pace_22dof_no_hands.urdf"
LOG = ROOT / "logs/pace/t800pro_real_20261223"
DEC24 = ROOT / "logs/pace/t800pro_real_20261224"
RUNS = {
    "hip_pitch": ("chirp/03_hip_pitch",),
    "hip_roll": ("chirp/04_hip_roll",),
    "hip_yaw": ("idtd/09_hip_yaw",),
    "knee_pitch": ("idtd/10-80_knee_pitch",),
    "ankle_pitch": ("ankle_hold/05_ankle_pitch",),
    "ankle_roll": ("ankle_hold/06_ankle_roll",),
    "shoulder_pitch": ("idtd/11_shoulder_pitch",),
    "shoulder_roll": ("chirp/01_shoulder_roll",),
    "shoulder_yaw": ("chirp/02_shoulder_yaw", "wide/02_shoulder_yaw"),
    "elbow_pitch": ("idtd/14_elbow_pitch",),
    "elbow_yaw": ("idtd/15_elbow_yaw",),
    "hip_pitch_07": ("idtd/07_hip_pitch",),
    "hip_roll_08": ("idtd/08_hip_roll",),
}
# Keep recordings with different postures and holding gains in separate grids.
TRANSFER = {"idtd/07_hip_pitch": "chirp/03_hip_pitch", "idtd/08_hip_roll": "chirp/04_hip_roll",
            "idtd/09_hip_yaw": "pre/hip_yaw", "idtd/10-80_knee_pitch": "pre/knee_pitch"}
# Exploration points, not deployment settings. For other axes isolate a 25% Kp reduction.
PROBES = {"hip_pitch": (180, 22.8458), "shoulder_yaw": (60, .8), "shoulder_pitch": (60, 3.4)}
H = .002
FREQ = np.geomspace(.01, .5/H, 2201)
P_SCALE = np.arange(4, 33)/20
D_SCALE = np.arange(2, 51)/20


def write(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def load_run(model, run):
    """Use completed fits only. Label every transferred model, never borrow its replay error."""
    directory = DEC24 if run in TRANSFER or run.startswith("ankle_hold/") else LOG
    finished = list((directory/run).glob("*/mean_199.pt"))
    if not finished and run in TRANSFER:
        origin = TRANSFER[run]
        d = torch.load(ROOT/"data/t800pro_real/20261224"/(run+".pt"), map_location="cpu", weights_only=True)
        if origin.startswith("pre/"):
            from t800pro_fim import baseline_anchor
            cfg, param, _ = baseline_anchor(origin.split("/")[-1])
            donor = cfg["baseline"]
            b = dict(params=param["baseline"], generation=donor["winner_generation"])
        else:
            donor, b, *_ = load_run(model, origin)
        d["joint_order"] = donor["joint_order"]
        assert d["excited"] == donor["excited"]
        timing = donor["fit"]["timing"]
        np.testing.assert_allclose(np.diff(d["time"].numpy()), H, atol=1e-7)
    else:
        last, = finished
        d, b = [torch.load(last.parent/file, map_location="cpu", weights_only=True)
                for file in ("config.pt", "best_checkpoint.pt")]
        origin = run
        timing = d["fit"]["timing"]
        assert not d["fit"]["partial_diagnostic"] and 1 <= b["generation"] <= 200
    e = d["experiment"]
    assert e["hand_configuration"] == "no_hands" and not e["runtime_simulation"]
    assert e["urdf_sha256"] == hashlib.sha256(URDF.read_bytes()).hexdigest()
    assert list(model.names)[1:] == d["joint_order"] == d["joint_names"]
    assert timing["delay_mode"] == "torque" and timing["delay_step_ms"] == 2
    assert all(timing[k] == H for k in ("physics_dt", "pd_dt", "sample_dt"))
    assert (e["rest"], e["duration"], e["ramp"]) == (1, 20, 2)
    assert len(d["dof_pos"]) == 11000
    params = b["params"].numpy().astype(float)
    a, v, c, bias = params[:-1].reshape(4, model.nv)
    idx = [d["joint_order"].index(n) for n in d["excited"]]
    q = d["dof_pos"].numpy() + bias
    b["origin"] = origin
    residual = None
    if origin == run:
        residual = b["trajectory"].numpy() - q
        np.testing.assert_allclose(np.mean(np.sum(residual[:, idx]**2, axis=1)), b["score"], rtol=1e-4)
    return d, b, q, residual, idx, a, v, c, bias, round(params[-1])


def linearize(model, pose, idx, armature, viscous):
    """Fixed base, same-side chain with all its modes. Positions precede velocities."""
    n = len(idx)
    data = model.createData()
    section = np.ix_(idx, idx)
    mass = pin.crba(model, data, pose)[section] + np.diag(armature[idx])
    kg = pin.computeGeneralizedGravityDerivatives(model, data, pose)[section]
    gravity = pin.computeGeneralizedGravity(model, data, pose)[idx]
    np.testing.assert_allclose(mass, mass.T, atol=1e-10)
    np.testing.assert_allclose(kg, kg.T, atol=1e-10)
    zoh = np.zeros((3*n, 3*n))
    zoh[:n, n:2*n] = np.eye(n)
    zoh[n:2*n, :] = np.linalg.solve(mass, np.c_[-kg, -np.diag(viscous[idx]), np.eye(n)])
    disc = expm(H*zoh)
    return disc[:2*n, :2*n], disc[:2*n, 2*n:], mass, kg, gravity


def open_axis(ad, bd, delay, controller, target, freq):
    """Torque input before delay. Close the other PD loops, leaving target feedback open."""
    n = bd.shape[1]
    z = np.exp(2j*np.pi*freq*H)[:, None, None]
    plant = np.linalg.solve(z*np.eye(2*n) - ad, np.broadcast_to(bd, (len(freq), *bd.shape))) / z**delay
    held = controller.copy()
    held[target] = 0
    unit = np.broadcast_to(np.eye(n)[:, [target]], (len(freq), n, 1))
    transfer = plant @ np.linalg.solve(np.eye(n) + held@plant, unit)
    return transfer[:, target, 0], transfer[:, target+n, 0]


def closed_matrix(ad, bd, delay, controller, target, gains):
    """Exact discrete dynamics including the multi-axis torque FIFO."""
    n = bd.shape[1]
    f = np.repeat(controller[None], len(gains), axis=0)
    f[:, target, target], f[:, target, target+n] = gains.T
    if delay:
        size = (2+delay)*n
        a = np.zeros((len(f), size, size))
        a[:, :2*n, :2*n] = ad
        a[:, :2*n, 2*n:3*n] = bd
        a[:, 2*n:-n, 3*n:] = np.eye((delay-1)*n)
        a[:, -n:, :2*n] = -f
    else:
        a = ad - bd@f
    return a


def hip_diagnostic(model, pose, idx, a, visc, controller, target, common):
    """Check the hip-yaw hold and its unfitted armature in the 6 ms stress case."""
    yaw = 2
    assert "HIP_YAW" in model.names[idx[yaw]+1]
    rows = []
    hip_pd = controller[target, [target, target+len(idx)]][None]
    for factor in (.75, 1., 1.25):
        arm = a.copy()
        arm[idx[yaw]] *= factor
        ad, bd, *_ = linearize(model, pose, idx, arm, visc)
        for kd in (25., 20., 15.):
            f = controller.copy()
            f[yaw, yaw+len(idx)] = kd
            matrix = closed_matrix(ad, bd, 3, f, target, hip_pd)[0]
            poles, modes = np.linalg.eig(matrix)
            # Exclude real roots, select the strongest Yaw mode below 100 Hz.
            freq = np.angle(poles)/(2*np.pi*H)
            weights = abs(modes[:len(idx)])**2
            ratio = weights[yaw]/weights.sum(axis=0)
            i = np.argmax(np.where((freq > 1) & (freq < 100), ratio, -1))
            rows.append(dict(**common, delay_ms=6, yaw_kp=f[yaw,yaw], yaw_kd=kd,
                             yaw_armature=arm[idx[yaw]], rho=max(abs(poles)), mode_Hz=freq[i],
                             mode_radius=abs(poles[i]), yaw_q_fraction=ratio[i]))
    return rows


def margins(loop, freq):
    """All crossings, including a possible negative-real point at Nyquist."""
    size = len(loop)
    mag = abs(loop)
    sensitivity = 1/abs(1+loop)
    ms = sensitivity.max(axis=1)
    i, j = np.nonzero(np.diff(mag >= 1, axis=1))
    w = np.log(mag[i, j])/np.log(mag[i, j]/mag[i, j+1])
    cross = freq[j]*(freq[j+1]/freq[j])**w
    phase = np.angle(-((1-w)*loop[i, j] + w*loop[i, j+1]), deg=True)
    pm, fc = np.full(size, np.inf), np.full(size, np.nan)
    np.minimum.at(pm, i, phase)
    worst = phase == pm[i]
    fc[i[worst]] = cross[worst]
    pm[~np.isfinite(pm)] = np.nan
    i2, j2 = np.nonzero(np.diff(loop.imag >= 0, axis=1))
    x, y = loop[i2, j2], loop[i2, j2+1]
    real = (x.real*y.imag-y.real*x.imag)/(y.imag-x.imag)
    neg = np.maximum(-loop[:, -1].real, 0.)
    np.maximum.at(neg, i2, -real)
    gm = -20*np.log10(np.maximum(neg, 1e-30))
    gm[neg == 0] = np.inf
    return dict(fc_Hz=fc, PM_deg=pm, GM_dB=gm, Ms=ms, f_Ms_Hz=freq[sensitivity.argmax(axis=1)],
                crossings=np.bincount(i, minlength=size))


def examine(ad, bd, delay, controller, target, gains, freq=FREQ):
    q, v = open_axis(ad, bd, delay, controller, target, freq)
    chunks = []
    for start in range(0, len(gains), 128):
        g = gains[start:start+128]
        loop = g[:, :1]*q + g[:, 1:]*v
        values = margins(loop, freq)
        matrix = closed_matrix(ad, bd, delay, controller, target, g)
        values["rho"] = abs(np.linalg.eigvals(matrix)).max(axis=1)
        values["H_peak"] = (abs(g[:, :1]*q)/abs(1+loop)).max(axis=1)
        chunks.append(values)
    return {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}, q, v


def controls(pair, recorded, source):
    with (OUT.parent/"control_to_policy/gains.csv").open(encoding="utf-8-sig") as f:
        rows = [row for row in csv.DictReader(f) if pair.upper() in row["axis"]]
    def gains(key):
        pd = [(float(r[key+"_kp"]), float(r[key+"_kd"])) for r in rows]
        assert len(pd) == 2 and pd[0] == pd[1]
        return pd[0]
    baseline = np.array(gains("chirp"))
    reference = gains("idtd") if source.startswith("idtd/") else baseline
    np.testing.assert_allclose(reference, recorded, rtol=1e-6)
    kp, kd = PROBES.get(pair, (.75*recorded[0], recorded[1]))
    cases = dict(measured_PD=recorded, chirp_PD=baseline, policy_PD=gains("bm"), probe_PD=(kp, kd))
    if rows[0]["idtd_kp"]:
        cases["old_C_PD"] = (204., 14.8497715) if pair == "hip_pitch" else gains("idtd")
    if not np.isclose(kd, recorded[1]):
        cases.update(kp_only=(kp, recorded[1]), kd_only=(recorded[0], kd))
    if pair == "shoulder_yaw":
        cases.update(band_PD=(27, .6), legacy_PD=(17.89, .2107))
    ratios = np.array([(x, y) for x in P_SCALE for y in D_SCALE])
    return list(cases), ratios, np.vstack([*cases.values(), ratios*baseline])


def band_errors(command, measured, replay, ad, bd, steps, controller, t, kp, kd, fmax):
    # Single finite record, not a measured open-loop frequency response.
    freq = np.fft.rfftfreq(len(command), H)
    band = (freq >= .1) & (freq <= fmax)
    cmd, obs = np.fft.rfft([command, measured])[:, band]
    q, v = open_axis(ad, bd, steps, controller, t, freq[band])
    linear = cmd*kp*q/(1 + kp*q + kd*v)
    norm = np.linalg.norm
    return dict(linear_band_error_pct=100*norm(linear-obs)/norm(obs),
                replay_band_error_pct=None if replay is None else 100*norm(np.fft.rfft(replay)[band]-obs)/norm(obs))


def conditional_energy(columns):
    """Equal angle-noise assumption. Remove only the other of these two parameters."""
    energy = []
    for i in range(2):
        u, v = columns[i], columns[1-i]
        residual = u-v*((u@v)/(v@v))
        energy.append(residual@residual)
    return np.array(energy)


def local_information(model, pose, idx, a, visc, t, controller, delay, command, fmax, gains, step=.001):
    """Conditional spectral information relative to recorded PD for this one reference."""
    freq = np.fft.rfftfreq(len(command), H)
    mask = (freq >= .1) & (freq <= fmax)
    u = np.fft.rfft(command)[mask]
    p, k = gains[:, :1], gains[:, 1:]
    columns = []
    for which in range(2):
        predicted = []
        for sign in (1, -1):
            parameters = [a.copy(), visc.copy()]
            parameters[which][idx[t]] *= 1 + sign*step
            ad, bd, *_ = linearize(model, pose, idx, *parameters)
            pq, pv = open_axis(ad, bd, delay, controller, t, freq[mask])
            predicted.append(u*p*pq/(1+p*pq+k*pv))
        diff = (predicted[0]-predicted[1])/(2*step)
        columns.append(np.c_[diff.real, diff.imag])
    energies = np.array([conditional_energy(v) for v in zip(*columns)])
    return 100*energies/energies[0]


def bandwidth(h, dc):
    """First -3 dB crossing of the command-to-angle transfer relative to DC."""
    ratio = 20*np.log10(abs(h)/abs(dc))
    hits = np.flatnonzero((ratio[:-1] > -3) & (ratio[1:] <= -3))
    if not hits.size:
        return None
    j = hits[0]
    w = (ratio[j]+3)/(ratio[j]-ratio[j+1])
    return FREQ[j]*(FREQ[j+1]/FREQ[j])**w


def shoulder_check(model, pose, idx, a, visc, t, controller, delay, gains, common, alternatives):
    """Change only the frozen held Yaw armature and viscous drag; keep the 01 posture."""
    yaw = idx[2]
    assert "SHOULDER_YAW" in model.names[yaw+1]
    for label, (arm, drag) in alternatives.items():
        ap, vp = a.copy(), visc.copy()
        ap[yaw], vp[yaw] = arm[yaw], drag[yaw]
        ad, bd, *_ = linearize(model, pose, idx, ap, vp)
        values, *_ = examine(ad, bd, delay, controller, t, gains[:1])
        yield dict(**common, delay_ms=delay*2, yaw_model=label, armature=ap[yaw],
                   viscous=vp[yaw], **{k: v[0] for k, v in values.items()})


def update_board(models, cases, curves, grid, information):
    """Refresh only the embedded numeric payload, leaving notes and progress intact."""
    board = ROOT/"docs/t800pro_experiments.html"
    payload = dict(runs={}, grids={})
    for m in models:
        key = m["source"] + "/" + m["side"]
        payload["runs"][key] = dict(pair=m["pair"], f=m["fmax_Hz"], delay=m["delay_ms"],
                                    gen=m["generation"], origin=m["origin"], group=m["group"],
                                    fit=None if m["fit_RMSE_deg"] is None else round(m["fit_RMSE_deg"], 3), data={})
    for row in cases:
        if not row["nominal"] or row["pose"] != "center":
            continue
        target = payload["runs"][row["source"]+"/"+row["side"]]["data"]
        keys = ("kp", "kd", "fc_Hz", "PM_deg", "GM_dB", "Ms", "rho")
        target[row["case"]] = dict(values=[round(float(row[k]), 5) if np.isfinite(row[k]) else None for k in keys], line=[])
    for r in information:
        dest = payload["runs"][r["source"]+"/"+r["side"]]["data"][r["case"]]
        dest.update(band=None if r["bandwidth_Hz"] is None else round(r["bandwidth_Hz"], 3),
                    info=[round(r[k], 2) for k in ("armature_pct", "viscous_pct")] if r["valid"] else None)
    for row in curves:
        if .095 <= row["Hz"] <= 52:
            target = payload["runs"][row["source"]+"/"+row["side"]]["data"]
            target[row["case"]]["line"].append([round(float(row[k]), 4)
                                                for k in ("Hz", "L_dB", "phase_deg", "S")])
    for pair in RUNS:
        rows = [r for r in grid if r["group"] == pair]
        payload["grids"][pair] = {k: "".join("1" if r[k] else "0" for r in rows)
                                  for k in ("nom_pass", "screen")}
    page = board.read_text(encoding="utf-8")
    tag = '<script id="loop-data" type="application/json">'
    start = page.index(tag)+len(tag)
    end = page.index("</script>", start)
    board.write_text(page[:start] + json.dumps(payload, separators=(",", ":"), allow_nan=False) + page[end:],
                     encoding="utf-8")


def run(refresh_board=False):
    OUT.mkdir(exist_ok=True, parents=True)
    model = pin.buildModelFromUrdf(str(URDF))
    models, cases, grid, summary, curves, hold = [], [], [], [], [], []
    shoulder, information = [], []
    alternatives = {key: load_run(model, key)[5:7] for key in RUNS["shoulder_yaw"]}
    for group, runs in RUNS.items():
        pair = group.removesuffix("_07").removesuffix("_08")
        all_results, nominal_results = [], []
        for source in runs:
            d, b, q, residual, active, a, visc, friction, bias, steps = load_run(model, source)
            e = d["experiment"]
            kp, kd = (np.asarray(e[k], dtype=float) for k in ("kp", "kd"))
            assert len(active) == 2 and np.ptp(kp[active]) == np.ptp(kd[active]) == 0
            labels, ratios, gains = controls(pair, (kp[active[0]], kd[active[0]]), source)
            for axis in active:
                name = d["joint_order"][axis]
                side = name[-1]
                assert pair.upper() in name
                idx = [j for j, key in enumerate(d["joint_order"])
                       if key.endswith(side) and (j < 12) == (axis < 12)]
                t = idx.index(axis)
                controller = np.c_[np.diag(kp[idx]), np.diag(kd[idx])]
                core = q[1500:9500]
                poses = {"center": core.mean(axis=0)}
                for key, quantile in (("low", .10), ("high", .90)):
                    val = np.quantile(core[:, axis], quantile)
                    poses[key] = core[np.argmin(abs(core[:, axis]-val))]
                for posture, pose in poses.items():
                    ad, bd, m, kg, g = linearize(model, pose, idx, a, visc)
                    common = dict(pair=pair, group=group, source=source, origin=b["origin"], side=side, pose=posture)
                    if group == "hip_pitch":
                        hold.extend(hip_diagnostic(model, pose, idx, a, visc, controller, t, common))
                    if posture == "center":
                        cmd = d["des_dof_pos"][:, axis].numpy().astype(float)
                        measured = d["dof_pos"][:, axis].numpy().astype(float)
                        fmax = float(e["f1_per_joint"][axis])
                        replay = None if residual is None else residual[:, axis]+measured
                        err = band_errors(cmd, measured, replay, ad, bd,
                                          steps, controller, t, kp[axis], kd[axis], fmax)
                        infos = local_information(model, pose, idx, a, visc, t, controller, steps, cmd,
                                                  fmax, gains[:len(labels)])
                        dc = np.linalg.inv(kg + controller[:, :len(idx)])[t,t]
                        models.append(dict(**common, joint=name, generation=b["generation"], delay_ms=steps*2,
                                           kp=kp[axis], kd=kd[axis], fmax_Hz=fmax, armature=a[axis],
                                           viscous=visc[axis], friction=friction[axis], bias=bias[axis],
                                           angle_rad=pose[axis], mass_tt=m[t,t], kg_tt=kg[t,t], gravity_Nm=g[t],
                                           tracking_RMSE_deg=np.rad2deg(np.mean((cmd-measured)**2)**.5),
                                           fit_RMSE_deg=None if residual is None else np.rad2deg(np.mean(residual[:, axis]**2)**.5), **err))
                    for delay in range(max(0, steps-1), steps+2):
                        if pair == "shoulder_roll":
                            shoulder.extend(shoulder_check(model, pose, idx, a, visc, t, controller, delay, gains,
                                                           common, {"frozen": (a, visc), **alternatives}))
                        results, pq, pv = examine(ad, bd, delay, controller, t, gains)
                        all_results.append(results)
                        if delay == steps:
                            nominal_results.append(results)
                        for j, label in enumerate(labels):
                            p, k = gains[j]
                            cases.append(dict(**common, delay_ms=delay*2, nominal=delay == steps,
                                              case=label, kp=p, kd=k, **{key: v[j] for key,v in results.items()}))
                            if posture == "center" and delay == steps:
                                loop = p*pq + k*pv
                                # DC stiffness changes only in the target axis (rank-one inverse update).
                                h0 = p*dc/(1+(p-kp[axis])*dc)
                                valid = results["rho"][j] < 1 and results["rho"][0] < 1
                                bw = bandwidth(p*pq/(1+loop), h0) if valid else None
                                information.append(dict(**common, joint=name, case=label, kp=p, kd=k, valid=valid,
                                                        fc_Hz=results["fc_Hz"][j], PM_deg=results["PM_deg"][j],
                                                        bandwidth_Hz=bw, fmax_Hz=fmax,
                                                        armature_pct=infos[j,0] if valid else None,
                                                        viscous_pct=infos[j,1] if valid else None))
                                phase = np.rad2deg(np.unwrap(np.angle(loop)))
                                if phase[0] > 90:
                                    phase -= 360
                                for i in range(0, len(FREQ), 10):
                                    curves.append(dict(**common, case=label, Hz=FREQ[i],
                                                       L_dB=20*np.log10(abs(loop[i])), phase_deg=phase[i],
                                                       S=1/abs(1+loop[i]), H=abs(p*pq[i]/(1+loop[i]))))
        worst = {}
        for prefix, scenario in (("nom_", nominal_results), ("", all_results)):
            for k, fn in (("PM_deg", np.min), ("GM_dB", np.min), ("Ms", np.max), ("rho", np.max),
                          ("H_peak", np.max), ("crossings", np.max)):
                worst[prefix+k] = fn([r[k] for r in scenario], axis=0)
            worst[prefix+"pass"] = ((worst[prefix+"PM_deg"] >= 35) & (worst[prefix+"GM_dB"] >= 6)
                                    & (worst[prefix+"Ms"] <= 2) & (worst[prefix+"rho"] < 1))
        for j, (p, k) in enumerate(gains):
            w = {key: v[j] for key, v in worst.items()}
            w["screen"] = w.pop("pass")
            record = dict(pair=pair, group=group, sources="+".join(runs), origin=b["origin"] if len(runs) == 1 else "+".join(runs),
                          kp=p, kd=k, scenarios=len(all_results), **w)
            if j < len(labels):
                summary.append(dict(case=labels[j], **record))
            else:
                x, y = ratios[j-len(labels)]
                grid.append(dict(p_scale=x, d_scale=y, old_box=.6 <= x <= 1.35 and .5 <= y <= 1.25, **record))
        rows = [r for r in grid if r["group"] == group]
        print(group, "pass", sum(r["screen"] for r in rows), "/", len(rows),
              "outside old box", sum(r["screen"] and not r["old_box"] for r in rows), flush=True)
    for name, rows in (("models", models), ("cases", cases), ("grid", grid),
                       ("summary", summary), ("curves", curves), ("hip_hold", hold),
                       ("shoulder_hold", shoulder), ("information", information)):
        write(name+".csv", rows)
    if refresh_board:
        update_board(models, cases, curves, grid, information)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-board", action="store_true", help="刷新看板中嵌入的环路数值和曲线")
    run(parser.parse_args().update_board)
