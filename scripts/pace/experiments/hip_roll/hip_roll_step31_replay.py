"""Offline paired S800 replays. Use --hz 1000 and --hz 200, no optimization."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll import ROOT
from experiment_utils import (select_leg_sweep, actuator_metadata, validate_recording,
                              configure_s800_multirate, multirate_metadata, configure_delay)
from experiments.hip_roll.hip_roll_fim_replay import STEPS, SOURCES, REPORTS, load
from experiments.hip_roll.hip_roll_step25 import DELAYS, load_data

OUT = REPORTS / "hip_roll_step31_20261216"
FIT = ROOT / "logs/pace/step25_hip_1000_20261215"
GROUPS = list(SOURCES)
SCALES = (.5, 1, 2)


def inputs():
    data = load(GROUPS[0], "snapshot_config")
    names = data["joint_order"]
    ix = select_leg_sweep(names, "hip_roll")
    recordings = load_data(names, ix)
    final = torch.load(FIT/"final_cross.pt", map_location="cpu", weights_only=True)
    assert final["targets"] == GROUPS and final["timing"] == multirate_metadata()
    models = {"legacy": {}, **{case: {} for case in DELAYS}}
    for j, g in enumerate(GROUPS):
        old = load(g, "snapshot_config")
        for key in ("dof_pos", "des_dof_pos", "time"):
            assert torch.equal(old[key], recordings[g][key])
        for key in ("kp", "kd"):
            assert torch.equal(old["experiment"][key], recordings[g]["experiment"][key])
        assert torch.equal(final["measured"][j], old["dof_pos"][:, ix])
        # Legacy executor rounds in 5 ms ticks BEFORE conversion to ms.
        p = load(g, "historical_best_params_from_tensorboard").clone()
        p[-1] = 5*p[-1].round()
        models["legacy"][g] = p
    for i, (case, g) in enumerate(final["cells"]):
        p = final["params"][i].clone()
        p[-1] = p[-1].round()
        assert DELAYS[case] is None or p[-1] == DELAYS[case]
        models[case][g] = p
    cfg = torch.load(next((FIT/"A_free"/GROUPS[0]).glob("*/config.pt")), map_location="cpu", weights_only=True)
    assert cfg["joint_order"] == names and cfg["fit"]["timing"] == final["timing"]
    return names, ix, recordings, models, cfg["bounds"], final


def design(hz, ix, n, models, bounds):
    """Same scenario order on both clocks. Never round an 8 ms delay to 10 ms."""
    columns = [k*n+i for k in range(4) for i in ix] + [4*n]
    frozen = [i for i in range(4*n) if i not in columns]
    ref = models["legacy"]["high_kp"]
    cases = {}
    for case, anchors in models.items():
        if hz == 200 and case == "A_free":
            continue
        for target in GROUPS:
            for g, p in anchors.items():
                assert torch.equal(p[frozen], ref[frozen])
                prefix = f"{case}/{target}/{g}"
                cases[prefix] = p
                for scale in SCALES:
                    for k, step in enumerate(STEPS):
                        for sign in (-1, 1):
                            trial = p.clone()
                            trial[columns[k]] += sign*scale*step
                            # Outside fit bounds use the forward derivative (re-use nominal).
                            if trial[columns[k]] < bounds[columns[k], 0]:
                                trial = p
                            cases[f"{prefix}/d/{scale}/{k}/{sign}"] = trial
                for delta in ((-5, 5) if hz == 200 else (-5, -1, 1, 5)):
                    trial = p.clone()
                    trial[-1] += delta
                    cases[f"{prefix}/lag/{delta}"] = trial
                if target != g:
                    for mask in range(32):
                        trial = p.clone()
                        for k, col in enumerate(columns):
                            if mask & (1 << (k//2)):
                                trial[col] = anchors[target][col]
                        cases[f"{prefix}/swap/{mask}"] = trial
                if target == g:
                    for mass in (.01,.02,.04,.06,.08,.10,.14,.18):
                        trial = p.clone()
                        trial[ix] = mass
                        cases[f"{prefix}/mass/{mass}"] = trial
    for repeat in range(4):
        for key in list(cases):
            if key.count("/") == 2:
                cases[f"{key}/rep/{repeat}"] = cases[key]
    p = torch.stack(list(cases.values()))
    assert torch.isfinite(p).all() and (p[:, -1] % (1000//hz) == 0).all()
    assert (p[:, columns] >= bounds[columns,0]).all() and (p[:, columns] <= bounds[columns,1]).all()
    return list(cases), p, columns


def run(args):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa: F401
    from pace_sim2real import CMAESOptimizer
    names, ix, records, models, bounds, final = inputs()
    n = len(names)
    keys, params, cols = design(args.hz, ix, n, models, bounds)
    task = "Isaac-Pace-S800-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=len(keys))
    assert list(cfg.sim2real.joint_order) == names
    cfg.seed = 0
    first = records[GROUPS[0]]
    if args.hz == 1000:
        configure_s800_multirate(cfg, first, "torque")
    else:
        cfg.scene.ground = cfg.scene.sky_light = None
        cfg.sim.dt, cfg.decimation = .005, 1
        configure_delay(cfg, "torque")
    attrs = (("stiffness", "kp"), ("damping", "kd"))
    for attr, key in attrs:
        setattr(cfg.scene.robot.actuators["joints"], attr, dict(zip(names, first["experiment"][key].tolist())))
    env = gym.make(task, cfg=cfg)
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    drive = robot.actuators["joints"]
    ids = torch.tensor([robot.joint_names.index(k) for k in names], device=device, dtype=torch.int32)
    order = torch.tensor([GROUPS.index(k.split('/')[1]) for k in keys], device=device)
    sim_ix = torch.tensor([names.index(k) for k in robot.joint_names], device=device)[drive.joint_indices]
    env.reset()
    for attr, key in attrs:
        vals = torch.stack([d["experiment"][key] for d in records.values()]).to(device)
        getattr(drive, attr).copy_(vals[order][:,sim_ix])
    p = params.clone()
    p[:,-1] /= 1000//args.hz
    writer = SimpleNamespace(sim_params=p.to(device), device=device, armature_idx=slice(0,n),
                            damping_idx=slice(n,2*n), friction_idx=slice(2*n,3*n),
                            bias_idx=slice(3*n,4*n), delay_idx=4*n)
    pos = torch.stack([d["dof_pos"][0] for d in records.values()]).to(device)
    CMAESOptimizer.update_simulator(writer, robot, ids, pos[order])
    meta = actuator_metadata(env,cfg,ids,"torque")
    for j, (g, data) in enumerate(records.items()):
        for attr, key in attrs:
            meta[key][sim_ix.cpu()] = getattr(drive,attr)[keys.index(f"legacy/{g}/{g}")].cpu()
        validate_recording(data,names,ix,meta,allow_real_delay_override=True,s800_multirate=args.hz==1000)
    cmd = first["des_dof_pos"].to(device)
    physical = torch.empty(len(keys),len(cmd),2,device=device)
    with torch.inference_mode():
        actions = torch.zeros(env.action_space.shape,device=device)
        for frame in range(len(cmd)):
            physical[:,frame] = robot.data.joint_pos[:,ids[ix]]
            actions[:,ids] = cmd[frame]
            _,_,terminated,truncated,_ = env.step(actions)
            if torch.any(terminated | truncated):
                raise RuntimeError("Unexpected reset")
            if frame % 550 == 0:
                print("PROGRESS", args.hz, len(keys), frame, flush=True)
    if args.hz == 1000:
        assert (drive.physics_ticks,drive.pd_ticks) == (22000,11000)
    pred = physical.cpu() - params[:,None,3*n:4*n][:,:,ix]
    assert torch.isfinite(pred).all()
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out/f"replay_{args.hz}.npz", keys=keys, params=params[:,cols].numpy(),
        pred=pred.numpy(), observed=final["measured"].numpy(), targets=GROUPS,
        time=first["time"].numpy(), steps=STEPS, command=cmd.cpu()[:,ix].numpy(),
        hz=args.hz, device=str(device), prior_cross=final["trajectory"].numpy(), cells=final["cells"],
        lower=bounds[cols,0].numpy(), upper=bounds[cols,1].numpy())
    print("RESULT",args.hz,pred.shape,flush=True)
    env.close()


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    parser.add_argument("--hz", type=int, choices=(200,1000), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args)
    try:
        run(args)
    finally:
        app.app.close()
