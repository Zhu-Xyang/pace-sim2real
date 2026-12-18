"""Fit S800 motor parameters from real recordings using PACE and SPI clips."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiment_utils import expand_fit_bounds, multirate_metadata
from spi.records import ROOT, DT, default_prior, load_records, select_joints
from spi.replay import (MAX_DELAY_MS, clip_plan, covered_clip_plan, loss, make_batch, rollout,
                        setup, weighted_mse)

BLOCKS = ("armature", "viscous", "friction", "bias")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="Training capture directories or .pt files")
    parser.add_argument("--validate", nargs="+", default=[], help="Separate captures for full replay only")
    parser.add_argument("--joint", default="auto", help="auto, bilateral type, full name or comma-separated list")
    parser.add_argument("--warm-start", type=Path, help="Full PACE parameter tensor. Delay is overridden.")
    parser.add_argument("--delay-mode", choices=("command", "torque"), default="torque",
                        help="Delay targets before PD or held effort after PD (default: torque)")
    parser.add_argument("--delay-ms", type=int, default=10,
                        help="Fixed delay, or initial delay with --free-delay (0..50 ms, default 10)")
    parser.add_argument("--free-delay", action="store_true",
                        help="Fit one shared integer delay (0..50 ms) along with motor parameters")
    parser.add_argument("--clips", type=int, default=64, help="Clip starts per recording")
    parser.add_argument("--horizon-ms", type=int, nargs=2, default=[50,2000], metavar=("MIN","MAX"))
    parser.add_argument("--full-weight", type=float, metavar="W",
                        help="Cover the entire sweep with time-balanced clips and mix in W (0..1) "
                             "of continuous whole-record MSE. Omit for legacy SPI.")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--seed", type=int, default=331)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="New output directory. Defaults to logs/pace/spi/<group>_<time>")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check inputs and plan on CPU without fitting")
    modes.add_argument("--probe", action="store_true", help="Evaluate the selected loss at the prior, no fitting")
    args = parser.parse_args(argv)
    if not 0 <= args.delay_ms <= MAX_DELAY_MS or args.iterations < 1 or args.population < 4:
        parser.error("Require delay 0..50 ms, positive iterations and population >= 4")
    if any(h <= 0 or h % 5 for h in args.horizon_ms):
        parser.error("Horizons must be positive multiples of 5 ms")
    if args.full_weight is not None and not 0 <= args.full_weight <= 1:
        parser.error("--full-weight must be in [0, 1]")
    return args


def prepare(args):
    records = load_records(args.data + args.validate)
    selected = select_joints(records, args.joint)
    names = records[0]["joint_names"]
    n = len(names)
    train = records[:len(args.data)]
    rest = [round(d["experiment"]["rest"]/DT) for d in train]
    minimum, maximum = (h//5 for h in args.horizon_ms)
    max_lag = MAX_DELAY_MS if args.free_delay else args.delay_ms
    history = (max_lag+max_lag%2+4)//5
    weights = sweep = None
    if args.full_weight is None:
        last = min(len(d["time"])-max(1,r) for d,r in zip(train,rest))
        starts, lengths = clip_plan(args.clips, args.seed, first=max(max(rest), history),
                                    last=last, minimum=minimum, maximum=maximum)
    else:
        sweeps = {(r, len(d["time"])-r) for d,r in zip(train,rest)}
        if len(sweeps) != 1:
            raise ValueError("Balanced clips require matching training sweep intervals")
        sweep = sweeps.pop()
        begin, end = sweep
        starts, lengths, weights = covered_clip_plan(
            args.clips, args.seed, begin=begin, end=end, minimum=minimum, maximum=maximum)
        if starts[0] < history or starts[-1]+maximum >= min(len(d["time"]) for d in train):
            raise ValueError("Insufficient rest for PD history or padded clip replay")
        print(f"Sweep [{begin}, {end}): {end-begin}/{end-begin} frames, overlap balanced | "
              f"MSE weights: full={args.full_weight:g}, clips={1-args.full_weight:g}")
    prior = (args.warm_start or default_prior(train[0])).expanduser().resolve()
    anchor = torch.load(prior,map_location="cpu",weights_only=True)
    if not isinstance(anchor,torch.Tensor) or anchor.shape != (4*n+1,) or not torch.isfinite(anchor).all():
        raise ValueError(f"Expected a finite PACE vector of length {4*n+1} in {prior}")
    anchor = anchor.float().clone()
    if (anchor[:3*n] < 0).any():
        raise ValueError("Invalid negative motor parameters")
    anchor[-1] = args.delay_ms
    cols = [k*n+j for k in range(4) for j in selected]
    if args.free_delay:
        cols.append(4*n)
    joints = [names[i] for i in selected]
    label = "_".join(dict.fromkeys(name[4:-2].lower() for name in joints))
    if len(selected) == 10 and train[0]["experiment"]["group"] == "arms":
        label = "arms"
    count = (1 if args.full_weight == 1 else args.clips)*len(train)*(1 if args.probe else args.population)
    delay = f"free 0..{MAX_DELAY_MS} ms, initial {args.delay_ms} ms" if args.free_delay else f"{args.delay_ms} ms"
    print(f"S800 {n} DoF | {', '.join(joints)} | {len(cols)} parameters | {args.delay_mode} delay {delay}")
    print(f"{len(train)} training, {len(args.validate)} held out | {args.clips} clips per record | "
          f"{count} parallel environments\nInitial parameters: {prior}",flush=True)
    return SimpleNamespace(records=records, train=list(range(len(train))), names=names, selected=selected,
                           anchor=anchor, prior=prior, cols=cols, label=label, count=count, free_delay=args.free_delay,
                           starts=starts, lengths=lengths, joints=joints, weights=weights, sweep=sweep)


def candidates(plan, z, scale):
    """Keep CMA coordinates continuous, but evaluate and save the applied millisecond lag."""
    x = torch.as_tensor(z,dtype=plan.anchor.dtype)
    if x.ndim != 2 or x.shape[1] != len(plan.cols) or not torch.isfinite(x).all():
        raise ValueError("Invalid candidate batch")
    p = plan.anchor.repeat(len(x),1)
    p[:,plan.cols] += x*scale
    if plan.free_delay:
        p[:, -1].round_()
    return p


def status(out, message):
    line = f"{datetime.now():%F %T}  {message}"
    print(line,flush=True)
    if out is not None:
        tmp = out/"status.tmp"
        tmp.write_text(line+"\n")
        tmp.replace(out/"status.txt")


def table(path, rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parameter_rows(plan, p):
    blocks = p[:-1].reshape(4,-1)
    return [dict(joint=plan.names[j], **dict(zip(BLOCKS,blocks[:,j].tolist())), delay_ms=int(p[-1]))
            for j in plan.selected]


def training_objective(s, plan, args, pop):
    """Reuse the scene for both passes. Only training recordings enter either batch."""
    w = args.full_weight
    delay = None if args.free_delay else args.delay_ms
    if w != 1:
        clips = make_batch(s, plan.train, pop, plan.starts, int(plan.lengths.max()),
                           delay_ms=delay)
        if w is not None:
            clip_weights = torch.as_tensor(plan.weights, device=s.device)
    if w:
        sizes = [len(plan.records[i]["time"]) for i in plan.train]
        steps = max(sizes)-1
        full = make_batch(s, plan.train, pop, [0], steps, continuous=True, delay_ms=delay)
        # Frame zero is initialized exactly from the encoder. Count its zero
        # residual in the denominator just as in the final full-record report.
        n = torch.tensor(sizes, device=s.device)[:, None, None]
        full_weights = (torch.arange(1, steps+1, device=s.device) < n).float()/n

    def evaluate(params):
        segment = whole = None
        if w != 1:
            pred = rollout(s, clips, params)
            segment = (loss(pred, clips.truth, plan.lengths) if w is None
                       else weighted_mse(pred, clips.truth, clip_weights))
        if w:
            whole = weighted_mse(rollout(s, full, params), full.truth, full_weights)
        if not w:
            combined = segment
        elif w == 1:
            combined = whole
        else:
            combined = (1-w)*segment + w*whole
        return combined, segment, whole

    return evaluate


def search_space(plan, simulator_bounds):
    bounds = expand_fit_bounds(simulator_bounds,plan.selected,3.)[plan.cols].double()
    mean = plan.anchor[plan.cols,None]
    if (mean < bounds[:,0:1]).any() or (mean > bounds[:,1:2]).any():
        raise ValueError("Selected initial values outside expanded PACE bounds")
    # Preserve Step 3's local coordinate scales, bounded for small motors.
    cap = torch.tensor([.02,.4,.4,.004]).repeat_interleave(len(plan.selected))
    if plan.free_delay:
        if bounds[-1].tolist() != [0, MAX_DELAY_MS]:
            raise ValueError("Unexpected S800 delay bounds")
        cap = torch.cat((cap, torch.tensor([5.])))  # one command period
    scale = torch.minimum(cap,.2*(bounds[:,1]-bounds[:,0]).float())
    return bounds, mean, scale


def fit(s, plan, args, out):
    """Select the winner by training MSE and reserve held-out data for validation."""
    pop = 1 if args.probe else args.population
    evaluate = training_objective(s, plan, args, pop)
    if args.probe:
        for label, values in zip(("objective", "clips", "full"), evaluate(plan.anchor[None])):
            if values is not None:
                print(f"Fixed-parameter {label} RMSE (deg): {values.sqrt().rad2deg()[0].tolist()}")
        return

    from cmaes import CMA
    bounds, mean, scale = search_space(plan, s.bounds)
    opt = CMA(mean=np.zeros(len(plan.cols)),sigma=1.,seed=args.seed,population_size=pop,
              bounds=((bounds-mean)/scale[:,None]).numpy())
    config = dict(vars(args),timing=multirate_metadata(args.delay_mode),joint_names=plan.names,selected=plan.joints,
                  inputs=[r["recording_path"] for r in plan.records],prior=plan.prior,
                  starts=plan.starts.tolist(),lengths=plan.lengths.tolist(),sweep_frames=plan.sweep,
                  scale=scale.tolist(),active_bounds=bounds.tolist())
    (out/"config.json").write_text(json.dumps(config,default=str,indent=2))
    best = float("inf")
    status(out, "Evaluating initial parameters (generation 0)")
    with (out/"history.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["generation","rmse_deg","best_generation","best_deg"]+
                        [f"train_{i}_deg" for i in plan.train]+["clip_deg","full_deg",
                                                               "delay_ms","best_delay_ms"])
        for generation in range(args.iterations+1):
            # Include the unmodified initial model in the comparison.
            z = (np.stack([opt.ask() for _ in range(pop)]) if generation
                 else np.zeros((pop,len(plan.cols))))
            params = candidates(plan,z,scale)
            combined, segment, whole = evaluate(params)
            values = combined.cpu().numpy()
            scores = values.mean(1)
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite objective")
            if generation:
                opt.tell([(x.copy(),float(c)) for x,c in zip(z,scores)])
            idx = int(scores.argmin()) if generation else 0
            if scores[idx] < best:
                best, best_gen, winner = float(scores[idx]),generation,params[idx].clone()
                torch.save(winner,out/"best.tmp")
                (out/"best.tmp").replace(out/"best.pt")
                table(out/"parameters.csv",parameter_rows(plan,winner))
            deg = np.rad2deg(np.sqrt(best))
            parts = [float(v[idx].mean().sqrt().rad2deg()) if v is not None else None
                     for v in (segment, whole)]
            writer.writerow([generation,np.rad2deg(np.sqrt(scores[idx])),best_gen,deg,
                             *np.rad2deg(np.sqrt(values[idx])), *parts, int(params[idx,-1]), int(winner[-1])])
            f.flush()
            detail = (f"  current clips={parts[0]:.6f} full={parts[1]:.6f} deg"
                      if None not in parts else "")
            if args.free_delay:
                detail += f"  best_delay={int(winner[-1])} ms"
            status(out,f"generation {generation}/{args.iterations}  best {deg:.6f} deg at {best_gen}{detail}")
    del evaluate
    validate(s,plan,args,out,winner)


def validate(s, plan, args, out, winner):
    """Continuous, no interior resets. Only report actual frames for each record."""
    status(out,f"Full-record validation  {args.delay_mode} delay={int(winner[-1])} ms")
    rows = []
    size = s.env.unwrapped.num_envs
    if len(plan.names)==22:
        from s800_clearance import LegClearance, with_midpoints
        checker = LegClearance(ROOT/"assets_robot/robot_s/urdf/serial_robot_s_pace_22dof.urdf",plan.names)
    for first in range(0,len(plan.records),size):
        ids = list(range(first,min(first+size,len(plan.records))))
        end = max(len(plan.records[i]["time"]) for i in ids)
        b = make_batch(s,ids,1,[0],end-1,continuous=True,delay_ms=int(winner[-1]))
        result = rollout(s,b,winner[None],physical=True)[0,:,0].cpu()
        bias = winner[3*len(plan.names):-1]
        for j,i in enumerate(ids):
            record = plan.records[i]
            q = record["dof_pos"]
            physical = torch.cat([(q[:1]+bias),result[j,:len(q)-1]])
            pred = (physical-bias)[:,plan.selected]
            err = torch.rad2deg(pred-q[:,plan.selected])
            row = dict(split="train" if i in plan.train else "held_out",record=record["recording_path"],
                       rmse_deg=err.square().mean().sqrt().item(),
                       **dict(zip(plan.joints,err.square().mean(0).sqrt().tolist())))
            if len(plan.names)==22:
                screen = checker.check(with_midpoints(physical.numpy()),margin=.02,joint_margin=.01)
                row.update(geometry_pass=screen["passed"],gap_m=screen["min_gap_lower_bound_m"])
            rows.append(row)
    table(out/"validation.csv",rows)
    status(out,f"DONE {len(plan.train)} training and {len(args.validate)} held-out full replays  "
               f"{args.delay_mode} delay={int(winner[-1])} ms")


def main():
    args = parse_args()
    try:
        plan = prepare(args)
    except (ValueError,FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.check:
        return
    out = None
    if not args.probe:
        out = args.output or ROOT/"logs/pace/spi"/f"{plan.label}_{datetime.now():%Y%m%d_%H%M%S}"
        out.mkdir(parents=True,exist_ok=False)
        print(f"Output: {out}",flush=True)
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True,device=args.device)
    try:
        s = setup(plan.records,plan.selected,plan.count,args.device,args.seed,delay_mode=args.delay_mode)
        try:
            fit(s,plan,args,out)
        finally:
            s.env.close()
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
