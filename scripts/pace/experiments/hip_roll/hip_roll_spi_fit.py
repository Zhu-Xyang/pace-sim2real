"""Optional CMA-ES fits of the same S800 motor vector. Explicit user launch only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

if not __package__:
    import _bootstrap  # noqa: F401

from experiments.hip_roll.hip_roll_spi import PARAMS, SEED, TRAIN, N, clips, columns, loss, make_batch, rollout, setup, status
from experiments.hip_roll.hip_roll_step32 import atomic, table

# Physical step per unit of the local CMA coordinate, shared across all objectives.
SCALE = torch.tensor([.02, .02, .4, .4, .4, .4, .004, .004])


def expand_candidates(anchor, cols, z):
    """Both recordings always share all candidate parameters, including the fixed 10 ms lag."""
    z = torch.as_tensor(np.asarray(z), dtype=anchor.dtype)
    if z.ndim != 2 or z.shape[1] != len(PARAMS) or not torch.isfinite(z).all():
        raise ValueError("Expected [population, 8] local coordinates")
    p = anchor.repeat(len(z),1)
    p[:,cols] += z*SCALE
    return p[:,None,:].expand(-1,len(TRAIN),-1)


def objective(pred, truth, mode, starts, lengths):
    if mode == "spi":
        return loss(pred,truth,lengths)
    if pred.shape[2:] != (1,N-1,2):
        raise ValueError("Expected one full rollout per candidate and recording")
    if mode == "pace":
        # Frame 0 is exactly observed. Include its zero residual in the denominator.
        return (pred-truth).square().sum((2,3,4))/(2*N)
    if mode != "matched":
        raise ValueError("Unknown objective")
    # Continuous predictions begin at index 1. Match the SPI frame multiplicities
    # exactly, including overlaps, but never reset inside the recording.
    ix = (torch.as_tensor(starts,device=pred.device)[:,None]
          + torch.arange(int(max(lengths)),device=pred.device))
    return loss(pred[:,:,0,ix],truth[:,0,ix],lengths)


def fit(s,args):
    from cmaes import CMA
    continuous = args.objective != "spi"
    starts, lengths = clips(args.clips,args.seed)
    b = make_batch(s,TRAIN,args.population,[0] if continuous else starts,
                   N-1 if continuous else int(max(lengths)),continuous=continuous)
    cols = columns(s)
    anchor = s.models["B_10ms"]["high_kd"].clone()
    bounds = ((s.bounds[cols].double()-anchor[cols,None])/SCALE[:,None]).numpy()
    opt = CMA(mean=np.zeros(8),sigma=1.,bounds=bounds,population_size=args.population,seed=args.seed)
    settings = dict(vars(args), targets=TRAIN, starts=starts.tolist(), lengths=lengths.tolist(),
                    initial_model="B_10ms/high_kd", parameter_order=PARAMS, scale=SCALE.tolist(),
                    delay_ms=10, fitted_indices=cols, physics_hz=1000, pd_hz=500, sample_hz=200)
    atomic(args.output/"config.json",json.dumps(settings,default=str,indent=2))
    rows, best = [], float("inf")
    name = args.objective+"_fit"
    # Generation 0 measures the unchanged warm start, which also remains eligible.
    for generation in range(args.iterations+1):
        z = (np.stack([opt.ask() for _ in range(args.population)]) if generation
             else np.zeros((args.population,8)))
        params = expand_candidates(anchor,cols,z)
        pred = rollout(s,b,params)
        values = objective(pred,b.truth,args.objective,starts,lengths).cpu().numpy()
        costs = values.mean(1)
        if not np.isfinite(costs).all():
            raise ValueError("Nonfinite training cost")
        if generation:
            opt.tell([(x.copy(),float(c)) for x,c in zip(z,costs)])
        j = int(costs.argmin()) if generation else 0
        if float(costs[j]) < best:
            best, best_generation = float(costs[j]), generation
            winner = params[j,0].clone()
            tmp = args.output/"best.tmp"
            torch.save({name:winner},tmp)
            tmp.replace(args.output/"best.pt")
        row = dict(generation=generation,rmse_deg=np.rad2deg(np.sqrt(costs[j])),
                   best_generation=best_generation,best_deg=np.rad2deg(np.sqrt(best)),
                   **{g+"_deg": np.rad2deg(np.sqrt(values[j,i])) for i,g in enumerate(TRAIN)},
                   **dict(zip(PARAMS,winner[cols].tolist())))
        rows.append(row)
        table(args.output/"history.csv",rows)
        status(args.output, f"{name} {generation}/{args.iterations} best={row['best_deg']:.6f} deg")
    status(args.output,f"DONE {name}, best generation {best_generation}")


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=("pace","matched","spi"), required=True)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--iterations",type=int,default=100)
    parser.add_argument("--population",type=int,default=32)
    parser.add_argument("--clips",type=int,default=64)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 2 <= args.clips <= 1801 or args.population < 4 or args.iterations < 1:
        parser.error("Invalid clip count, population or iteration count")
    args.output.mkdir(parents=True,exist_ok=False)
    launcher = AppLauncher(args)
    try:
        count = args.population * len(TRAIN) * (args.clips if args.objective=="spi" else 1)
        s = setup(count,args.device)
        try:
            fit(s,args)
        finally:
            s.env.close()
    finally:
        launcher.app.close()
