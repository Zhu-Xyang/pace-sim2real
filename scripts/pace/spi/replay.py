"""Batched S800 clip replay. Isaac is imported only when a simulator is requested."""
from types import SimpleNamespace

import numpy as np
import torch

from experiment_utils import actuator_metadata, configure_s800_multirate, validate_recording
from wrist_diagnostic import WRISTS, configure as configure_wrists

MAX_DELAY_MS = 50  # S800 multirate buffer, one physics step per millisecond


def clip_plan(count, seed, *, first, last, minimum=10, maximum=400):
    """Inclusive frame bounds, even starts to align the 5 ms data grid with 2 ms PD."""
    lo, hi = (first+1)//2, (last-maximum)//2
    if minimum < 1 or maximum < minimum or lo < 0 or not 2 <= count <= hi-lo+1:
        raise ValueError("Window lengths or number of aligned starts do not fit the recording")
    starts = 2*np.rint(np.linspace(lo, hi, count)).astype(int)
    rng = np.random.default_rng(seed)
    unit = (np.arange(count)+rng.random(count))/count
    lengths = minimum + np.floor((maximum-minimum+1)*unit).astype(int)
    return starts, rng.permutation(lengths)


def covered_clip_plan(count, seed, *, begin, end, minimum, maximum):
    """Cover target frames [begin, end), retaining even PD-aligned resets.

    A reset at s predicts frames s+1 through s+length. Reserve the longest
    horizon for the tail, extending a short clip only if a gap would remain.
    """
    first = 2*((begin-1)//2)
    last_start = 2*((end-maximum)//2)
    if begin < 1 or end <= begin or first < 0 or last_start <= first:
        raise ValueError("Sweep cannot accommodate the requested horizons and prehistory")
    starts, lengths = clip_plan(count, seed, first=first, last=last_start+maximum,
                                minimum=minimum, maximum=maximum)
    longest = int(lengths.argmax())
    lengths[longest], lengths[-1] = lengths[-1], maximum
    reached = begin-1
    for i, start in enumerate(starts):
        # The following window cannot predict its own reset frame.
        needed = starts[i+1] if i+1 < count else end-1
        if reached < needed:
            lengths[i] = max(lengths[i], needed-start)
        if lengths[i] > maximum:
            raise ValueError("Coverage gap: increase --clips or the maximum horizon")
        reached = max(reached, start+lengths[i])

    frames = starts[:, None] + np.arange(1, maximum+1)
    valid = (frames <= (starts+lengths)[:, None]) & (frames >= begin) & (frames < end)
    hits = np.bincount(frames[valid]-begin, minlength=end-begin)
    if not hits.all() or not valid.any(axis=1).all():
        raise ValueError("Incomplete sweep coverage or empty clip")
    weights = np.zeros(frames.shape, dtype=np.float32)
    weights[valid] = 1.0 / hits[frames[valid]-begin] / (end-begin)
    return starts, lengths, weights


def weighted_mse(pred, truth, weights):
    """Normalized weights broadcast over candidates and optionally recordings."""
    if pred.ndim != 5 or pred.shape[1:] != truth.shape or weights.shape not in (
            pred.shape[2:4], pred.shape[1:4]):
        raise ValueError("Weights do not match replay dimensions")
    return ((pred-truth).square().mean(-1)*weights).sum((-1, -2))


def loss(pred, truth, lengths):
    """One frame-weighted position MSE per candidate and recording, ignoring padded tails."""
    lengths = torch.as_tensor(lengths, device=pred.device)
    if (pred.ndim != 5 or pred.shape[1:] != truth.shape or lengths.shape != (pred.shape[2],)
            or lengths.is_floating_point() or lengths.dtype == torch.bool
            or (lengths <= 0).any() or (lengths > pred.shape[-2]).any()):
        raise ValueError("Clip mask does not match predictions")
    mask = torch.arange(pred.shape[-2], device=pred.device) < lengths[:, None]
    return ((pred-truth).square().mean(-1)*mask).sum((-1, -2))/mask.sum()


def setup(records, selected, count, device, seed, delay_mode="torque"):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    import pace_sim2real.tasks  # noqa: F401

    task = "Isaac-Pace-S800-v0"
    cfg = parse_env_cfg(task, device=device, num_envs=count)
    cfg.seed = seed
    first = records[0]
    names, exp = first["joint_names"], first["experiment"]
    if exp["group"] == "arms":
        wrist = names.index(WRISTS[0])
        configure_wrists(cfg, float(exp["kp"][wrist]), float(exp["kd"][wrist]))
    if list(cfg.sim2real.joint_order) != names:
        raise ValueError("Joint order differs from S800 model")
    configure_s800_multirate(cfg, first, delay_mode)
    for attr, key in (("stiffness", "kp"), ("damping", "kd")):
        setattr(cfg.scene.robot.actuators["joints"], attr,
                {j: float(exp[key][i]) for i,j in enumerate(names) if j not in WRISTS})
    env = gym.make(task, cfg=cfg)
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    ids = torch.tensor([robot.joint_names.index(k) for k in names], device=device, dtype=torch.int32)
    order = torch.tensor([names.index(k) for k in robot.joint_names], device=device)
    drives = [(d, order[d.joint_indices]) for d in robot.actuators.values()]
    if any(d.delay_mode != delay_mode for d, _ in drives):
        env.close()
        raise ValueError("Actuator delay mode differs from the replay configuration")
    if sorted(torch.cat([ix for _,ix in drives]).tolist()) != list(range(len(names))):
        env.close()
        raise ValueError("Actuator mapping is not one-to-one")
    return SimpleNamespace(env=env, cfg=cfg, robot=robot, device=device, names=names, ix=selected,
                           ids=ids, drives=drives, bounds=cfg.sim2real.bounds_params.cpu().clone(),
                           records=dict(enumerate(records)))


def make_batch(s, targets, count, starts, steps, *, delay_ms=10, continuous=False,
               cold_model=None, zero_v_model=None):
    """Vectorize candidate × recording × window. None primes for any candidate delay."""
    starts = np.asarray(starts)
    if count < 1 or not len(targets) or len(set(targets)) != len(targets):
        raise ValueError("Expected at least one candidate and distinct recording keys")
    records = [s.records[k] for k in targets]
    sizes = [len(d["dof_pos"]) for d in records]
    max_lag = MAX_DELAY_MS if delay_ms is None else delay_ms
    if (starts.ndim != 1 or not len(starts) or not np.issubdtype(starts.dtype, np.integer)
            or np.any(starts % 2) or steps < 1 or not 0 <= max_lag <= MAX_DELAY_MS):
        raise ValueError("Invalid clip layout or delay")
    # Prime an even number of physics ticks so that the first simulated PD update is in phase.
    history_ms = 0 if continuous else max_lag + max_lag % 2
    if continuous:
        if list(starts) != [0] or steps != max(sizes)-1:
            raise ValueError("A continuous replay must span the complete recording")
    elif min(starts)*5 < history_ms or max(starts)+steps >= min(sizes):
        raise ValueError("A clip exceeds the recording or lacks prehistory")
    shape = (count, len(targets), len(starts))
    used, capacity = int(np.prod(shape)), s.env.unwrapped.num_envs
    if used > capacity:
        raise ValueError("Batch exceeds scene capacity")
    dev = s.device
    replica = torch.arange(capacity, device=dev).clamp_max(used-1)
    model = replica // (shape[1]*shape[2])
    group = replica // shape[2] % shape[1]
    start = torch.as_tensor(starts, device=dev)[replica % shape[2]]
    first_indices = {name:i*shape[2] for i,name in enumerate(targets)}

    def field(key):
        # For validation of unequal lengths, ignore every padded state in the report.
        return torch.nn.utils.rnn.pad_sequence([d[key] for d in records],batch_first=True).to(dev)

    q, v, u = map(field, ("dof_pos", "dof_vel", "des_dof_pos"))
    for j, size in enumerate(sizes):
        if size < u.shape[1]:
            u[j,size:] = u[j,size-1].clone()
    gains = {attr: torch.stack([d["experiment"][k] for d in records]).to(dev)[group]
             for attr,k in (("stiffness","kp"),("damping","kd"))}
    q0, v0 = q[group,start], v[group,start]
    if continuous:
        v0.zero_()  # match the original PACE whole-record baseline
    if zero_v_model is not None:
        v0[model == zero_v_model] = 0
    # Reconstruct past PD inputs. The last interpolated sample can use q0 and v0,
    # never measurements after the start. Recorded commands are held for 5 ms.
    history = []
    for t in range(-history_ms, 0):
        frame, remainder = divmod(t, 5)
        i = start+frame
        a = remainder/5.
        qq = torch.lerp(q[group,i], q[group,i+1], a)
        vv = torch.lerp(v[group,i], v[group,i+1], a)
        uu = u[group,i]
        if cold_model is not None:
            mask = (model == cold_model)[:,None]
            qq, vv, uu = (torch.where(mask, x, y) for x,y in
                          ((q0,qq), (v0,vv), (u[group,start],uu)))
        history.append((qq, vv, uu))
    idx = torch.as_tensor(starts,device=dev)[:,None]+torch.arange(1,steps+1,device=dev)
    return SimpleNamespace(shape=shape, used=used, targets=targets, q0=q0, v0=v0, gains=gains,
                           history=history, u=u, group=group, start=start, model=model,
                           truth=q[:,:,s.ix][:,idx], steps=steps, continuous=continuous,
                           first_indices=first_indices, checked=False, delay_ms=delay_ms)


def _check(s, b, bias):
    meta = actuator_metadata(s.env,s.cfg,s.ids,s.drives[0][0].delay_mode)
    for target, row in b.first_indices.items():
        for d, ix in s.drives:
            for attr,key in (("stiffness","kp"),("damping","kd")):
                meta[key][ix.cpu()] = getattr(d,attr)[row].cpu()
        validate_recording(s.records[target],s.names,s.ix,meta,
                           allow_real_delay_override=True,s800_multirate=True)
    torch.testing.assert_close(s.robot.data.joint_pos[:,s.ids]-bias,b.q0,atol=1e-6,rtol=0)
    torch.testing.assert_close(s.robot.data.joint_vel[:,s.ids],b.v0,atol=1e-6,rtol=0)
    for d,ix in s.drives:
        torch.testing.assert_close(d.encoder_bias,bias[:,ix])


@torch.inference_mode()
def rollout(s, b, params, *, physical=False):
    """Use one motor vector per candidate, optionally a distinct vector per diagnostic record."""
    from isaaclab.utils.types import ArticulationActions
    from pace_sim2real import CMAESOptimizer

    n = len(s.names)
    if params.ndim == 2:
        params = params[:,None,:].expand(-1,b.shape[1],-1)
    if params.shape != (*b.shape[:2],4*n+1) or not torch.isfinite(params).all():
        raise ValueError("Invalid parameter layout")
    lags = params[..., -1]
    if b.delay_ms is None:
        if not ((lags == lags.round()) & (lags >= 0) & (lags <= MAX_DELAY_MS)).all():
            raise ValueError("Free delay must be an integer within the S800 buffer")
    elif not (lags == b.delay_ms).all():
        raise ValueError("Delay must match the primed PD history")
    p = params.to(s.device)[b.model,b.group]
    s.env.reset()
    for d, ix in s.drives:
        for attr, values in b.gains.items():
            getattr(d,attr).copy_(values[:,ix])
    writer = SimpleNamespace(sim_params=p,device=s.device,armature_idx=slice(0,n),
                             damping_idx=slice(n,2*n),friction_idx=slice(2*n,3*n),
                             bias_idx=slice(3*n,4*n),delay_idx=4*n)
    CMAESOptimizer.update_simulator(writer,s.robot,s.ids,b.q0)
    if not b.continuous:
        s.robot.write_joint_velocity_to_sim(b.v0,joint_ids=s.ids)
    bias = p[:,3*n:4*n]
    if not b.checked:
        _check(s,b,bias)
        b.checked = True
    for d, ix in s.drives:
        zeros = torch.zeros_like(b.v0[:,ix])
        for q,v,u in b.history:
            action = ArticulationActions(joint_positions=u[:,ix],joint_velocities=zeros,joint_efforts=zeros)
            d.compute(action,q[:,ix]+d.encoder_bias,v[:,ix])
    actions = torch.zeros(s.env.action_space.shape,device=s.device)
    ids = s.ids if physical else s.ids[s.ix]
    y = torch.empty(b.used,b.steps,len(ids),device=s.device)
    for k in range(b.steps):
        actions[:,s.ids] = b.u[b.group,b.start+k]
        s.env.step(actions)
        y[:,k] = s.robot.data.joint_pos[:b.used,ids]
    ticks = 5*b.steps+len(b.history)
    if any((d.physics_ticks,d.pd_ticks) != (ticks,(ticks+1)//2) for d,_ in s.drives):
        raise RuntimeError("PD phase drift or reset in the middle of a window")
    if not torch.isfinite(y).all():
        raise ValueError("Nonfinite simulated position")
    if not physical:
        y -= bias[:b.used,None,s.ix]
    return y.reshape(*b.shape,b.steps,len(ids))
