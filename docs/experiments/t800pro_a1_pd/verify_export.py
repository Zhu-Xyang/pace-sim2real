"""CPU-only check for an exported T800 Pro actor. No Isaac Sim or robot connection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(checkpoint, clip):
    torch.set_num_threads(1)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state_dict"]
    paths = [checkpoint.parent / "exported" / n for n in ["policy.onnx", "policy_sdk.onnx"]]
    sessions = []
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    for p in paths:
        m = onnx.load(p)
        onnx.checker.check_model(m)
        weights = {w.name: onnx.numpy_helper.to_array(w) for w in m.graph.initializer}
        for key in [k for k in state if k.startswith("actor.")]:
            np.testing.assert_array_equal(weights[key], state[key].numpy())
        for key, size in [("obs_perm", 127), ("act_perm", 23)]:
            np.testing.assert_array_equal(np.sort(weights[key]), np.arange(size))
        sessions.append(ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]))
    full, sdk = sessions
    names = full.get_modelmeta().custom_metadata_map["joint_names"].split(",")
    with np.load(clip) as f:
        recorded = f["joint_names"].astype(str).tolist()
        assert len(names) == len(set(names)) == 23 and set(recorded) == set(names)
        ix = [recorded.index(n) for n in names]
        q, v = f["joint_pos"][:, ix], f["joint_vel"][:, ix]
        assert f["fps"].item() == 50
    rng = np.random.default_rng(42)
    peak = np.zeros(3)
    for i in range(len(q)):
        obs = rng.standard_normal((1,127), dtype=np.float32)
        a, pos, vel = full.run(["actions","joint_pos","joint_vel"],
                               {"obs":obs,"time_step":np.array([[i]],np.float32)})
        slim = sdk.run(["actions"], {"obs":obs})[0]
        assert a.shape == slim.shape == (1,23)
        for j, diff in enumerate([a-slim, pos-q[i], vel-v[i]]):
            assert np.isfinite(diff).all() and abs(diff).max() < 1e-5
            peak[j] = max(peak[j], abs(diff).max())
    return {"frames":len(q), "max_abs_action_diff":peak[0], "max_abs_ref_position_diff":peak[1],
            "max_abs_ref_velocity_diff":peak[2], "sha256":{p.name:digest(p) for p in [checkpoint,clip,*paths]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("clip", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.checkpoint, args.clip), indent=2))
