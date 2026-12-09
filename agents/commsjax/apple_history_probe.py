"""Evaluate learned apple pairs at checkpoints under matched input ablations."""
import argparse
import json
from pathlib import Path
import pickle

import jax
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    args = parser.parse_args()
    from .apple_joint_ppo import make_train
    config = json.loads((args.run / "summary.json").read_text())["config"]
    config["eval_steps"] = args.steps
    _, evaluate, _ = make_train(config)
    repeat = jax.jit(jax.vmap(evaluate, in_axes=(0, 0, None, None)))
    with (args.run / "checkpoints.pkl").open("rb") as file:
        checkpoints = pickle.load(file)
    n_seeds, n_checkpoints = jax.tree.leaves(checkpoints)[0].shape[:2]
    keys = jax.random.split(jax.random.key(61023), n_seeds)
    results = []
    for checkpoint in range(n_checkpoints):
        params = jax.tree.map(lambda x: x[:, checkpoint], checkpoints)
        success, episodes, response = repeat(params, keys, 0.0, 0.0)
        masked, _, _ = repeat(params, keys, 1.0, 0.0)
        reset, _, _ = repeat(params, keys, 0.0, 1.0)
        results.append({
            "success": np.asarray(success).tolist(),
            "episodes": np.asarray(episodes).tolist(),
            "message_response_tv": np.asarray(response).tolist(),
            "success_comm_zeroed": np.asarray(masked).tolist(),
            "success_history_zeroed": np.asarray(reset).tolist(),
        })
    (args.run / "checkpoint-eval.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
