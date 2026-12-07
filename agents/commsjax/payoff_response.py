"""Estimate each player's response value against a frozen foraging opponent."""
import argparse
import json
import pickle
from pathlib import Path

import jax
import numpy as np

from .forage_ppo import DEFAULTS, make_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablation-only", action="store_true",
                        help="score the original checkpoint policy with and without incoming bits")
    parser.add_argument("--total-steps", type=int, default=524288)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--points", type=int, default=3)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--eval-episodes", type=int, default=8)
    args = parser.parse_args()
    if min(args.total_steps, args.seeds, args.points, args.restarts, args.eval_episodes) < 1:
        parser.error("budgets and counts must be positive")
    info = json.loads((args.run / "summary.json").read_text())
    with (args.run / "checkpoints.pkl").open("rb") as file:
        snapshots = pickle.load(file)
    steps = info["checkpoint_steps"]
    indices = np.linspace(0, len(steps) - 1, min(args.points, len(steps)), dtype=int)
    config = dict(DEFAULTS, **info["config"])
    if args.num_envs is not None:
        if args.num_envs < config["num_minibatches"]:
            parser.error("num-envs must be at least the minibatch count")
        config["num_envs"] = args.num_envs
    if args.total_steps < config["num_envs"] * config["num_steps"]:
        parser.error("total-steps must fit at least one PPO update")
    config.update(checkpoints=0, total_steps=args.total_steps, eval_episodes=args.eval_episodes,
                  print_every=0, gamma=1.0)

    def make_condition(player, masked):
        trainer = make_train(dict(config, response_player=player, mask_incoming=masked))
        train = jax.jit(jax.vmap(trainer.train, in_axes=(0, None)))

        @jax.jit
        def score(params, key):
            return jax.vmap(lambda p: trainer.evaluate(p, key, 0, 0.0)["ret"][player])(params)

        return train, score

    rows = []

    def save(row):
        rows.append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(config=config, restarts=args.restarts,
                                             rows=rows), indent=2) + "\n")
        print(row, flush=True)

    for player in (0, 1):
        full, masked = [make_condition(player, flag) for flag in (False, True)]
        for seed in range(min(args.seeds, info["seeds"])):
            for index in indices:
                pair = jax.tree.map(lambda x: x[seed, index], snapshots)
                opponent = jax.tree.map(lambda x: x[1 - player], pair)
                key = jax.random.fold_in(jax.random.key(20261207), seed * len(steps) + int(index))
                fit, select, test = jax.random.split(key, 3)
                if args.ablation_only:
                    own = jax.tree.map(lambda x: x[None], pair)
                    observed = float(full[1](own, test)[0])
                    no_message = float(masked[1](own, test)[0])
                    save(dict(player=player, seed_index=seed, env_steps=steps[index],
                              observed=observed, masked_checkpoint_payoff=no_message,
                              mask_effect=observed - no_message))
                    continue
                fit_keys = jax.random.split(fit, args.restarts)

                def candidates(condition):
                    train, score = condition
                    trained, _ = train(fit_keys, opponent)
                    for frozen, expected in zip(jax.tree.leaves(trained), jax.tree.leaves(opponent)):
                        np.testing.assert_array_equal(
                            frozen[:, 1 - player], np.broadcast_to(expected, (args.restarts,) + expected.shape))
                    return trained, score

                full_params, full_score = candidates(full)
                masked_params, masked_score = candidates(masked)
                own = jax.tree.map(lambda x: x[None], pair)
                # Include the original pair and the masked candidates in the full-access
                # selection. Masked candidates retain their evaluation-time input mask.
                full_candidates = jax.tree.map(lambda x, y: np.concatenate([x, y]), full_params, own)
                selection_full = np.asarray(full_score(full_candidates, select))
                selection_masked = np.asarray(masked_score(masked_params, select))
                heldout_full = np.asarray(full_score(full_candidates, test))
                heldout_masked = np.asarray(masked_score(masked_params, test))
                no_message = float(heldout_masked[selection_masked.argmax()])
                best = float(np.concatenate([heldout_full, heldout_masked])[
                    np.concatenate([selection_full, selection_masked]).argmax()])
                observed = float(heldout_full[-1])
                save(dict(player=player, seed_index=seed, env_steps=steps[index],
                                 no_message=no_message, best_response_estimate=best,
                                 observed=observed, reliance_gain=observed - no_message,
                                 value_of_information_estimate=best - no_message,
                                 response_loss_estimate=best - observed))


if __name__ == "__main__":
    main()
