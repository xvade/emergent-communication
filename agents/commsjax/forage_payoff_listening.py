"""Change one incoming message in Simon's foraging game for a matched replay."""

import argparse
import json
import pickle
from pathlib import Path

import distrax
import jax
import jax.numpy as jnp
import numpy as np

from commsjax.forage_ppo import DEFAULTS, NUM_SCALARS, make_train


def make_probe(trainer, episodes, intervention_step, receiver):
    env = trainer.env
    if env.num_agents != 2:
        raise ValueError("probe expects two agents")
    cells = env.height * env.width

    def simulate(params, key, replace):
        reset_key, play_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
        carry = trainer.zero_carry(episodes, 2)
        fresh = jnp.ones(episodes, dtype=bool)
        seen = jnp.zeros((episodes, 2, cells), dtype=bool)

        def step(loop, index):
            obs, state, carry, fresh, seen, rng = loop
            rng, action_key, env_key = jax.random.split(rng, 3)
            packed = trainer.pack(obs)
            vec = packed["vec"]
            incoming = vec[:, receiver, NUM_SCALARS]
            alternate = 1 - incoming if env.vocab == 2 else jnp.roll(incoming, 1)
            changed = dict(packed, vec=vec.at[:, receiver, NUM_SCALARS].set(alternate))

            def paired_policy(_):
                natural = trainer.policy(params, carry, packed, fresh)
                revised = trainer.policy(params, carry, changed, fresh)
                to_moves = lambda logits: jax.nn.softmax(logits[:, receiver]).reshape(
                    (episodes, -1, env.vocab)).sum(axis=-1)
                tv = (0.5 * abs(to_moves(natural[1]) - to_moves(revised[1])).sum(axis=-1))
                diff = incoming != alternate
                choice = jax.tree.map(lambda new, old: jnp.where(replace, new, old),
                                      revised, natural)
                return (*choice, tv, diff)

            def natural_policy(_):
                return (*trainer.policy(params, carry, packed, fresh),
                        jnp.zeros(episodes), jnp.zeros(episodes, dtype=bool))

            carry, logits, _, tv, different = jax.lax.cond(
                index == intervention_step, paired_policy, natural_policy, operand=None)
            actions = distrax.Categorical(logits=logits).sample(seed=action_key)
            obs, state, rewards, done, info = jax.vmap(env.step)(
                jax.random.split(env_key, episodes), state, actions)
            cell = info["pos"][..., 0] + env.width * info["pos"][..., 1]
            seen = seen | jax.nn.one_hot(cell, cells, dtype=bool)
            return (obs, state, carry, done, seen, rng), (
                info["raw_rewards"].sum(axis=1), rewards[:, receiver], tv, different, incoming)

        loop, (rewards, receiver_rewards, tv, different, incoming) = jax.lax.scan(
            step, (obs, state, carry, fresh, seen, play_key), jnp.arange(env.max_steps))
        overlap = (loop[4].sum(axis=1) == 2).sum(axis=-1)
        return (rewards.sum(axis=0), overlap, tv[intervention_step],
                different[intervention_step], incoming[intervention_step],
                receiver_rewards[intervention_step:].sum(axis=0))

    @jax.jit
    def probe(params, key):
        return jax.vmap(lambda replace: simulate(params, key, replace))(jnp.array([False, True]))

    return probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receiver", type=int, choices=(0, 1), required=True)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--step", type=int, default=10, help="zero-based step of message replacement")
    args = parser.parse_args()
    info = json.loads((args.run / "summary.json").read_text())
    cfg = dict(DEFAULTS, **info["config"])
    if not 0 < args.step < cfg["max_steps"]:
        parser.error("step must come after the first message and before the episode ends")
    trainer = make_train(cfg)
    probe = make_probe(trainer, args.episodes, args.step, args.receiver)
    snapshots = args.run / "checkpoints.pkl"
    batched = snapshots.exists()
    with (snapshots if batched else args.run / "params.pkl").open("rb") as f:
        all_params = pickle.load(f)
    steps = info["checkpoint_steps"] if batched else [
        trainer.num_updates * cfg["num_envs"] * cfg["num_steps"]
    ]
    rows = []
    for seed in range(info["seeds"]):
        for index, steps_trained in enumerate(steps):
            params = jax.tree.map(lambda x: x[seed, index] if batched else x[seed], all_params)
            key = jax.random.fold_in(jax.random.key(20261206), seed)
            apples, overlap, tv, different, incoming, later_reward = map(
                np.asarray, probe(params, key))
            np.testing.assert_array_equal(different[0], different[1])
            np.testing.assert_allclose(tv[0], tv[1], atol=1e-6)
            np.testing.assert_array_equal(incoming[0], incoming[1])
            messages = incoming[0].astype(np.int32)
            if (messages < 0).any() or (messages >= trainer.env.vocab).any():
                raise ValueError("the forecast replay expects a received symbol at the probe step")
            counts = np.bincount(messages, minlength=trainer.env.vocab)
            returns = np.bincount(messages, weights=later_reward[0],
                                  minlength=trainer.env.vocab)
            changed = different[0]
            row = dict(seed=seed, env_steps=steps_trained,
                       changed_fraction=float(changed.mean()), move_tv=float(tv[0].mean()),
                       move_tv_if_changed=float(tv[0, changed].mean()) if changed.any() else None,
                       receiver_payoff_natural=float(later_reward[0].mean()),
                       receiver_payoff_replaced=float(later_reward[1].mean()),
                       apples_natural=float(apples[0].mean()),
                       apples_replaced=float(apples[1].mean()),
                       overlap_natural=float(overlap[0].mean()),
                       overlap_replaced=float(overlap[1].mean()),
                       natural_message_counts=counts.tolist(),
                       natural_post_message_rewards=returns.tolist())
            rows.append(row)
        print(f"seed {seed}: {len(steps)} checkpoints scored", flush=True)
    args.out.write_text(json.dumps(dict(step=args.step, episodes=args.episodes, receiver=args.receiver, rows=rows),
                                  indent=2) + "\n")


if __name__ == "__main__":
    main()
