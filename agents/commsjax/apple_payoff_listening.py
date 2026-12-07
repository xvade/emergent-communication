"""Change the receiver-visible bit once at a fixed step of a matched replay."""

import argparse
import json
import pickle
from pathlib import Path

import distrax
import jax
import jax.numpy as jnp
import numpy as np

from commsjax.ppo import ActorCritic
from commsjax.toy_env import CHANNELS, COMM, NOOP, ToyCommsEnv



def make_probe(episodes, seed, include_natural=False, exists_prob=0.3):
    env = ToyCommsEnv(exists_prob=exists_prob, fixed_roles=True)
    net = ActorCritic(env.num_actions)
    bit_channel = CHANNELS.index("comm_bit")
    reset_key, play_key = jax.random.split(jax.random.key(seed))
    obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, episodes))
    apple = state.apple

    def simulate(params, intervention_step, bit):
        sender, receiver = (jax.tree.map(lambda x: x[i], params) for i in (0, 1))

        def actions(weights, inputs, key):
            policy, _ = net.apply(weights, inputs)
            return distrax.Categorical(logits=policy.logits).sample(seed=key)

        def step(carry, t):
            obs, state, key, ended, upper, entered, success, eligible, natural_bit, move_tv = carry
            key, ks, kr = jax.random.split(key, 3)
            receiver_obs = obs[:, 1]
            eligible = jnp.where(t == intervention_step, ~ended, eligible)
            natural_bit = jnp.where(t == intervention_step,
                                    receiver_obs[:, 0, 0, bit_channel], natural_bit)
            probe_obs = receiver_obs.at[..., bit_channel].set(bit)
            receiver_input = jnp.where((t == intervention_step) & (bit >= 0),
                                       probe_obs, receiver_obs)
            def movement_tv(_):
                def movement_probs(value):
                    inputs = receiver_obs.at[..., bit_channel].set(value)
                    pi, _ = net.apply(receiver, inputs)
                    probs = jax.nn.softmax(pi.logits)
                    return probs[:, :COMM].at[:, NOOP].add(probs[:, COMM])

                return 0.5 * jnp.abs(movement_probs(1) - movement_probs(0)).sum(axis=-1)

            move_tv = jax.lax.cond(t == intervention_step, movement_tv, lambda _: move_tv, None)
            a_s = actions(sender, obs[:, 0], ks)
            a_r = actions(receiver, receiver_input, kr)
            new_obs, new_state, _, done, info = jax.vmap(env.step_env)(
                state, jnp.stack([a_s, a_r], axis=1)
            )
            first_end = done & ~ended
            return (
                new_obs, new_state, key, ended | done,
                jnp.where(first_end, info["upper"], upper),
                jnp.where(first_end, info["pad_entered"], entered),
                jnp.where(first_end, info["success"], success),
                eligible, natural_bit, move_tv,
            ), None

        zeros = jnp.zeros(episodes, dtype=bool)
        carry = (obs, state, play_key, zeros, zeros, zeros, zeros, zeros,
                 jnp.zeros(episodes), jnp.zeros(episodes))
        final, _ = jax.lax.scan(step, carry, jnp.arange(env.max_steps))
        return final[4:]

    @jax.jit
    def probe(params, intervention_step):
        bits = [0, 1, -1] if include_natural else [0, 1]
        return jax.vmap(lambda bit: simulate(params, intervention_step, bit))(
            jnp.array(bits, dtype=obs.dtype))

    return probe, np.asarray(apple)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    info = json.loads((args.run / "summary.json").read_text())
    probe, _ = make_probe(args.episodes, 20261205, exists_prob=info["config"]["exists_prob"])
    with (args.run / "checkpoints.pkl").open("rb") as file:
        snapshots = pickle.load(file)
    rows = []
    for seed in range(info["seeds"]):
        for index, steps in enumerate(info["checkpoint_steps"]):
            params = jax.tree.map(lambda x: x[seed, index], snapshots)
            upper, entered, success, eligible, _, move_tv = map(np.asarray, probe(params, args.step))
            np.testing.assert_array_equal(eligible[0], eligible[1])
            mask = eligible[0]
            outcomes = [array[:, mask].mean(axis=1).tolist() for array in
                        (upper, entered, success)] if mask.any() else [None] * 3
            rows.append(dict(seed=seed, env_steps=steps, eligible=int(mask.sum()),
                             move_tv=float(move_tv[0, mask].mean()) if mask.any() else None,
                             upper_rate=outcomes[0], entry_rate=outcomes[1],
                             success_rate=outcomes[2]))
    (args.run / "listening.json").write_text(json.dumps(
        dict(episodes=args.episodes, step=args.step, bit_values=[0, 1], rows=rows), indent=2))


if __name__ == "__main__":
    main()
