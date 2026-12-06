"""Change the receiver-visible bit once at a fixed step of a matched replay."""

import argparse
import csv
import pickle
from pathlib import Path

import distrax
import jax
import jax.numpy as jnp
import numpy as np

from commsjax.ppo import ActorCritic
from commsjax.toy_env import CHANNELS, ToyCommsEnv

CASES = (
    ("2", "43666723", 1, (44, 47, 48, 50)),
    ("1.5", "43666724", 4, (49, 52, 53, 54)),
)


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
            obs, state, key, ended, upper, entered, success, eligible, natural_bit = carry
            key, ks, kr = jax.random.split(key, 3)
            receiver_obs = obs[:, 1]
            eligible = jnp.where(t == intervention_step, ~ended, eligible)
            natural_bit = jnp.where(t == intervention_step,
                                    receiver_obs[:, 0, 0, bit_channel], natural_bit)
            probe_obs = receiver_obs.at[..., bit_channel].set(bit)
            receiver_input = jnp.where((t == intervention_step) & (bit >= 0),
                                       probe_obs, receiver_obs)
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
                eligible, natural_bit,
            ), None

        zeros = jnp.zeros(episodes, dtype=bool)
        carry = (obs, state, play_key, zeros, zeros, zeros, zeros, zeros,
                 jnp.zeros(episodes))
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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args()
    evaluate, apple = make_probe(args.episodes, 20261205)
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("bias", "seed", "checkpoint", "step", "apple", "eligible",
                         "total", "natural_one", "upper_if_0", "upper_if_1",
                         "upper_effect_se", "success_if_0", "success_if_1",
                         "timeout_if_0", "timeout_if_1"))
        for bias, run, seed, checkpoints in CASES:
            with (args.data / run / "checkpoints.pkl").open("rb") as f:
                saved = pickle.load(f)
            selected = [jax.tree.map(lambda a: np.array(a[seed, c]), saved) for c in checkpoints]
            del saved
            for checkpoint, params in zip(checkpoints, selected):
                for step in (1, 3, 7):
                    upper, entered, success, eligible, natural_bit = map(
                        np.asarray, evaluate(params, np.int32(step))
                    )
                    np.testing.assert_array_equal(eligible[0], eligible[1])
                    np.testing.assert_array_equal(natural_bit[0], natural_bit[1])
                    for present in (False, True):
                        stratum = apple == present
                        keep = stratum & eligible[0]
                        n = int(keep.sum())
                        if n < 2:
                            writer.writerow((bias, seed, checkpoint, step, int(present),
                                             n, int(stratum.sum()), *("",) * 8))
                            continue
                        upper_delta = upper[1, keep].astype(float) - upper[0, keep]
                        writer.writerow((bias, seed, checkpoint, step, int(present),
                                         n, int(stratum.sum()), natural_bit[0, keep].mean(),
                                         *upper[:, keep].mean(axis=1),
                                         upper_delta.std(ddof=1) / np.sqrt(n),
                                         *success[:, keep].mean(axis=1),
                                         *(~entered[:, keep]).mean(axis=1)))
                out.flush()


if __name__ == "__main__":
    main()
