"""Independent PPO for the eight-position signaling game."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .circle import N, benchmarks, best_responses, payoffs, values

NUM_MINIBATCHES = 8


def train(mode, seed, updates, batch_size, report_every):
    rewards = jnp.asarray([[payoffs(s, a, mode) for a in range(N)] for s in range(N)])
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))

    def loss(params, observation, action, previous_logp, advantage, returns, previous_value):
        logits, critic = params
        logs = jax.nn.log_softmax(logits[observation])
        logp = logs[jnp.arange(action.size), action]
        ratio = jnp.exp(logp - previous_logp)
        normalized = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        policy_loss = -jnp.minimum(ratio * normalized,
                                   ratio.clip(0.8, 1.2) * normalized).mean()
        prediction = critic[observation]
        clipped_value = previous_value + (prediction - previous_value).clip(-0.2, 0.2)
        value_loss = 0.5 * jnp.maximum((prediction - returns)**2,
                                      (clipped_value - returns)**2).mean()
        entropy = -(jnp.exp(logs) * logs).sum(-1).mean()
        return policy_loss + 0.5 * value_loss - 0.01 * entropy

    def fit(params, opt_state, obs, action, returns, key):
        logp = jax.nn.log_softmax(params[0][obs])[jnp.arange(batch_size), action]
        baseline = params[1][obs]
        batch = (obs, action, logp, returns - baseline, returns, baseline)

        def epoch(carry, key):
            batches = jax.random.permutation(key, batch_size).reshape(NUM_MINIBATCHES, -1)

            def minibatch(carry, indexes):
                params, opt_state = carry
                gradient = jax.grad(loss)(params, *(item[indexes] for item in batch))
                update, opt_state = optimizer.update(gradient, opt_state, params)
                return (optax.apply_updates(params, update), opt_state), None

            return jax.lax.scan(minibatch, carry, batches)[0], None

        return jax.lax.scan(epoch, (params, opt_state), jax.random.split(key, 4))[0]

    @jax.jit
    def advance(carry, count):
        def update(carry, _):
            sender, receiver, sender_opt, receiver_opt, rng = carry
            rng, states, bits, choices, ks, kr = jax.random.split(rng, 6)
            state = jax.random.randint(states, (batch_size,), 0, N)
            bit = jax.random.categorical(bits, sender[0][state])
            action = jax.random.categorical(choices, receiver[0][bit])
            payoff = rewards[state, action]
            sender, sender_opt = fit(sender, sender_opt, state, bit, payoff[:, 0], ks)
            receiver, receiver_opt = fit(receiver, receiver_opt, bit, action, payoff[:, 1], kr)
            return (sender, receiver, sender_opt, receiver_opt, rng), None

        return jax.lax.fori_loop(0, count, lambda _, state: update(state, None)[0], carry)

    rng, ks, kr = jax.random.split(jax.random.key(seed), 3)
    sender = (0.01 * jax.random.normal(ks, (N, 2)), jnp.zeros(N))
    receiver = (0.01 * jax.random.normal(kr, (2, N)), jnp.zeros(2))
    carry = (sender, receiver, optimizer.init(sender), optimizer.init(receiver), rng)
    history = []
    baseline = benchmarks()["no_message_receiver"]
    previous = 0
    for step in [*range(0, updates, report_every), updates]:
        carry = advance(carry, step - previous)
        previous = step
        sender, receiver = [np.asarray(jax.nn.softmax(policy[0])).astype(float)
                            for policy in carry[:2]]
        # Renormalize after casting to avoid float32 rounding in the exact evaluator.
        sender /= sender.sum(axis=1, keepdims=True)
        receiver /= receiver.sum(axis=1, keepdims=True)
        s_return, r_return = values(sender, receiver, mode)
        s_best, r_best = best_responses(sender, receiver, mode)
        history.append(dict(
            env_steps=step * batch_size, sender_return=s_return, receiver_return=r_return,
            sender_best_response=s_best, receiver_best_response=r_best,
            reliance_gain=r_return - baseline, value_of_information=r_best - baseline,
            interpretation_loss=r_best - r_return,
            listening_tv=float(0.5 * np.abs(receiver[0] - receiver[1]).sum()),
            sender_bit_probabilities=sender.tolist(), receiver_action_probabilities=receiver.tolist(),
        ))
    return dict(seed=seed, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payoff-mode", choices=("common", "mixed", "zero-sum"), required=True)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--report-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.updates, args.report_every, args.seeds) < 1:
        parser.error("updates, report-every and seeds must be positive")
    if args.batch_size < 2 * NUM_MINIBATCHES or args.batch_size % NUM_MINIBATCHES:
        parser.error(f"batch-size must be a multiple of {NUM_MINIBATCHES} and at least "
                     f"{2 * NUM_MINIBATCHES} for minibatch advantage normalization")
    result = dict(payoff_mode=args.payoff_mode, benchmarks=benchmarks(),
                  batch_size=args.batch_size, updates=args.updates,
                  runs=[train(args.payoff_mode, seed, args.updates, args.batch_size,
                              args.report_every)
                        for seed in range(args.seed, args.seed + args.seeds)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
