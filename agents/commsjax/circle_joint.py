"""Joint independent PPO with optional receiver feedback history in circle."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .circle import payoffs


def train(seed, mode, memory, updates):
    batch, rounds = 128, 8
    rows = jnp.arange(batch)
    rewards = jnp.asarray([[payoffs(s, a, mode) for a in range(8)] for s in range(8)])
    optimizer = optax.adam(0.001)

    def receiver(params, history, bit):
        h = jnp.concatenate((jax.nn.one_hot(bit, 2), history.reshape(-1, 80) / 16), axis=1)
        w, b, out, offset = params
        z = jax.nn.relu(h @ w + b) @ out + offset
        return z[:, :8], z[:, 8]

    def sender(params, _, target):
        logits, critic = params
        return logits[target], critic[target]

    def fit(params, opt, model, history, obs, action, payoff):
        logits, value = model(params, history, obs)
        old = jax.nn.log_softmax(logits)[jnp.arange(obs.size), action]
        adv = payoff - value
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        def step(carry, _):
            p, state = carry

            def loss(p):
                new_logits, v = model(p, history, obs)
                logs = jax.nn.log_softmax(new_logits)
                ratio = jnp.exp(logs[jnp.arange(obs.size), action] - old)
                clipped = jnp.minimum(ratio * adv, ratio.clip(0.8, 1.2) * adv)
                entropy = -(jnp.exp(logs) * logs).sum(1)
                return (-clipped + 0.5 * (v - payoff)**2 - 0.01 * entropy).mean()

            change, state = optimizer.update(jax.grad(loss)(p), state, p)
            return (optax.apply_updates(p, change), state), None

        return jax.lax.scan(step, (params, opt), None, 4)[0]

    def update(carry, _):
        sp, rp, so, ro, key, queue, counts = carry
        key, rollout_key = jax.random.split(key)

        def play(carry, key):
            queue, counts = carry
            target_key, bit_key, action_key = jax.random.split(key, 3)
            target = jax.random.randint(target_key, (batch,), 0, 8)
            bit = jax.random.categorical(bit_key, sp[0][target])
            history = counts[:, :80] if memory else jnp.zeros_like(counts[:, :80])
            logits, _ = receiver(rp, history, bit)
            action = jax.random.categorical(action_key, logits)
            payoff = rewards[target, action]
            event = bit * 40 + action * 5 + (payoff[:, 1] * 4).astype(int)
            counts = counts.at[rows, queue[:, 0]].add(-1).at[rows, event].add(1)
            queue = jnp.concatenate((queue[:, 1:], event[:, None]), axis=1)
            return (queue, counts), (history, target, bit, action, payoff)

        (queue, counts), (history, target, bit, action, payoff) = jax.lax.scan(
            play, (queue, counts), jax.random.split(rollout_key, rounds))
        history = history.reshape(-1, 80)
        target, bit, action = target.ravel(), bit.ravel(), action.ravel()
        payoff = payoff.reshape(-1, 2)
        sp, so = fit(sp, so, sender, history, target, bit, payoff[:, 0])
        rp, ro = fit(rp, ro, receiver, history, bit, action, payoff[:, 1])

        all_bits = jnp.broadcast_to(jnp.arange(2)[:, None], (2, batch))
        test_history = counts[:, :80] if memory else jnp.zeros_like(counts[:, :80])
        logits, _ = jax.vmap(lambda bits: receiver(rp, test_history, bits))(all_bits)
        policies = jax.nn.softmax(logits)
        joint = jax.nn.softmax(sp[0]).T @ rewards[:, :, 1] / 8
        value = (policies * joint[:, None]).sum((0, 2)).mean()
        best = joint.max(1).sum()
        tv = 0.5 * jnp.abs(policies[0] - policies[1]).sum(1).mean()
        reset_logits, _ = jax.vmap(
            lambda bits: receiver(rp, jnp.zeros_like(test_history), bits))(all_bits)
        reset_policies = jax.nn.softmax(reset_logits)
        reset_value = (reset_policies * joint[:, None]).sum((0, 2)).mean()
        reset_tv = 0.5 * jnp.abs(reset_policies[0] - reset_policies[1]).sum(1).mean()
        return (sp, rp, so, ro, key, queue, counts), jnp.array(
            [value, best, tv, payoff[:, 0].mean(), reset_value, reset_tv])

    key, s, r, o = jax.random.split(jax.random.key(seed), 4)
    sp = (0.01 * jax.random.normal(s, (8, 2)), jnp.zeros(8))
    rp = (jax.random.normal(r, (82, 48)) / 82**0.5, jnp.zeros(48),
          jax.random.normal(o, (48, 9)) / 48**0.5, jnp.zeros(9))
    queue = jnp.full((batch, 16), 80)
    counts = jnp.zeros((batch, 81)).at[:, 80].set(16)
    initial = (sp, rp, optimizer.init(sp), optimizer.init(rp), key, queue, counts)
    run = jax.jit(lambda state: jax.lax.scan(update, state, None, updates))
    return np.asarray(run(initial)[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("common", "mixed", "zero-sum"), required=True)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(1000, 1000 + args.seeds):
        for memory in (False, True):
            result = train(seed, args.mode, memory, args.updates)
            filename = f"{args.mode}-{seed}-{int(memory)}.json"
            (args.out / filename).write_text(json.dumps(result.tolist()))
            print(filename, result[-100:].mean(0).round(4), flush=True)


if __name__ == "__main__":
    main()
