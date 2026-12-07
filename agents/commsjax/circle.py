"""Exact-gradient tabular policy learning in an eight-position cheap-talk game."""
import argparse
import itertools
import json
import math
import random

N = 8


def distance(a, b):
    d = (a - b) % N
    return min(d, N - d)


def payoffs(state, action, regime):
    q = 1 - distance(action, state) / 4
    c = 1 - distance(action, (state + 2) % N) / 4
    return {"common": (q, q), "mixed": (q + 2 * c, q),
            "zero-sum": (-q, q)}[regime]


def softmax(logits):
    top = max(logits)
    weights = [math.exp(x - top) for x in logits]
    total = sum(weights)
    return [w / total for w in weights]


def values(sender, receiver, regime):
    """Expected payoffs under P(bit|state) and P(action|bit)."""
    return tuple(sum(sender[s][b] * receiver[b][a] * payoffs(s, a, regime)[i]
                     for s in range(N) for b in range(2) for a in range(N)) / N
                 for i in range(2))


def best_responses(sender, receiver, regime):
    """Unilateral best-response payoffs against the fixed opposing policy."""
    sender_br = sum(max(sum(receiver[b][a] * payoffs(s, a, regime)[0]
                            for a in range(N)) for b in range(2))
                    for s in range(N)) / N
    receiver_br = sum(max(sum(sender[s][b] * payoffs(s, a, regime)[1]
                              for s in range(N)) for a in range(N))
                      for b in range(2)) / N
    return sender_br, receiver_br


def benchmarks():
    """Exact receiver values for no message and optimal one-bit encoding."""
    no_message = max(sum(payoffs(s, a, "common")[1] for s in range(N)) / N
                     for a in range(N))
    best_bit = max(sum(max(sum((1 if mapping[s] == b else 0) *
                                payoffs(s, a, "common")[1] for s in range(N))
                            for a in range(N)) for b in range(2)) / N
                   for mapping in itertools.product(range(2), repeat=N))
    return {"no_message_receiver": no_message,
            "optimal_encoding_receiver": best_bit}


def train(regime, steps, learning_rate, seed, report_every):
    rng = random.Random(seed)
    sender_logits = [[rng.gauss(0, 0.1) for _ in range(2)] for _ in range(N)]
    receiver_logits = [[rng.gauss(0, 0.1) for _ in range(N)] for _ in range(2)]
    history = []
    no_message = benchmarks()["no_message_receiver"]
    for step in range(steps + 1):
        sender = [softmax(row) for row in sender_logits]
        receiver = [softmax(row) for row in receiver_logits]
        if step % report_every == 0 or step == steps:
            sender_value, receiver_value = values(sender, receiver, regime)
            sender_br, receiver_br = best_responses(sender, receiver, regime)
            history.append({"step": step, "sender_return": sender_value,
                            "receiver_return": receiver_value,
                            "sender_best_response": sender_br,
                            "receiver_best_response": receiver_br,
                            "reliance_gain": receiver_value - no_message,
                            "value_of_information": receiver_br - no_message,
                            "interpretation_loss": receiver_br - receiver_value,
                            "sender_gain_from_deviation": sender_br - sender_value,
                            "receiver_gain_from_deviation": receiver_br - receiver_value})
        if step == steps:
            break
        # Simultaneous independent policy gradients of each player's own payoff.
        for s in range(N):
            utility = [sum(receiver[b][a] * payoffs(s, a, regime)[0]
                           for a in range(N)) for b in range(2)]
            mean = sum(sender[s][b] * utility[b] for b in range(2))
            for b in range(2):
                sender_logits[s][b] += learning_rate * sender[s][b] * (utility[b] - mean) / N
        for b in range(2):
            utility = [sum(sender[s][b] * payoffs(s, a, regime)[1]
                           for s in range(N)) / N for a in range(N)]
            mean = sum(receiver[b][a] * utility[a] for a in range(N))
            for a in range(N):
                receiver_logits[b][a] += learning_rate * receiver[b][a] * (utility[a] - mean)
    return {"regime": regime, "seed": seed, "steps": steps,
            "learning_rate": learning_rate, "benchmarks": benchmarks(),
            "history": history, "sender_bit_probabilities": sender,
            "receiver_action_probabilities": receiver}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payoff-mode", choices=("common", "mixed", "zero-sum"), default="common")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=1000)
    parser.add_argument("--out", help="write JSON here instead of stdout")
    args = parser.parse_args()
    if args.steps < 0 or args.report_every <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("steps must be nonnegative; report-every and learning-rate must be positive")
    result = train(args.payoff_mode, args.steps, args.learning_rate, args.seed, args.report_every)
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            file.write(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
