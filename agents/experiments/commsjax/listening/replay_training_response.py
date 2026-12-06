"""Replay saved training policies with forced bits and their natural messages."""

import argparse
import csv
import pickle
from pathlib import Path

import jax
import numpy as np

from bit_probe import make_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--bias", type=float, choices=(0, 1.5, 2.0), required=True)
    parser.add_argument("--apple-prob", type=float, default=0.3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--first", type=int, default=30)
    parser.add_argument("--last", type=int, default=60)
    args = parser.parse_args()
    # The same starting games and random draws are used within each matched
    # replay. Each seed is kept together in the subsequent forecast split.
    evaluate, apple = make_probe(args.episodes, seed=20261206, include_natural=True,
                                 exists_prob=args.apple_prob)
    with args.checkpoints.open("rb") as f:
        saved = pickle.load(f)
    seeds, checkpoints = jax.tree.leaves(saved)[0].shape[:2]
    if not 0 <= args.first <= args.last < checkpoints:
        parser.error(f"checkpoint range must be within 0 to {checkpoints - 1}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("bias", "seed", "checkpoint", "apple", "eligible",
                         "upper_if_0", "upper_if_1", "natural_0", "natural_1",
                         "natural_wins_0", "natural_wins_1"))
        for seed in range(seeds):
            for checkpoint in range(args.first, args.last + 1):
                params = jax.tree.map(lambda a: np.asarray(a[seed, checkpoint]), saved)
                upper, _, wins, eligible, bit = map(np.asarray, evaluate(params, np.int32(1)))
                np.testing.assert_array_equal(eligible, np.broadcast_to(eligible[2], eligible.shape))
                np.testing.assert_array_equal(bit, np.broadcast_to(bit[2], bit.shape))
                for present in (False, True):
                    keep = (apple == present) & eligible[2]
                    if not keep.any():
                        raise RuntimeError(f"no eligible rounds for state {present}")
                    natural = [keep & (bit[2] == value) for value in (0, 1)]
                    writer.writerow((
                        args.bias, seed, checkpoint, int(present), int(keep.sum()),
                        *upper[:2, keep].sum(axis=1),
                        *(group.sum() for group in natural),
                        *((group & wins[2]).sum() for group in natural),
                    ))
            f.flush()
            print(f"bias {args.bias:g}, seed {seed}: checkpoints {args.first}–{args.last} saved",
                  flush=True)


if __name__ == "__main__":
    main()
