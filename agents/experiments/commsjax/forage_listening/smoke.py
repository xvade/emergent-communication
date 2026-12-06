"""Check that saving snapshots preserves the existing foraging learner."""

import jax
import numpy as np

from commsjax.forage_ppo import DEFAULTS, make_train

config = dict(DEFAULTS, num_envs=16, num_steps=16, update_epochs=1,
              total_steps=768, height=10, width=10, no_wrap=True,
              apple_prob=1., max_steps=50, view_radius=0, eat_radius=0,
              hide_apples=True, hide_other=True, pos_onehot=True, lstm=True)
key = jax.random.PRNGKey(42)
plain = make_train(config)
saved = make_train(dict(config, checkpoints=3))
plain_params, plain_metrics = jax.jit(plain.train)(key)
params, metrics, checkpoints = jax.jit(saved.train)(key)
for a, b, c in zip(jax.tree.leaves(plain_params), jax.tree.leaves(params),
                   jax.tree.leaves(checkpoints)):
    np.testing.assert_allclose(a, b, atol=1e-6)
    np.testing.assert_array_equal(b, c[-1])
for name in metrics:
    np.testing.assert_allclose(plain_metrics[name], metrics[name], atol=1e-6,
                               equal_nan=True)
np.testing.assert_array_equal(saved.checkpoint_updates, [0, 1, 3])
print("Checkpoint test passed: same metrics and parameters over three updates", flush=True)
