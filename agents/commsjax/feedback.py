"""A receiver observation wrapper retaining the last four rounds of feedback."""
from typing import NamedTuple

import jax.numpy as jnp

WINDOW = 4
FIELDS = 4
HISTORY_SIZE = WINDOW * FIELDS


class FeedbackState(NamedTuple):
    world: object
    rounds: object
    heard: object


class FeedbackEnv:
    def __init__(self, env, show_history):
        self.env = env
        self.show_history = show_history
        self.obs_shape = (*env.obs_shape[:-1], env.obs_shape[-1] + HISTORY_SIZE)
        self.num_agents = env.num_agents
        self.num_actions = env.num_actions
        self.message_channel = env.obs_shape[-1] - 1

    def observe(self, obs, history):
        extras = jnp.zeros((2, HISTORY_SIZE), dtype=obs.dtype)
        if self.show_history:
            extras = extras.at[1].set(history.ravel())
        extras = jnp.broadcast_to(extras[:, None, None, :],
                                  (*obs.shape[:-1], HISTORY_SIZE))
        return jnp.concatenate((obs, extras), axis=-1)

    def reset(self, key):
        obs, world = self.env.reset(key)
        rounds = jnp.zeros((WINDOW, FIELDS))
        state = FeedbackState(world, rounds, jnp.float32(0))
        return self.observe(obs, rounds), state

    def step(self, key, state, actions, heard_bit):
        obs, world, reward, done, info = self.env.step(key, state.world, actions)
        heard = state.heard + heard_bit
        length = info["episode_length"]
        event = jnp.stack((heard / length, actions[1] / (self.num_actions - 1),
                           reward[1], length / self.env.max_steps))
        completed = jnp.concatenate((state.rounds[1:], event[None]))
        rounds = jnp.where(done, completed, state.rounds)
        state = FeedbackState(world, rounds, jnp.where(done, 0, heard))
        return self.observe(obs, rounds), state, reward, done, info
