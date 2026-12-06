"""Save pictures of the original (Lua) version of the communication game.

  mp_python agents/commsjax/lua_screenshot.py [--out DIR] [--scale 8]

The JAX copy of the game used for training has no images, so pictures for
talks and papers come from the Lua game it was ported from (same map, same
rules; `compare_lua.py` checks that). Runs in the Melting Pot container; use
`agents/experiments/commsjax/lua_screenshot.sbatch`.

Saved in DIR (default agents/commsjax/figures/lua):
  world_apple.png, world_noapple.png   the whole map at the start of an
                                       episode with and without the apple
  view_sender_*.png, view_receiver_*.png   what each player sees in those states
  episode_0.png, episode_1.png, ...    one episode with the apple, step by step:
                                       the sender signals, then the receiver
                                       walks onto the upper pad
Images are enlarged `--scale` times without smoothing.
"""
import argparse
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'agents'))
sys.path.insert(0, str(REPO / 'agents/tests/communication'))
from mpviz import source  # noqa: E402
import check_substrate  # noqa: E402
import checks_toy  # noqa: E402

TOY = REPO / 'meltingpot/meltingpot/configs/substrates/communication/toy_binary.py'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--out', default=str(HERE / 'figures/lua'))
  ap.add_argument('--scale', type=int, default=8)
  a = ap.parse_args()
  out = pathlib.Path(a.out)
  out.mkdir(parents=True, exist_ok=True)

  module = source.load_module(TOY, 'comm_toy')
  level = checks_toy.Level(check_substrate.raw_settings(module, module.get_config()))
  game = checks_toy.Game(level, seed=123)
  P = game.players

  def save(name, img):
    img = np.asarray(img)
    img = np.repeat(np.repeat(img, a.scale, 0), a.scale, 1)
    cv2.imwrite(str(out / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print('saved', out / name, img.shape)

  print('observation keys:', sorted(game.env.observation_spec()))

  def start(want_apple):
    for _ in range(200):
      game.reset()
      if game.apple_present() == want_apple:
        return
    raise RuntimeError('no episode with the wanted apple state in 200 resets')

  for want, tag in ((True, 'apple'), (False, 'noapple')):
    start(want)
    sender = next(p for p in P if game.room_of(p) == 'apple')
    receiver = next(p for p in P if p != sender)
    save(f'world_{tag}.png', game.ts.observation['WORLD.RGB'])
    for who, p in (('sender', sender), ('receiver', receiver)):
      if f'{p}.RGB' in game.ts.observation:
        save(f'view_{who}_{tag}.png', game.ts.observation[f'{p}.RGB'])

  # One episode with the apple: the sender signals, the receiver steps north
  # onto the upper pad (the pad room's spawn is directly below it).
  start(True)
  sender = next(p for p in P if game.room_of(p) == 'apple')
  receiver = next(p for p in P if p != sender)
  save('episode_0.png', game.ts.observation['WORLD.RGB'])
  game.step({}, extra={f'{sender}.binaryComms': 1})
  print('bit seen by the receiver after the signal:',
        int(np.asarray(game.ts.observation[f'{receiver}.BINARY_COMMS'])))
  save('episode_1.png', game.ts.observation['WORLD.RGB'])
  if f'{receiver}.RGB' in game.ts.observation:
    save('episode_1_view_receiver.png', game.ts.observation[f'{receiver}.RGB'])
  game.step({receiver: 0})
  print('reward after stepping onto the upper pad:',
        [float(game.ts.observation.get(f'{p}.REWARD', 0.0)) for p in P], 'last:', game.ts.last())
  save('episode_2.png', game.ts.observation['WORLD.RGB'])


if __name__ == '__main__':
  main()
