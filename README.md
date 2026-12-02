# Grocery Pack Gym
![Pixel-art checkout robot packing bread, eggs, and cans into two bags](docs/project-cover.png)

**The order is packed. Will it survive the walk home?**

An agent packs cans, bread, eggs, bottles, and other groceries into two bags. It chooses the item, bag, lane, and orientation. The final carry check exposes choices that looked fine at checkout.

[Open the carry comparison locally](examples/replay.html) · [Benchmark records](examples/benchmark.json) · [Packing model](grocerygym/physics.py)

## Try the same order two ways

Requires Python 3.11 or newer. The simulator uses the standard library.

```bash
python -m grocerygym --seed 10000 --first-fit
python -m grocerygym --seed 10000
python -m grocerygym --benchmark --out benchmark.json
python -m unittest discover -s tests -v
```

Both demo commands pack the same groceries. Open `examples/replay.html` locally to see both layouts and the terminal carry report side by side.

## Architecture

![Packing workflow showing the two bags and the placement, lift, tilt, and scoring checks](docs/architecture.png)

## How the carry check works

1. **Pack.** Each bag has three lanes. Items can span lanes, rest on other items, or remain unpacked. The agent can remove an exposed item and try again.
2. **Lift.** The simulator checks total bag mass and the load each item bears. Heavy items above bread or eggs can exceed their pressure limit.
3. **Tilt.** The simulator projects the centers of mass under sideways tilt. It checks bag balance, support beneath elevated items, friction, and upright orientation.
4. **Score.** A pass requires every item packed and zero carry defects. The reward charges for steps and repacking, then adds terminal credit for an intact order.

```python
from grocerygym.physics import PackingGym, Place, fixture

env = PackingGym()
view = env.reset(fixture(10000))
action = Place(item=view.remaining[0].key, bag=0, lane=0)
view, reward, done, audit = env.step(action)
```

The state includes public item dimensions, mass, packing geometry, carry angle, and remaining steps. The carry audit separates crushing, instability, orientation violations, overloading, and tipping.

## Measured experiments

Each suite contains 160 held-out orders shared by every policy. The heavier suite adds an item and increases tilt. The learner trains over 2,600 episodes per seed, with three training seeds, and learns when to switch between packing strategies.

| Policy | Ordinary carry pass | Heavier-order carry pass | Mean defects on heavier orders |
| --- | ---: | ---: | ---: |
| First fit | 0.0% | 0.0% | 4.18 |
| Constraint-aware greedy | 100.0% | 75.0% | 0.25 |
| Tabular Q-learning | 95.8% | 75.0% | 0.25 |

First fit packed every item in this evaluation. The carry check rejected every order. Q-learning tied the constraint-aware rule on heavier orders and lagged on ordinary orders. The tests include overhang, crushing, orientation, and bag mass cases.

The carry model is an interpretable 2D approximation designed for action planning and repeatable evaluation.
