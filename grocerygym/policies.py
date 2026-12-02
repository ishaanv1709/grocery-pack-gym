"""Packing controls and Q-learning over auditable packing choices."""
from collections import defaultdict
from random import Random

from .physics import Finish, PackingGym, carry, defects, fixture, placements


def first_fit(view):
    for item in view.remaining:
        for action, packed in placements(view, item):
            if not packed.flat:
                return action
    return Finish()


def choose_placement(view, key):
    masses = [sum(p.item.mass for p in view.placed if p.bag == bag) for bag in range(2)]
    for item in sorted(view.remaining, key=key):
        candidates = []
        for action, packed in placements(view, item):
            audit = carry((*view.placed, packed), view.bag_limit, view.tilt)
            balance = abs((masses[packed.bag] + item.mass) - masses[1-packed.bag])
            location = abs(packed.lane + packed.width/2 - 1.5)
            score = (defects(audit), packed.flat, packed.level, balance, location, packed.bag, packed.lane)
            candidates.append((score, action))
        if candidates:
            return min(candidates, key=lambda pair: pair[0])[1]
    return Finish()


def heavy_base(view):
    return choose_placement(view, lambda p: (-p.mass, -p.width, p.key))


def broad_base(view):
    return choose_placement(view, lambda p: (p.pressure_limit < 2, -p.width, -p.mass, p.key))


def strong_base(view):
    return choose_placement(view, lambda p: (p.pressure_limit < 2, -p.mass, -p.friction, p.key))


POLICIES = (heavy_base, broad_base, strong_base, first_fit)


def state(view):
    return (len(view.remaining), sum(p.pressure_limit < 2 for p in view.remaining),
            len(view.placed), int(view.bag_limit <= 9), int(view.tilt >= 19),
            min(3, sum(p.level > 0 for p in view.placed)),
            int(any(p.item.pressure_limit < 2 for p in view.placed)))


def train(seed, episodes=2600):
    rng = Random(seed)
    env = PackingGym()
    values = defaultdict(lambda: [0.] * len(POLICIES))
    for i in range(episodes):
        obs = env.reset(fixture(rng.randrange(2000)))
        done = False
        while not done:
            scores = values[state(obs)]
            action = rng.randrange(len(POLICIES)) if rng.random() < max(.06, .65*(1-i/episodes)) else scores.index(max(scores))
            following, reward, done, _ = env.step(POLICIES[action](obs))
            target = reward if done else reward + .96*max(values[state(following)])
            scores[action] += .18*(target-scores[action])
            obs = following

    def policy(obs):
        scores = values.get(state(obs))
        policy_index = scores.index(max(scores)) if scores is not None else 2
        return POLICIES[policy_index](obs)
    return policy
