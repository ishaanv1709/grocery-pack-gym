"""Layered grocery packing with a held-out carry check."""
from dataclasses import dataclass
from math import radians, tan
from random import Random

WIDTH = 3
MAX_HEIGHT = 5
BAGS = 2


@dataclass(frozen=True)
class Item:
    key: str
    mass: float
    width: int
    height: int
    pressure_limit: float
    friction: float
    upright: bool = False


CATALOG = {
    "can": (3., 1, 1, 15., .57),
    "juice": (3., 1, 2, 8., .43, True),
    "bread": (1., 2, 1, .9, .52),
    "eggs": (1.5, 2, 1, 1.2, .48),
    "apples": (2., 1, 1, 5., .54),
    "rice": (3.5, 2, 1, 12., .60),
    "yogurt": (1.5, 1, 1, 3., .48),
}


@dataclass(frozen=True)
class Fixture:
    seed: int
    items: tuple[Item, ...]
    bag_limit: float
    tilt: float
    turns: int


@dataclass(frozen=True)
class Place:
    item: str
    bag: int
    lane: int
    flat: bool = False


@dataclass(frozen=True)
class Remove:
    item: str


@dataclass(frozen=True)
class Finish:
    pass


@dataclass(frozen=True)
class Placed:
    item: Item
    bag: int
    lane: int
    width: int
    level: int
    height: int
    flat: bool

    @property
    def columns(self):
        return range(self.lane, self.lane + self.width)


@dataclass(frozen=True)
class View:
    remaining: tuple[Item, ...]
    placed: tuple[Placed, ...]
    bag_limit: float
    tilt: float
    turns_left: int


def fixture(seed, *, shift=False):
    rng = Random(seed)
    names = ["can", "bread", "eggs", "juice", rng.choice(("apples", "yogurt")),
             rng.choice(("can", "rice"))]
    if shift:
        names.append(rng.choice(("apples", "can", "yogurt")))
    rng.shuffle(names)
    items = tuple(Item(f"{name}-{i + 1}", *CATALOG[name]) for i, name in enumerate(names))
    return Fixture(seed, items, rng.choice((8.5, 9.0, 10.0)), rng.choice((12, 17, 21)) + 2 * shift,
                   len(items) + 4)


def overlaps(left, right):
    return left.bag == right.bag and left.lane < right.lane + right.width and right.lane < left.lane + left.width


def heightmap(stack, bag):
    heights = [0] * WIDTH
    for obj in stack:
        if obj.bag == bag:
            for lane in obj.columns:
                heights[lane] = max(heights[lane], obj.level + obj.height)
    return heights


def proposed(item, place, stack):
    if not 0 <= place.bag < BAGS:
        raise ValueError("Bag out of range")
    width, height = (item.width + 1, 1) if place.flat and item.height > 1 else (item.width, item.height)
    if place.flat and item.height == 1 or not 0 <= place.lane <= WIDTH - width:
        raise ValueError("Item footprint does not fit")
    slots = heightmap(stack, place.bag)[place.lane:place.lane + width]
    level = max(slots)
    if level + height > MAX_HEIGHT:
        raise ValueError("Bag height exceeded")
    return Placed(item, place.bag, place.lane, width, level, height, place.flat)


def placements(view, item):
    levels = [heightmap(view.placed, bag) for bag in range(BAGS)]
    for bag in range(BAGS):
        for flat in (False, True) if item.height > 1 else (False,):
            width, height = (item.width + 1, 1) if flat else (item.width, item.height)
            for lane in range(WIDTH - width + 1):
                level = max(levels[bag][lane:lane+width])
                if level + height <= MAX_HEIGHT:
                    action = Place(item.key, bag, lane, flat)
                    yield action, Placed(item, bag, lane, width, level, height, flat)


def carry(stack, bag_limit, tilt):
    slope = tan(radians(tilt))
    crushed, fallen, wrong_orientation, overloaded, tipping = set(), set(), set(), set(), set()
    for bag in range(BAGS):
        contents = [p for p in stack if p.bag == bag]
        if not contents:
            continue
        mass = sum(p.item.mass for p in contents)
        if mass > bag_limit:
            overloaded.add(bag)
        center = sum(p.item.mass * (p.lane + p.width / 2) for p in contents) / mass
        height = sum(p.item.mass * (p.level + p.height / 2) for p in contents) / mass
        if center - slope * height < .1 or center + slope * height > WIDTH - .1:
            tipping.add(bag)
        for p in contents:
            above = sum(q.item.mass * (min(p.lane+p.width, q.lane+q.width)-max(p.lane, q.lane)) / q.width
                        for q in contents if q.level >= p.level+p.height and overlaps(p,q))
            if above > p.item.pressure_limit:
                crushed.add(p.item.key)
            if p.flat and p.item.upright:
                wrong_orientation.add(p.item.key)
            if p.level:
                contact = [lane for lane in p.columns if any(
                    q.level+q.height == p.level and lane in q.columns for q in contents)]
                left, right = (min(contact), max(contact)+1) if contact else (1., 0.)
                projected = p.lane + p.width/2
                if projected-slope*p.height/2 < left or projected+slope*p.height/2 > right or slope > p.item.friction:
                    fallen.add(p.item.key)
    return {"crushed": sorted(crushed), "fallen": sorted(fallen), "wrong_orientation": sorted(wrong_orientation),
            "overloaded": sorted(overloaded), "tipping": sorted(tipping)}


def defects(audit):
    return sum(map(len, audit.values()))


class PackingGym:
    def reset(self, puzzle):
        self.puzzle = puzzle
        self.remaining = {item.key: item for item in puzzle.items}
        self.stack = []
        self.turn = 0
        self.done = False
        return self.observe()

    def observe(self):
        return View(tuple(self.remaining.values()), tuple(self.stack),
                    self.puzzle.bag_limit, self.puzzle.tilt, self.puzzle.turns-self.turn)

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before starting another episode")
        reward = -.015
        if isinstance(action, Place):
            if action.item not in self.remaining:
                raise ValueError("Choose an unpacked item")
            placed = proposed(self.remaining[action.item], action, self.stack)
            self.stack.append(placed)
            del self.remaining[action.item]
            reward += .04
        elif isinstance(action, Remove):
            placed = next((p for p in self.stack if p.item.key == action.item), None)
            if placed is None or any(q.level >= placed.level + placed.height and overlaps(placed, q)
                                     for q in self.stack):
                raise ValueError("Only uncovered packed items can be removed")
            self.stack.remove(placed)
            self.remaining[placed.item.key] = placed.item
            reward -= .04
        elif not isinstance(action, Finish):
            raise ValueError("Unknown action")
        self.turn += 1
        self.done = isinstance(action, Finish) or self.turn >= self.puzzle.turns
        audit = None
        if self.done:
            audit = self.score()
            reward += 1.5 if audit["success"] else -.25 * (audit["missing"] + defects(audit["carry"]))
        return self.observe(), reward, self.done, audit

    def score(self):
        if not self.done:
            raise RuntimeError("Finish the episode before scoring")
        audit = carry(self.stack, self.puzzle.bag_limit, self.puzzle.tilt)
        return {"success": not self.remaining and not defects(audit), "missing": len(self.remaining),
                "carry": audit, "turns": self.turn}
