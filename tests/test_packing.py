import unittest

from grocerygym.__main__ import run
from grocerygym.physics import CATALOG, Finish, Fixture, Item, PackingGym, Place, Remove, fixture
from grocerygym.policies import first_fit, strong_base, train


def item(kind):
    return Item(kind, *CATALOG[kind])


def puzzle(*kinds, limit=9., tilt=17.):
    return Fixture(0, tuple(map(item, kinds)), limit, tilt, 15)


class GroceryTests(unittest.TestCase):
    def test_filled_bag_can_fail_due_to_crushed_bread(self):
        gym = PackingGym()
        gym.reset(puzzle("bread", "can"))
        gym.step(Place("bread", 0, 0))
        gym.step(Place("can", 0, 0))
        _, reward, done, score = gym.step(Finish())
        self.assertTrue(done)
        self.assertFalse(score["success"])
        self.assertEqual(score["missing"], 0)
        self.assertEqual(score["carry"]["crushed"], ["bread"])
        self.assertLess(reward, 0)

    def test_upright_bottle(self):
        gym = PackingGym()
        gym.reset(puzzle("juice"))
        gym.step(Place("juice", 0, 0, True))
        self.assertEqual(gym.step(Finish())[3]["carry"]["wrong_orientation"], ["juice"])

    def test_overhang_fails_and_can_be_repacked(self):
        gym = PackingGym()
        gym.reset(puzzle("can", "bread"))
        gym.step(Place("can", 0, 0))
        gym.step(Place("bread", 0, 0))
        with self.assertRaises(ValueError):
            gym.step(Remove("can"))
        self.assertIn("bread", gym.step(Finish())[3]["carry"]["fallen"])
        gym.reset(puzzle("can", "bread"))
        gym.step(Place("can", 0, 0))
        gym.step(Place("bread", 0, 0))
        gym.step(Remove("bread"))
        gym.step(Place("bread", 1, 0))
        self.assertTrue(gym.step(Finish())[3]["success"])

    def test_load_limit_is_independent_of_fit(self):
        gym = PackingGym()
        gym.reset(puzzle("can", limit=2.0))
        gym.step(Place("can", 0, 1))
        self.assertEqual(gym.step(Finish())[3]["carry"]["overloaded"], [0])

    def test_learning_and_reference_policies_are_replayable(self):
        demo = fixture(10000)
        a, b = (train(17, episodes=35) for _ in range(2))
        self.assertEqual(run(demo, a)[0], run(demo, b)[0])
        self.assertTrue(run(demo, strong_base)[0]["success"])
        self.assertFalse(run(demo, first_fit)[0]["success"])


if __name__ == "__main__":
    unittest.main()
