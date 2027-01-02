"""Tests for the grid search: seeds 0, 1, 2, ... until GRID_TARGET usable grids or MAX_SEEDS.
The grid builder is faked, so these tests need no saved pools. Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402


def words(n=8):
    """n words, each from its own article, no clue mentions another answer."""
    return [{"answer": "WORD" + "ABCDEFGH"[i], "clue": f"Clue number {i}", "article_id": f"a{i}", "topic": "sports",
             "type": "headline", "kind": "word", "source": "headline"} for i in range(n)]


def fake_build_grid(distinct=True):
    """A grid builder that gives a different grid for each seed (or the same one if not distinct)."""
    def build(pool, seed, max_attempts):
        key = seed if distinct else 0
        entries = [{"answer": a, "id": a.lower(), "direction": "across", "row": key, "col": i}
                   for i, a in enumerate(pool)]
        return {"grid": [f"{key}:{i}" for i in range(len(pool))], "words": entries}
    return build


class Constants(unittest.TestCase):
    def test_the_search_goes_to_1000_seeds_and_stops_at_50_usable_grids(self):
        self.assertEqual(creator.MAX_SEEDS, 1000)
        self.assertEqual(creator.GRID_TARGET, 50)
        self.assertEqual(list(creator.SEEDS), list(range(1000)))


class Search(unittest.TestCase):
    def test_it_stops_as_soon_as_the_target_of_usable_grids_is_reached(self):
        with mock.patch.object(creator, "build_grid", side_effect=fake_build_grid()):
            grids, stats = creator.build_all_grids(words(), range(1000), target=5)
        self.assertEqual(stats["seeds_tried"], 5)
        self.assertEqual(stats["usable_grids"], 5)
        self.assertEqual([g["seed"] for g in grids], [0, 1, 2, 3, 4])   # in seed order

    def test_if_the_target_is_not_reached_it_uses_every_seed_given(self):
        with mock.patch.object(creator, "build_grid", side_effect=fake_build_grid()):
            grids, stats = creator.build_all_grids(words(), range(7), target=100)
        self.assertEqual(stats["seeds_tried"], 7)
        self.assertEqual(stats["usable_grids"], 7)
        self.assertLess(stats["usable_grids"], creator.GRID_TARGET)

    def test_the_cap_is_the_seeds_given_even_with_no_target(self):
        with mock.patch.object(creator, "build_grid", side_effect=fake_build_grid()):
            grids, stats = creator.build_all_grids(words(), range(12))
        self.assertEqual(stats["seeds_tried"], 12)
        self.assertEqual(stats["usable_grids"], 12)
        self.assertIsNone(stats["target_usable"])

    def test_duplicate_grids_are_ignored_and_counted(self):
        with mock.patch.object(creator, "build_grid", side_effect=fake_build_grid(distinct=False)):
            grids, stats = creator.build_all_grids(words(), range(6), target=100)
        self.assertEqual(len(grids), 1)
        self.assertEqual(stats["repeats_skipped"], 5)
        self.assertEqual(stats["usable_grids"], 1)
        self.assertEqual(stats["seeds_tried"], 6)

    def test_a_grid_with_a_clue_leak_is_not_usable(self):
        pool = words()
        pool[0]["clue"] = "Clue that names WORDB"      # clue of word 0 names word 1: a leak
        with mock.patch.object(creator, "build_grid", side_effect=fake_build_grid()):
            grids, stats = creator.build_all_grids(pool, range(3), target=100)
        # every grid has both words, so every grid has the leak: none is usable
        self.assertEqual(stats["usable_grids"], 0)
        self.assertEqual(stats["unique_grids"], 3)

    def test_the_stats_say_how_many_seeds_and_usable_grids_there_were(self):
        with mock.patch.object(creator, "build_grid", side_effect=fake_build_grid()):
            _, stats = creator.build_all_grids(words(), range(1000), target=3)
        for key in ("seeds_tried", "usable_grids", "unique_grids", "grid_failures",
                    "repeats_skipped", "target_usable", "max_seeds"):
            self.assertIn(key, stats)
        self.assertEqual(stats["target_usable"], 3)
        self.assertEqual(stats["max_seeds"], 1000)


class SameSearchEverywhere(unittest.TestCase):
    def test_a_normal_run_asks_the_search_for_the_target(self):
        calls = []
        real = creator.build_all_grids

        def spy(pool, seeds, target=None):
            calls.append(target)
            return real(pool, seeds, target=target)
        with mock.patch.object(creator, "build_all_grids", side_effect=spy):
            self.assertIsNotNone(creator.GRID_TARGET)
            # run() passes GRID_TARGET; the comparison in run.py does the same
            src = open(os.path.join(ROOT, "creator.py"), encoding="utf-8").read()
            run_src = open(os.path.join(ROOT, "run.py"), encoding="utf-8").read()
        self.assertIn("build_all_grids(accepted, seeds, target=GRID_TARGET)", src)
        self.assertIn("build_all_grids(pool, seeds, target=creator.GRID_TARGET)", run_src)


if __name__ == "__main__":
    unittest.main()
