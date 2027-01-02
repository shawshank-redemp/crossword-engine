"""Tests for the second grid search: used when the first search finds too few clean grids."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import creator  # noqa: E402
import grid  # noqa: E402

ANSWERS = ["LABORDA", "BREXIT", "ARTEX", "LEEDS", "BRISTOL", "MINOGUE", "KYLIE", "COLES", "KERCH",
           "POETRY", "OPENAI", "AMAZON", "ZERBI", "DINERS", "SEMLEY", "COSMOS", "STADIUM", "DENVER"]


def pool(leaks=()):
    words = [{"answer": a, "clue": "Plain clue", "article_id": f"a{i}"} for i, a in enumerate(ANSWERS)]
    for first, second in leaks:
        next(w for w in words if w["answer"] == first)["clue"] = f"Clue that names {second.title()}"
    return words


class SecondSearch(unittest.TestCase):
    def test_conflicting_words_never_share_a_grid(self):
        conflicts = creator.word_conflicts(pool([("KYLIE", "MINOGUE"), ("LEEDS", "COLES")]), True)
        self.assertEqual(conflicts["MINOGUE"], {"KYLIE"})
        found = 0
        for seed in range(600):
            res = grid.build_clean_grid(ANSWERS, conflicts, seed)
            if res:
                found += 1
                answers = {e["answer"] for e in res["words"]}
                self.assertEqual(len(answers), 8)
                self.assertFalse({"KYLIE", "MINOGUE"} <= answers or {"LEEDS", "COLES"} <= answers)
        self.assertGreater(found, 0)

    def test_same_seed_same_grid(self):
        for seed in range(60):
            self.assertEqual(grid.build_clean_grid(ANSWERS, {}, seed),
                             grid.build_clean_grid(ANSWERS, {}, seed))

    def test_used_when_the_first_search_finds_nothing(self):
        real = creator.build_grid
        creator.build_grid = lambda *a, **k: (_ for _ in ()).throw(creator.GridError("none"))
        try:
            grids, stats = creator.build_all_grids(pool([("KYLIE", "MINOGUE")]), range(200), target=5)
        finally:
            creator.build_grid = real
        self.assertGreater(stats["usable_grids"], 0)
        self.assertGreater(stats["second_search_tries"], 0)
        usable, rule = creator.choose_grids(grids)
        self.assertEqual(rule, "at most one answer per article")
        self.assertTrue(all(not creator.clue_leak(g["words"]) for g in usable))

    def test_not_used_when_there_are_enough_grids(self):
        old, creator.MIN_USABLE_GRIDS = creator.MIN_USABLE_GRIDS, 1
        try:
            _, stats = creator.build_all_grids(pool(), range(30), target=1)
        finally:
            creator.MIN_USABLE_GRIDS = old
        self.assertEqual(stats["second_search_tries"], 0)


if __name__ == "__main__":
    unittest.main()
