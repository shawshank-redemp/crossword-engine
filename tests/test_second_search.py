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


class ExtraWordRounds(unittest.TestCase):
    """Extra rounds ask for shorter words only while the words cannot make enough grids."""

    def build(self, ready):
        calls, answers = [], iter(ready)
        saved = {n: getattr(creator, n) for n in
                 ("generate_candidates", "review", "repair", "finalize", "ready_for_grid")}

        def fake_candidates(topic, arts, taken, ask, avoid=(), tips=(), follow_up=False, short=False):
            calls.append((topic, short))
            return [], []

        creator.generate_candidates = fake_candidates
        creator.review = creator.repair = lambda *a, **k: None
        creator.finalize = lambda *a, **k: ([], [])
        creator.ready_for_grid = lambda accepted: next(answers)
        try:
            creator.build_words([], [], None, {})
        finally:
            for name, value in saved.items():
                setattr(creator, name, value)
        return sum(short for _, short in calls) // 3, sum(not short for _, short in calls) // 3

    def test_no_extra_round_when_the_words_are_ready(self):
        self.assertEqual(self.build([True]), (0, creator.MAX_WORD_ROUNDS))

    def test_extra_rounds_stop_as_soon_as_the_words_are_ready(self):
        self.assertEqual(self.build([False, False, True]), (2, creator.MAX_WORD_ROUNDS))

    def test_extra_rounds_have_a_limit(self):
        self.assertEqual(self.build([False] * 9), (creator.MAX_EXTRA_ROUNDS, creator.MAX_WORD_ROUNDS))

    def test_only_extra_rounds_ask_for_short_words(self):
        self.assertNotIn("EXTRA REQUEST", creator.answers_prompt("sports", []))
        self.assertIn("4 to 6 letters", creator.answers_prompt("sports", [], short=True))

    def test_ready_needs_enough_clean_grids(self):
        words = {t: [] for t in creator.TOPICS}
        for i, w in enumerate(pool()):
            words[creator.TOPICS[i % 3]].append(dict(w, kind="word"))
        self.assertTrue(creator.ready_for_grid(words))
        self.assertFalse(creator.ready_for_grid({t: w[:2] for t, w in words.items()}))


if __name__ == "__main__":
    unittest.main()
