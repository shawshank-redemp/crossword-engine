"""Tests for the grid rules (no clue leak, one answer per article), the judge's new fields,
and the trained vs untrained comparison in run.py. No network: Gemini and Ollama are faked.
Run: python3 -m unittest discover -s tests -v"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402
import learn  # noqa: E402
import player  # noqa: E402
import run  # noqa: E402


def entry(answer, clue, article, topic="sports", type_="type-a"):
    return {"answer": answer, "clue": clue, "article_id": article, "topic": topic, "type": type_,
            "id": answer.lower(), "direction": "across", "row": 0, "col": 0,
            "source_title": "t", "source_url": "u", "source_date": "2026-12-15"}


class ClueLeak(unittest.TestCase):
    def test_answer_in_another_clue_is_a_leak(self):
        words = [entry("LEEDS", "Leeds win the derby", "a1"), entry("FULHAM", "Fulham lose to Leeds", "a2")]
        self.assertTrue(creator.clue_leak(words))

    def test_the_leak_ignores_case(self):
        words = [entry("LEEDS", "Leeds win the derby", "a1"), entry("FULHAM", "the leeds crowd", "a2")]
        self.assertTrue(creator.clue_leak(words))

    def test_the_leak_ignores_accents(self):
        words = [entry("CAFE", "Head to the cafe at noon", "a1"),
                 entry("COFFEE", "The Café serves it", "a2")]
        self.assertTrue(creator.clue_leak(words))

    def test_a_word_inside_another_word_is_not_a_leak(self):
        words = [entry("ART", "Gallery show opens", "a1"), entry("STRATEGY", "A plan", "a2")]
        self.assertFalse(creator.clue_leak(words))

    def test_a_clean_set_is_not_a_leak(self):
        words = [entry("KERCH", "Bridge closed after the blast", "a1"),
                 entry("COLES", "Supermarket chain cuts prices", "a2")]
        self.assertFalse(creator.clue_leak(words))


class ChooseGrids(unittest.TestCase):
    def grid(self, seed, words, crossings=0):
        return {"seed": seed, "grid": [], "words": words, "crossings": crossings}

    def test_one_answer_per_article_is_preferred(self):
        g1 = self.grid(1, [entry("AAA", "x", "a1"), entry("BBB", "y", "a2")])
        g2 = self.grid(2, [entry("CCC", "x", "a1"), entry("DDD", "y", "a1")])
        kept, rule = creator.choose_grids([g1, g2])
        self.assertEqual([g["seed"] for g in kept], [1])
        self.assertEqual(rule, "at most one answer per article")

    def test_two_per_article_is_the_fallback(self):
        g = self.grid(2, [entry("CCC", "x", "a1"), entry("DDD", "y", "a1")])
        kept, rule = creator.choose_grids([g])
        self.assertEqual([x["seed"] for x in kept], [2])
        self.assertIn("two answers per article", rule)

    def test_a_leaky_grid_is_never_kept_even_in_the_fallback(self):
        leaky = self.grid(3, [entry("AAA", "x", "a1"), entry("BBB", "the AAA story", "a2")])
        clean = self.grid(4, [entry("CCC", "x", "a1"), entry("DDD", "y", "a1")])
        kept, rule = creator.choose_grids([leaky, clean])
        self.assertEqual([g["seed"] for g in kept], [4])

    def test_no_clean_grid_gives_nothing(self):
        leaky = self.grid(3, [entry("AAA", "x", "a1"), entry("BBB", "the AAA story", "a2")])
        kept, rule = creator.choose_grids([leaky])
        self.assertEqual(kept, [])
        self.assertEqual(rule, "no grid without a clue leak")

    def test_no_grid_kept_has_a_leak(self):
        grids = [self.grid(i, [entry("AAA", "x", "a1"), entry("BBB", "AAA here", f"a{i}")])
                 for i in range(5)]
        grids.append(self.grid(9, [entry("CCC", "x", "a1"), entry("DDD", "y", "a2")]))
        kept, _ = creator.choose_grids(grids)
        self.assertTrue(kept)
        for g in kept:
            self.assertFalse(creator.clue_leak(g["words"]))


class JudgeFields(unittest.TestCase):
    def test_the_judge_writes_the_steps_in_order(self):
        text = creator.JUDGE_RULES
        order = ["(a) asks_for", "(b) answer_is_kind", "(c) alternatives", "(d) pointer"]
        positions = [text.index(s) for s in order]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[-1], text.index("Then decide the verdict"))

    def test_the_judge_reply_carries_the_new_fields(self):
        reply = creator.JUDGE_RULES.split("Reply with JSON only")[1]
        for field in ["asks_for", "answer_is_kind", "alternatives", "pointer", "verdict"]:
            self.assertIn(f'"{field}"', reply)

    def judge(self, result):
        fake = lambda prompt, stage="", topic="": {"results": [dict(i=0, quote="q", **result)]}
        items = [{"answer": "KERCH", "clue": "c", "article_id": "a1", "topic": "current_affairs",
                  "source": "article", "fact_quotes": ["q"]}]
        arts = {"a1": {"id": "a1", "headline": "h", "body_text": "q"}}
        return creator.judge_reasons(items, arts, fake)

    def base(self, **over):
        d = {"asks_for": "a place", "answer_is_kind": "yes", "alternatives": [],
             "pointer": "the bridge at Kerch", "verdict": "ok"}
        d.update(over)
        return d

    def test_a_clean_verdict_passes(self):
        self.assertEqual(self.judge(self.base()), {})

    def test_the_answer_not_of_the_asked_kind_is_rejected(self):
        reasons = self.judge(self.base(answer_is_kind="no", verdict="ok"))
        self.assertIn("not exactly the kind of thing", reasons[0])

    def test_a_no_pointer_verdict_is_rejected(self):
        reasons = self.judge(self.base(verdict="no_pointer", pointer="none"))
        self.assertIn("does not point to the answer", reasons[0])

    def test_a_vague_verdict_is_rejected(self):
        reasons = self.judge(self.base(verdict="vague", alternatives=["A", "B"]))
        self.assertIn("too vague", reasons[0])


class ComparePieces(unittest.TestCase):
    def test_fan_distance_is_zero_inside_5_to_6(self):
        self.assertEqual([run.fan_distance(s) for s in (5, 6)], [0, 0])

    def test_fan_distance_counts_from_the_band(self):
        self.assertEqual(run.fan_distance(3), 2)
        self.assertEqual(run.fan_distance(8), 2)

    def test_metrics_share_and_average(self):
        m = run.compare_metrics([5, 6, 3, 8])
        self.assertEqual(m["fan_scores"], 4)
        self.assertEqual(m["share_5_or_6"], 0.5)
        self.assertEqual(m["avg_distance_from_5_6"], 1.0)

    def test_metrics_with_no_scores(self):
        self.assertIsNone(run.compare_metrics([])["share_5_or_6"])

    def test_dates_after_the_limit_are_refused(self):
        with self.assertRaises(SystemExit):
            run.parse_pools(["2026-12-26=practice3"])
        with self.assertRaises(SystemExit):
            run.parse_pools(["2027-01-01=practice3"])

    def test_a_day_inside_the_limit_is_allowed(self):
        self.assertEqual(run.parse_pools(["2026-12-25=practice3"]), [("2026-12-25", "practice3")])

    def test_pairs_need_an_equals_sign(self):
        with self.assertRaises(SystemExit):
            run.parse_pools(["2026-12-15"])


class CompareRun(unittest.TestCase):
    """run_compare end to end with fake grids and a fake player; checks the selection,
    the folders, and the output file."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pools = os.path.join(self.tmp, "pools")
        os.makedirs(self.pools)
        pool = [entry(f"WORD{i}", f"clue {i}", f"a{i}", topic=creator.TOPICS[i % len(creator.TOPICS)],
                      type_=learn.TYPES[i % len(learn.TYPES)]) for i in range(8)]
        for w in pool:
            w.update(kind="headline", fact_quotes=["q"], source_title="t", source_url="u")
        with open(os.path.join(self.pools, "2026-12-15.details.json"), "w", encoding="utf-8") as f:
            json.dump({"pool": pool}, f)
        self.memory_path = os.path.join(self.tmp, "memory.json")
        memory = learn.new_memory()
        memory["chances"][creator.FANS[0]][creator.TOPICS[0]][learn.TYPES[0]] = 0.9
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(memory, f)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def fake_grids(self, pool, seeds, target=None):
        grids = []
        for seed in range(30):
            words = [dict(w, id=w["answer"].lower(), direction="across", row=0, col=0)
                     for w in pool[: 4 + seed % 5]]
            grids.append({"seed": seed, "grid": [], "words": words, "crossings": seed % 3})
        return grids, {}

    def test_each_side_plays_its_best_grids_and_the_output_is_written(self):
        played = []

        def fake_play(date, ask=None, puzzle_dir=None, news_dir=None):
            with open(os.path.join(puzzle_dir, f"{date}.json"), encoding="utf-8") as f:
                puzzle = json.load(f)
            played.append(puzzle_dir)
            return {"plays": [{"persona": p, "words_solved": 5} for p in creator.FANS]}, {}

        out = os.path.join(self.tmp, "comparison")
        with mock.patch.object(creator, "build_all_grids", side_effect=self.fake_grids), \
                mock.patch.object(creator, "choose_grids", side_effect=lambda g: (g, "rule")), \
                mock.patch.object(player, "play_day", side_effect=fake_play):
            result = run.run_compare([f"2026-12-15={self.pools}"], self.memory_path, out,
                                     ollama=None, news_dir=self.tmp, seeds=range(30), top=10)
        self.assertEqual(len(played), 20)                      # 10 per side
        self.assertEqual(result["summary"]["trained"]["puzzles"], 10)
        self.assertEqual(result["summary"]["untrained"]["puzzles"], 10)
        self.assertEqual(result["exploration"], "off")
        self.assertTrue(os.path.exists(os.path.join(out, "comparison.json")))
        for side in ("trained", "untrained"):
            self.assertTrue(os.path.isdir(os.path.join(out, "2026-12-15", f"{side}-01")))
        self.assertEqual(result["summary"]["trained"]["share_5_or_6"], 1.0)

    def test_the_untrained_side_uses_the_empty_memory_chances(self):
        empty = learn.new_memory()["chances"]
        self.assertEqual(creator.chance(empty, creator.FANS[0], creator.TOPICS[0], learn.TYPES[0]),
                         creator.DEFAULT_CHANCE)


if __name__ == "__main__":
    unittest.main()
