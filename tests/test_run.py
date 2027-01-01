"""Tests for run.py with fake Gemini and fake Ollama (no network).
Run: python3 -m unittest discover -s tests -v"""
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402
import learn  # noqa: E402
import run  # noqa: E402
from test_creator import FakeGemini, WholeRunWithFakes  # noqa: E402

SEEDS = range(3)


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Fixture:
    """A made-up news folder with two dates, fake Gemini (words, judge, solve, rewrite and the
    learner's prompts), and a fake Ollama that solves half the clues and misses the rest."""

    def __init__(self, tmp, fail_answers=False):
        self.tmp = tmp
        self.news = os.path.join(tmp, "news")
        os.makedirs(self.news, exist_ok=True)
        self.helper = helper = WholeRunWithFakes()
        self.fail_answers = fail_answers
        self.clue_of, self.clues, solutions = {}, {}, {}
        k = 0
        for topic in helper.WORDS:
            for w in helper.WORDS[topic]:
                clue = f"Made-up clue number {k}"
                self.clue_of[(topic, w)] = clue
                self.clues[clue] = w
                solutions[clue] = []   # the news-free solver finds nothing
                k += 1

        def words_for(prompt):
            topic = re.search(r"Topic: (\w+)", prompt).group(1)
            return {"words": [{"answer": w, "clue": self.clue_of[(topic, w)],
                               "article_id": f"{topic}-article",
                               "fact_quotes": [helper.sentence(topic)], "kind": "word"}
                              for w in helper.WORDS[topic]]}
        self.gemini = FakeGemini(words=words_for, solutions=solutions)
        helper.make_news(tmp)                                   # writes tmp/2026-12-23.json
        shutil.move(os.path.join(tmp, "2026-12-23.json"), os.path.join(self.news, "2026-12-23.json"))
        with open(os.path.join(self.news, "2026-12-23.json"), encoding="utf-8") as f:
            data = json.load(f)
        for a in data["articles"]:
            a["published_date"] = "2026-12-24"
        with open(os.path.join(self.news, "2026-12-24.json"), "w", encoding="utf-8") as f:
            json.dump({"date": "2026-12-24", "articles": data["articles"]}, f)

    def ask(self, prompt, stage="", topic=""):
        if self.fail_answers and "Write crossword entries" in prompt:
            raise creator.DailyLimitError("Gemini's DAILY limit is used up (test)")
        if "A crossword clue was solved wrongly" in prompt:
            return {"verdict": "clue was fine"}
        if "Check each TIP below" in prompt:
            n = len(re.findall(r"^\d+\. \[", prompt.split("TIPS:\n")[1], re.M))
            return {"results": [{"i": i, "verdict": "keep"} for i in range(n)]}
        return self.gemini(prompt, stage, topic)

    def ollama(self, prompt):
        clue = prompt.split("Clue: ")[1].split("\n")[0]
        answer = self.clues.get(clue, "")
        return answer if len(clue) % 2 == 0 else "ZZZZ"      # about half right, half wrong

    def main(self, argv, **kw):
        return run.main(argv, ask=kw.get("ask", self.ask), ollama=self.ollama,
                        news_dir=self.news, seeds=SEEDS)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.fx = Fixture(self.tmp)
        self.out = os.path.join(self.tmp, "out")

    def read_mem(self):
        return learn.read_memory(os.path.join(self.out, "memory.json"))

    def test_one_round_writes_the_puzzle_plays_memory_copies_and_the_log(self):
        self.assertEqual(self.fx.main(["--out", self.out, "--dates", "2026-12-23"]), 0)
        for name in ("memory.json", "memory_round_0.json", "memory_round_1.json",
                     "log.json", "log.md", "2026-12-23.json", "2026-12-23.details.json"):
            self.assertTrue(os.path.exists(os.path.join(self.out, name)), name)
        self.assertEqual(self.read_mem()["rounds_done"], 1)
        with open(os.path.join(self.out, "2026-12-23.json"), encoding="utf-8") as f:
            puzzle = json.load(f)
        self.assertEqual(len(puzzle["plays"]), 3)                       # all three fans played
        with open(os.path.join(self.out, "log.json"), encoding="utf-8") as f:
            log = json.load(f)
        self.assertEqual(log[0]["hashes"]["fixed_rules_sha256"], creator.fixed_rules_hash())

    def test_refuses_to_start_when_memory_exists_unless_resume_or_reset(self):
        self.fx.main(["--out", self.out, "--dates", "2026-12-23"])
        self.assertEqual(self.fx.main(["--out", self.out, "--dates", "2026-12-23"]), 2)

    def test_resume_continues_at_the_next_round_and_keeps_earlier_copies(self):
        self.fx.main(["--out", self.out, "--dates", "2026-12-23"])
        first = sha_file(os.path.join(self.out, "memory_round_1.json"))
        self.assertEqual(self.fx.main(["--out", self.out, "--dates", "2026-12-23", "2026-12-24",
                                       "--resume"]), 0)
        self.assertEqual(self.read_mem()["rounds_done"], 2)
        self.assertEqual(sha_file(os.path.join(self.out, "memory_round_1.json")), first)
        self.assertTrue(os.path.exists(os.path.join(self.out, "memory_round_2.json")))

    def test_reset_moves_the_old_memory_to_a_backup_and_starts_again(self):
        self.fx.main(["--out", self.out, "--dates", "2026-12-23"])
        self.assertEqual(self.fx.main(["--out", self.out, "--dates", "2026-12-23", "--reset"]), 0)
        backups = [d for d in os.listdir(self.out) if d.startswith("backup-")]
        self.assertEqual(len(backups), 1)
        self.assertTrue(os.path.exists(os.path.join(self.out, backups[0], "memory.json")))
        self.assertEqual(self.read_mem()["rounds_done"], 1)

    def test_daily_limit_stops_cleanly_nothing_is_saved_and_resume_continues(self):
        failing = Fixture(os.path.join(self.tmp, "second"), fail_answers=True)
        code = failing.main(["--out", self.out, "--dates", "2026-12-23"])
        self.assertEqual(code, run.EXIT_DAILY_LIMIT)
        self.assertEqual(self.read_mem()["rounds_done"], 0)
        self.assertFalse(os.path.exists(os.path.join(self.out, "memory_round_1.json")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "2026-12-23.json")))
        # later, with the limit reset, --resume does the round
        self.assertEqual(self.fx.main(["--out", self.out, "--dates", "2026-12-23", "--resume"]), 0)
        self.assertEqual(self.read_mem()["rounds_done"], 1)

    def test_a_changed_guard_stops_the_run_before_the_round(self):
        self.fx.main(["--out", self.out, "--dates", "2026-12-23"])
        path = os.path.join(self.out, "memory.json")
        mem = learn.read_memory(path)
        mem["rounds_done"] = 0
        mem["guard"]["player_sha256"] = "0" * 64
        with open(path, "w", encoding="utf-8") as f:
            json.dump(mem, f)
        self.assertEqual(self.fx.main(["--out", self.out, "--dates", "2026-12-23", "--resume"]), 1)
        self.assertEqual(learn.read_memory(path)["rounds_done"], 0)

    def test_final_makes_final_1_with_memory_read_only(self):
        self.fx.main(["--out", self.out, "--dates", "2026-12-23"])
        mem = os.path.join(self.out, "memory.json")
        before = sha_file(mem)
        self.assertEqual(self.fx.main(["--out", self.out, "--final", "2026-12-23", "final-1"]), 0)
        self.assertEqual(sha_file(mem), before)
        with open(os.path.join(self.out, "final-1.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["puzzle_id"], "final-1")

    def test_final_without_memory_refuses(self):
        self.assertEqual(self.fx.main(["--out", self.out, "--final", "2026-12-23", "final-1"]), 2)

    def test_untrained_uses_empty_memory_in_a_baseline_folder(self):
        self.assertEqual(self.fx.main(["--out", self.out, "--untrained", "2026-12-23", "final-1"]), 0)
        base = os.path.join(self.out, "baseline")
        self.assertTrue(os.path.exists(os.path.join(base, "final-1.json")))
        self.assertEqual(learn.read_memory(os.path.join(base, "memory.json"))["rounds_done"], 0)
        self.assertEqual(learn.read_memory(os.path.join(base, "memory.json"))["tips"],
                         {t: [] for t in creator.TOPICS})

    def test_each_round_prefers_the_least_tried_type(self):
        with mock.patch.object(run.creator, "run", wraps=run.creator.run) as spy:
            self.fx.main(["--out", self.out, "--dates", "2026-12-23"])
        self.assertEqual(spy.call_args.kwargs["prefer_box"], ("sports", "headline"))

    def test_dates_default_to_the_december_26_to_30_rounds(self):
        self.assertEqual(run.DEFAULT_DATES, ["2026-12-26", "2026-12-27", "2026-12-28",
                                             "2026-12-29", "2026-12-30"])
        self.assertEqual(run.DEFAULT_OUT, "training")


class CreatorLearningHooks(unittest.TestCase):
    def test_tips_are_in_the_answers_prompt_after_the_rules(self):
        p = creator.answers_prompt("sports", [], tips=["Give the event and the date"])
        self.assertIn("TIPS FOR WRITING CLUES", p)
        self.assertIn("- Give the event and the date", p)
        self.assertLess(p.index("Answer rules"), p.index("TIPS FOR WRITING CLUES"))
        self.assertNotIn("TIPS FOR WRITING CLUES", creator.answers_prompt("sports", []))

    def test_load_tips_reads_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memory.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"tips": {"sports": [{"text": "Name the event", "round": 1,
                                                "backed_by": 1}]}}, f)
            self.assertEqual(creator.load_tips(path), {"sports": ["Name the event"]})
            self.assertEqual(creator.load_tips(os.path.join(tmp, "none.json")), {})

    def test_training_prefers_grids_with_the_least_tried_box_and_final_does_not(self):
        with_type = {"seed": 2, "crossings": 9, "scores": {f: 5.0 for f in creator.FANS},
                     "words": [{"topic": "sports", "type": "article_only"}] * 8}
        without = {"seed": 1, "crossings": 9, "scores": {f: 5.0 for f in creator.FANS},
                   "words": [{"topic": "sports", "type": "headline"}] * 8}
        other_topic = {"seed": 3, "crossings": 9, "scores": {f: 5.0 for f in creator.FANS},
                       "words": [{"topic": "entertainment", "type": "article_only"}] * 8}
        grids = [without, other_topic, with_type]
        self.assertIs(creator.pick_best(grids, prefer_box=("sports", "article_only")), with_type)
        # the topic counts too: an article_only word of another topic is not the box
        self.assertIs(creator.pick_best([without, other_topic],
                                        prefer_box=("sports", "article_only")), without)
        self.assertIs(creator.pick_best(grids), without)

    def test_daily_limit_is_its_own_error_and_a_creator_error(self):
        self.assertTrue(issubclass(creator.DailyLimitError, creator.CreatorError))

        def post(prompt, key, model):
            raise creator._Fatal("HTTP 429, DAILY limit used up (GenerateRequestsPerDay)")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(creator.DailyLimitError):
                creator.gemini_json("p", "k", "m", stage="answers", topic="sports", post=post,
                                    sleep=lambda s: None, cache_dir=tmp, log=lambda m: None)

    def test_name_sets_the_file_name_and_puzzle_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(tmp)
            out = os.path.join(tmp, "out")
            puzzle, _ = creator.run("2026-12-23", fx.ask, news_dir=fx.news, out_dir=out,
                                    memory_path=os.path.join(tmp, "none.json"), seeds=SEEDS,
                                    name="final-1")
            self.assertEqual(puzzle["puzzle_id"], "final-1")
            self.assertTrue(os.path.exists(os.path.join(out, "final-1.json")))
            self.assertTrue(os.path.exists(os.path.join(out, "final-1.details.json")))


if __name__ == "__main__":
    unittest.main()
