"""build_words with fake Gemini replies: what happens to a word whose clue fails a check, and to
its rewrite. Every check (judge, blind solve, open-book solve) and the code check run again on a
rewritten clue before it can be kept. No network: Gemini is faked.
Run: python3 -m unittest discover -s tests -v"""
import collections
import os
import re
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402

ART = {
    "id": "a1", "topic": "sports", "tone": "news",
    "headline": "Harbour lights come on",
    "body_text": ("The harbour lights came on at dusk and the ferry crew cheered. "
                  "Captain Ruth Moss waved from the bridge as the ferry sailed past the old lighthouse."),
    "url": "https://example.com/a1", "published_date": "2026-12-23",
}
FACT = "the ferry crew cheered"          # a real sentence in ART
ANSWER = "FERRY"
CLUE = "Boats that carry crew across the harbour"          # the first clue (it will fail)
REWRITE = "Vessel that took the crew past the lighthouse"  # the rewrite (it passes unless a test says no)
ITEM = re.compile(r"ITEM i=(\d+) (?:article_id=\S+ )?CLUE: (.*?) (?:ANSWER|LETTERS): ")


class Fake:
    """Answers each kind of request by its clue text. Counts the requests of each kind."""

    def __init__(self, judge_fails=(), solve_finds=(), openbook_misses=(), rewrite_clue=REWRITE):
        self.judge_fails = set(judge_fails)       # clues the judge rejects
        self.solve_finds = set(solve_finds)       # clues the news-free solver answers (so they fail)
        self.openbook_misses = set(openbook_misses)  # clues the open-book solver cannot answer
        self.rewrite_clue = rewrite_clue
        self.calls = collections.Counter()

    def __call__(self, prompt, stage="", topic=""):
        items = ITEM.findall(prompt)
        if "Write crossword entries" in prompt:
            self.calls["words"] += 1
            if "Topic: sports" not in prompt:
                return {"words": []}
            return {"words": [{"answer": ANSWER, "clue": CLUE, "article_id": "a1", "kind": "word",
                               "fact_quotes": [FACT]}]}
        if "Then decide the verdict" in prompt:
            self.calls["judge"] += 1
            return {"results": [{"i": int(i), "verdict": "awkward" if clue in self.judge_fails else "ok",
                                 "quote": ""} for i, clue in items]}
        if "List every answer" in prompt:
            self.calls["solve"] += 1
            return {"results": [{"i": int(i), "answers": [ANSWER] if clue in self.solve_finds else []}
                                for i, clue in items]}
        if "Using only the NEWS" in prompt:
            self.calls["openbook"] += 1
            return {"results": [{"i": int(i), "answer": "" if clue in self.openbook_misses else ANSWER}
                                for i, clue in items]}
        if "Rewrite the clue" in prompt:
            self.calls["rewrite"] += 1
            return {"results": [{"i": int(i), "clue": self.rewrite_clue} for i, _ in items]}
        raise AssertionError("unknown prompt: " + prompt[:80])


def build(fake):
    """build_words for one round, with the sports topic only (the fake writes no other words)."""
    with mock.patch.object(creator, "MAX_WORD_ROUNDS", 1):
        accepted, dropped, rounds, limit_hit = creator.build_words([ART], [], fake, {})
    kept = [w for t in creator.TOPICS for w in accepted[t]]
    return kept, [d for d in dropped if d["topic"] == "sports"]


class JudgeRewrite(unittest.TestCase):
    def test_judge_fails_then_the_rewrite_passes_and_the_word_is_kept(self):
        fake = Fake(judge_fails={CLUE})
        kept, dropped = build(fake)
        self.assertEqual(dropped, [])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["answer"], ANSWER)
        self.assertEqual(kept[0]["clue"], REWRITE)
        self.assertTrue(kept[0]["rewritten"])
        self.assertTrue(kept[0]["first_problem"].startswith("judge says"))       # the first reason is kept
        self.assertTrue(kept[0]["first_problem"].startswith("judge says"))

    def test_judge_fails_and_the_rewrite_also_fails_and_the_word_is_dropped(self):
        fake = Fake(judge_fails={CLUE, REWRITE})
        kept, dropped = build(fake)
        self.assertEqual(kept, [])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["stage"], "judge")
        self.assertTrue(dropped[0]["reason"].endswith("(after rewrite)"))
        self.assertEqual(fake.calls["rewrite"], 1)                 # one rewrite only


class BlindSolveRewrite(unittest.TestCase):
    def test_blind_solve_fails_then_the_rewrite_passes_and_the_word_is_kept(self):
        kept, dropped = build(Fake(solve_finds={CLUE}))
        self.assertEqual(dropped, [])
        self.assertEqual(kept[0]["clue"], REWRITE)
        self.assertTrue(kept[0]["first_problem"].startswith("the clue can be answered without the news"))

    def test_blind_solve_fails_and_the_rewrite_also_fails_and_the_word_is_dropped(self):
        kept, dropped = build(Fake(solve_finds={CLUE, REWRITE}))
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["stage"], "solve")
        self.assertTrue(dropped[0]["reason"].endswith("(after rewrite)"))


class OpenBookRewrite(unittest.TestCase):
    def test_open_book_fails_then_the_rewrite_passes_and_the_word_is_kept(self):
        kept, dropped = build(Fake(openbook_misses={CLUE}))
        self.assertEqual(dropped, [])
        self.assertEqual(kept[0]["clue"], REWRITE)
        self.assertTrue(kept[0]["first_problem"].startswith("the clue does not lead"))

    def test_open_book_fails_and_the_rewrite_also_fails_and_the_word_is_dropped(self):
        kept, dropped = build(Fake(openbook_misses={CLUE, REWRITE}))
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["stage"], "openbook")
        self.assertTrue(dropped[0]["reason"].endswith("(after rewrite)"))


class EveryCheckAgainAfterRewrite(unittest.TestCase):
    def test_a_passing_rewrite_is_judged_solved_and_opened_again_before_it_is_kept(self):
        fake = Fake(judge_fails={CLUE})
        kept, _ = build(fake)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["checks"], {"code": True, "judge": True, "blind_solve": True,
                                             "open_book": True})
        # the first clue: judge only (it failed there, so no solve or open-book); the rewrite:
        # judge, blind solve and open-book again
        self.assertEqual(fake.calls["judge"], 2)
        self.assertEqual(fake.calls["solve"], 1)
        self.assertEqual(fake.calls["openbook"], 1)

    def test_a_rewrite_that_passes_the_judge_but_fails_the_blind_solve_is_dropped(self):
        kept, dropped = build(Fake(judge_fails={CLUE}, solve_finds={REWRITE}))
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["stage"], "solve")

    def test_a_rewrite_that_passes_judge_and_solve_but_fails_open_book_is_dropped(self):
        kept, dropped = build(Fake(judge_fails={CLUE}, openbook_misses={REWRITE}))
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["stage"], "openbook")

    def test_a_rewrite_that_fails_the_code_check_is_dropped(self):
        # the rewrite contains the answer, so the code check rejects it before any Gemini check
        fake = Fake(judge_fails={CLUE}, rewrite_clue="A ferry is a boat that crosses the harbour")
        kept, dropped = build(fake)
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["stage"], "code")
        self.assertTrue(dropped[0]["reason"].endswith("(after rewrite)"))
        self.assertEqual(fake.calls["judge"], 1)                   # the rewrite never reached the judge


_SAVED_EXTRA = creator.MAX_EXTRA_ROUNDS


def setUpModule():
    # These tests cover the normal word rounds only; extra rounds have their own tests.
    creator.MAX_EXTRA_ROUNDS = 0


def tearDownModule():
    creator.MAX_EXTRA_ROUNDS = _SAVED_EXTRA


if __name__ == "__main__":
    unittest.main()
