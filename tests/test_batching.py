"""Batched checks, the request limit, failure records, accents, month and weekday names, and
clues that end with a question mark. Fake Gemini only (no network, no cost).
Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import creator  # noqa: E402
from test_creator import ART, ARTS, FakeGemini, WholeRunWithFakes  # noqa: E402

ACCENT_ART = {
    "id": "a1", "topic": "sports", "tone": "news",
    "headline": "Martínez named as coach",
    "body_text": ("Roberto Martínez was named coach on Monday. Martínez signed a deal. "
                  "Geneviève Bujold was remembered by Bujold's friends."),
    "url": "https://example.com/a1", "published_date": "2026-12-19",
}


def make_items(n, source="article"):
    return [{"answer": f"WORD{i:02d}", "clue": f"Made-up clue {i}", "article_id": "a1",
             "topic": "sports", "kind": "word", "source": source,
             "fact_quotes": [ART["body_text"].split(". ")[0]]} for i in range(n)]


class Accents(unittest.TestCase):
    def test_fold_removes_accents(self):
        self.assertEqual(creator.fold("Martínez"), "Martinez")
        self.assertEqual(creator.fold("Geneviève"), "Genevieve")

    def test_accented_article_word_counts_as_the_plain_answer(self):
        w = {"answer": "MARTINEZ", "clue": "Coach named on Monday in the new deal",
             "article_id": "a1", "kind": "word", "source": "article",
             "fact_quotes": ["Roberto Martínez was named coach on Monday."]}
        kind, reason = creator.code_check(w, {"a1": ACCENT_ART}, set())
        self.assertNotEqual(kind, "answer", reason)

    def test_accented_name_in_the_clue_is_found_in_the_accented_article(self):
        w = {"answer": "FRIENDS", "clue": "An actor named Geneviève Bujold is honoured by her people",
             "article_id": "a1", "kind": "word", "source": "article",
             "fact_quotes": ["Geneviève Bujold was remembered by Bujold's friends."]}
        self.assertIsNone(creator.clue_problem(w, ACCENT_ART))

    def test_a_name_missing_from_the_article_is_still_rejected(self):
        w = {"answer": "FRIENDS", "clue": "An actor named Hollywood Bujold is honoured by her people",
             "article_id": "a1", "kind": "word", "source": "article",
             "fact_quotes": ["Geneviève Bujold was remembered by Bujold's friends."]}
        self.assertIn("Hollywood", creator.clue_problem(w, ACCENT_ART))


class MonthsAndWeekdays(unittest.TestCase):
    def test_month_and_weekday_names_are_not_clue_names(self):
        self.assertEqual(creator.clue_names("Match on Sunday 28 December against a rival"), [])

    def test_other_capitalised_names_are_still_checked(self):
        self.assertEqual(creator.clue_names("Match on Sunday at Anfield"), ["Anfield"])

    def test_a_weekday_next_to_a_name_does_not_make_the_answer_part_of_a_longer_name(self):
        text = "The team played on Sunday. Sunday was a good day for the club."
        self.assertFalse(creator.part_of_longer_name("SUNDAY", text))


class QuestionMarks(unittest.TestCase):
    def test_a_clue_that_ends_with_a_question_mark_is_sent_for_a_rewrite(self):
        self.assertEqual(creator.clue_check("FERRY", "Which boat carries people across water?"),
                         ("clue", "the clue is a question, not a straight clue"))

    def test_a_statement_clue_is_fine(self):
        self.assertEqual(creator.clue_check("FERRY", "Boat that carries people across water"),
                         ("ok", None))


class PromptFollowUps(unittest.TestCase):
    def test_follow_up_prompt_lists_used_answers_and_the_four_reasons(self):
        p = creator.answers_prompt("sports", [ART], avoid=["FERRY", "CAPTAIN"])
        self.assertIn("do not use any of these answers again: FERRY, CAPTAIN", p)
        for reason in ("over 9 letters", "part of a longer name", "copies 5 words in a row",
                       "appears in its own clue"):
            self.assertIn(reason, p)

    def test_first_prompt_has_no_used_list(self):
        p = creator.answers_prompt("sports", [ART])
        self.assertNotIn("ALREADY USED", p)
        self.assertNotIn("over 9 letters", p)

    def test_the_rewrite_prompt_does_not_list_answers(self):
        items = [dict(make_items(1)[0], problem="the clue is empty")]
        p = creator.rewrite_prompt(items, ARTS)
        self.assertNotIn("ALREADY USED", p)


class Batches(unittest.TestCase):
    def test_chunks_are_at_most_ten_and_never_empty(self):
        self.assertEqual([len(c) for c in creator.chunks(list(range(23)))], [10, 10, 3])
        self.assertEqual(creator.chunks([]), [])
        self.assertEqual(creator.CHECK_BATCH, 10)

    def test_judge_and_solve_are_batched_in_tens(self):
        fake = FakeGemini()
        items = make_items(23)
        creator.review(items, ARTS, fake)
        self.assertEqual(fake.calls["judge"], 3)
        self.assertEqual(fake.calls["solve"], 3)

    def test_headline_and_article_solves_are_sent_separately(self):
        stages = []
        fake = FakeGemini()

        def ask(prompt, stage="", topic=""):
            stages.append(stage)
            return fake(prompt, stage, topic)
        items = make_items(2, "headline") + make_items(2, "article")
        for i, c in enumerate(items):
            c["answer"] = f"WORD{i:02d}"
        creator.review(items, ARTS, ask, headlines=["Harbour lights come on"])
        self.assertEqual(stages, ["judge", "solve", "solve-headline", "openbook", "openbook-headline"])

    def test_no_request_is_sent_with_nothing_in_it(self):
        fake = FakeGemini()
        creator.review([], ARTS, fake)
        creator.repair([], ARTS, fake)
        self.assertEqual(sum(fake.calls.values()), 0)
        self.assertEqual(fake.prompts, [])

    def test_rewrites_are_batched_in_tens(self):
        fake = FakeGemini()
        items = make_items(12)
        for c in items:
            c["problem"] = "the clue is empty"
        creator.rewrite_clues(items, ARTS, fake)
        self.assertEqual(fake.calls["rewrite"], 2)


class RequestLimit(unittest.TestCase):
    def tearDown(self):
        creator.BUDGET["active"] = False
        creator.REQUESTS.clear()
        creator.FAILURES.clear()

    def test_the_limit_stops_the_next_request_during_a_puzzle(self):
        creator.CALLS.clear()
        creator.CALLS["answers"] = creator.REQUEST_LIMIT
        creator.BUDGET["active"] = True

        def never(*a, **k):
            raise AssertionError("no request may be sent past the limit")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(creator.RequestLimitReached):
                creator.gemini_json("p", "k", "m", stage="judge", post=never, cache_dir=tmp,
                                    log=lambda *a: None)

    def test_the_limit_does_not_apply_outside_a_puzzle(self):
        creator.REQUESTS.clear()
        creator.REQUESTS["answers"] = creator.REQUEST_LIMIT + 5
        with tempfile.TemporaryDirectory() as tmp:
            data = creator.gemini_json("p", "k", "m", stage="judge", post=lambda *a: '{"ok": true}',
                                       cache_dir=tmp, log=lambda *a: None)
        self.assertEqual(data, {"ok": True})

    def test_the_limit_is_70(self):
        self.assertEqual(creator.REQUEST_LIMIT, 70)

    def test_a_retry_counts_as_a_request_and_a_failure_is_recorded(self):
        creator.REQUESTS.clear()
        creator.FAILURES.clear()
        replies = [creator._Retriable("HTTP 503", slow=True), '{"ok": true}']

        def post(*a):
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        with tempfile.TemporaryDirectory() as tmp:
            creator.gemini_json("p", "k", "m", stage="judge", post=post, sleep=lambda s: None,
                                cache_dir=tmp, log=lambda *a: None)
        self.assertEqual(creator.REQUESTS["judge"], 2)
        self.assertEqual(creator.FAILURES, [{"stage": "judge", "topic": "", "attempt": 1,
                                             "reason": "HTTP 503"}])


class RoundsAndLimitInBuild(unittest.TestCase):
    def articles(self, tmp):
        news_dir = WholeRunWithFakes().make_news(tmp)
        return creator.load_day("2026-12-23", news_dir)["articles"]

    def counting_ask(self, fake, tmp):
        """ask(prompt, stage, topic) the way run() uses it: every request goes through
        gemini_json, so it is counted and the limit applies. The fake gives the reply."""
        import json

        def post(prompt, key, model):
            return json.dumps(fake(prompt))
        return lambda prompt, stage="", topic="": creator.gemini_json(
            prompt, "k", "m", stage=stage, topic=topic, post=post, sleep=lambda s: None,
            cache_dir=tmp, log=lambda *a: None)

    def words_fake(self, per_topic):
        clues = {}
        wrap = WholeRunWithFakes()

        def words_for(prompt):
            import re
            topic = re.search(r"Topic: (\w+)", prompt).group(1)
            words = wrap.WORDS[topic][:per_topic]
            out = []
            for w in words:
                clues.setdefault((topic, w), f"Made-up clue number {len(clues)} for {topic}")
                out.append({"answer": w, "clue": clues[(topic, w)], "article_id": f"{topic}-article",
                            "fact_quotes": [wrap.sentence(topic)], "kind": "word"})
            return {"words": out}
        return FakeGemini(words=words_for, solutions={c: [] for c in clues.values()})

    def test_a_topic_with_enough_words_gets_no_second_round(self):
        wrap = WholeRunWithFakes()
        fake = self.words_fake(12)
        with tempfile.TemporaryDirectory() as tmp:
            articles = self.articles(tmp)
            by_topic = {}
            real_counts = creator.type_counts

            def counts(accepted, headlines):
                # sports: 5 headline and 4 article_only words are enough; the others are short
                if accepted and accepted[0]["topic"] == "sports":
                    return {"headline": 5, "article_only": 4}
                return real_counts(accepted, headlines)
            with mock.patch.object(creator, "type_counts", side_effect=counts):
                accepted, dropped, rounds, limit_hit = creator.build_words(
                    articles, [], fake, {})
        self.assertEqual(rounds, {"sports": 1, "entertainment": 4, "current_affairs": 4})
        self.assertFalse(limit_hit)

    def test_at_the_limit_the_words_already_checked_are_kept(self):
        # round 1: 3 word replies, 1 judge, 1 solve and 1 open-book solve = 6 successful replies.
        # The limit is 6, so round 2 is not started and the six checked words are kept.
        fake = self.words_fake(2)
        with tempfile.TemporaryDirectory() as tmp:
            articles = self.articles(tmp)
            ask = self.counting_ask(fake, tmp)
            with mock.patch.object(creator, "REQUEST_LIMIT", 6):
                creator.CALLS.clear()
                creator.BUDGET["active"] = True
                try:
                    accepted, dropped, rounds, limit_hit = creator.build_words(articles, [], ask, {})
                finally:
                    creator.BUDGET["active"] = False
        kept = sum(len(v) for v in accepted.values())
        self.assertEqual(kept, 6)
        self.assertTrue(limit_hit)
        self.assertEqual(sum(creator.CALLS.values()), 6)

    def test_words_not_fully_checked_at_the_limit_are_dropped(self):
        fake = self.words_fake(12)
        with tempfile.TemporaryDirectory() as tmp:
            articles = self.articles(tmp)
            ask = self.counting_ask(fake, tmp)
            with mock.patch.object(creator, "REQUEST_LIMIT", 4):
                creator.CALLS.clear()
                creator.BUDGET["active"] = True
                try:
                    accepted, dropped, rounds, limit_hit = creator.build_words(articles, [], ask, {})
                finally:
                    creator.BUDGET["active"] = False
        self.assertTrue(limit_hit)
        self.assertEqual(sum(len(v) for v in accepted.values()), 0)
        self.assertTrue(any("not checked" in d["reason"] for d in dropped))


class VagueVerdict(unittest.TestCase):
    def test_a_vague_verdict_fails_the_clue_with_a_reason(self):
        item = make_items(1)[0]
        reasons = creator.judge_reasons([item], ARTS, lambda p, s: {"results": [
            {"i": 0, "verdict": "vague", "quote": ""}]})
        self.assertIn("too vague", reasons[0])

    def test_the_judge_rules_define_vague(self):
        text = creator.JUDGE_RULES
        self.assertIn('"vague"', text)
        self.assertIn("alternatives are two or more", text)
        self.assertIn("could not tell which answer", text)
        self.assertIn('"vague"', text.split("Reply with JSON only")[1])

    def test_the_word_writing_prompt_is_unchanged_by_the_vague_rule(self):
        self.assertNotIn("vague", creator.ANSWER_RULES.lower())

    def test_a_vague_clue_is_rewritten_once_then_dropped_if_still_vague(self):
        arts = ARTS
        item = make_items(1)[0]
        item.update(judged=False, solved=False)
        calls = []

        def ask(prompt, stage="", topic=""):
            calls.append(stage)
            if stage in ("judge", "recheck-judge"):
                return {"results": [{"i": 0, "verdict": "vague", "quote": ""}]}
            if stage == "rewrite":
                return {"results": [{"i": 0, "clue": "Still vague clue", "fact_quotes": []}]}
            return {"results": [{"i": 0, "answers": []}]}
        cands = [item]
        creator.review(cands, arts, ask)
        creator.repair(cands, arts, ask)
        accepted, dropped = creator.finalize(cands, arts)
        self.assertEqual(accepted, [])
        self.assertEqual(calls.count("rewrite"), 1)
        self.assertIn("too vague", dropped[0]["reason"])


def setUpModule():
    """These tests cover the normal word rounds only; extra rounds have their own tests."""
    global _extra
    _extra, creator.MAX_EXTRA_ROUNDS = creator.MAX_EXTRA_ROUNDS, 0


def tearDownModule():
    creator.MAX_EXTRA_ROUNDS = _extra


if __name__ == "__main__":
    unittest.main()
