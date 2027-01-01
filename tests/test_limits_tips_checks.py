"""Tests for the final changes: the two request limits, every kept word passing all checks, the
headline preference, the per-type pool minimums, the one-retry tip flow, and the open-book solve.
No network: Gemini and Ollama are faked. Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import creator  # noqa: E402
import learn  # noqa: E402
from test_creator import CreatorError, _Retriable  # noqa: E402
from test_learn import DATE, FakeLearnGemini, make_round, play, save_new_memory  # noqa: E402

QUIET = lambda *a: None  # noqa: E731


def reset_counters():
    creator.REQUESTS.clear()
    creator.CALLS.clear()
    creator.FAILURES.clear()
    creator.CACHED.clear()


class TwoLimits(unittest.TestCase):
    def setUp(self):
        reset_counters()
        creator.BUDGET["active"] = True

    def tearDown(self):
        creator.BUDGET["active"] = False
        reset_counters()

    def test_the_success_limit_is_70_replies(self):
        self.assertEqual(creator.REQUEST_LIMIT, 70)
        self.assertEqual(creator.FAILURE_LIMIT, 40)

    def test_seventy_successful_replies_stop_the_next_request(self):
        creator.CALLS["answers"] = creator.REQUEST_LIMIT
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(creator.RequestLimitReached) as e:
                creator.gemini_json("p", "k", "m", stage="judge", post=lambda *a: "{}",
                                    cache_dir=tmp, log=QUIET)
        self.assertIn("successful Gemini replies", str(e.exception))

    def test_forty_failed_attempts_stop_the_next_request(self):
        creator.FAILURES.extend({"stage": "x", "topic": "", "attempt": i, "reason": "HTTP 503"}
                                for i in range(creator.FAILURE_LIMIT))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(creator.RequestLimitReached) as e:
                creator.gemini_json("p", "k", "m", stage="judge", post=lambda *a: "{}",
                                    cache_dir=tmp, log=QUIET)
        self.assertIn("failed Gemini attempts", str(e.exception))

    def test_failures_do_not_use_up_the_success_limit(self):
        creator.FAILURES.extend({"stage": "x", "topic": "", "attempt": i, "reason": "HTTP 503"}
                                for i in range(creator.FAILURE_LIMIT - 1))
        creator.CALLS["answers"] = creator.REQUEST_LIMIT - 1
        with tempfile.TemporaryDirectory() as tmp:
            data = creator.gemini_json("p", "k", "m", stage="judge", post=lambda *a: '{"ok": 1}',
                                       cache_dir=tmp, log=QUIET)
        self.assertEqual(data, {"ok": 1})

    def test_a_failed_attempt_is_counted_apart_from_the_replies(self):
        calls = []

        def post(prompt, key, model):
            calls.append(1)
            if len(calls) < 3:
                raise _Retriable("HTTP 503")
            return '{"ok": 2}'
        with tempfile.TemporaryDirectory() as tmp:
            data = creator.gemini_json("p", "k", "m", stage="judge", post=post,
                                       sleep=lambda s: None, cache_dir=tmp, log=QUIET)
        self.assertEqual(data, {"ok": 2})
        self.assertEqual(len(creator.FAILURES), 2)
        self.assertEqual(sum(creator.CALLS.values()), 1)


class RetryWaits(unittest.TestCase):
    def test_slow_failures_wait_10_30_60(self):
        self.assertEqual([creator._wait_for(i, slow=True) for i in range(3)], [10, 30, 60])

    def test_unusable_reply_waits_two_seconds(self):
        self.assertEqual(creator._wait_for(0, slow=False), creator.SHORT_WAIT)
        self.assertEqual(creator.SHORT_WAIT, 2)

    def test_three_retries_then_a_clean_stop(self):
        self.assertEqual(creator.MAX_RETRIES, 3)


class EveryKeptWordPassesAllChecks(unittest.TestCase):
    def cand(self, **over):
        c = {"topic": "sports", "answer": "FERRY", "clue": "Boat", "article_id": "a1",
             "source": "article", "kind": "word", "fact_quotes": ["q"], "judged": True,
             "solved": True, "opened": True}
        c.update(over)
        return c

    def arts(self):
        return {"a1": {"id": "a1", "headline": "h", "url": "u", "published_date": "2026-12-19"}}

    def test_a_word_that_passed_everything_is_kept_with_all_four_checks(self):
        accepted, dropped = creator.finalize([self.cand()], self.arts())
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["checks"],
                         {"code": True, "judge": True, "blind_solve": True, "open_book": True})

    def test_a_word_without_the_open_book_check_is_never_kept(self):
        accepted, dropped = creator.finalize([self.cand(opened=False)], self.arts())
        self.assertEqual(accepted, [])
        self.assertIn("not checked", dropped[0]["reason"])

    def test_a_word_without_the_blind_solve_is_never_kept(self):
        accepted, dropped = creator.finalize([self.cand(solved=False)], self.arts())
        self.assertEqual(accepted, [])

    def test_a_word_with_a_problem_is_never_kept(self):
        accepted, dropped = creator.finalize([self.cand(problem="bad")], self.arts())
        self.assertEqual(accepted, [])


class HeadlinePreference(unittest.TestCase):
    def test_the_word_prompt_prefers_clear_headline_events_and_names(self):
        text = creator.ANSWER_RULES
        self.assertIn("prefer articles whose headline reports one clear event", text)
        self.assertIn("names a person, team, place, company or title", text)
        self.assertIn("Avoid reviews, opinion pieces, quizzes, lists and feature stories", text)
        self.assertIn("prefer that name as the answer over a common word", text)
        self.assertIn("If there are not enough clear headlines, use the others", text)


class PerTypeMinimums(unittest.TestCase):
    def test_five_headline_and_four_article_only(self):
        self.assertEqual(creator.MIN_PER_TYPE, {"headline": 5, "article_only": 4})

    def test_a_topic_with_four_headline_words_is_still_short(self):
        accepted = [{"answer": "WORD", "topic": "sports", "source": "headline"}] * 4
        with mock.patch.object(creator, "type_counts",
                               return_value={"headline": 4, "article_only": 4}):
            self.assertEqual(creator.short_types(accepted, []), ["headline"])

    def test_four_article_only_is_enough_when_headline_is_met(self):
        with mock.patch.object(creator, "type_counts",
                               return_value={"headline": 5, "article_only": 4}):
            self.assertEqual(creator.short_types([], []), [])


class OpenBookPrompt(unittest.TestCase):
    def item(self, answer, clue, source, article_id="a1"):
        return {"answer": answer, "clue": clue, "source": source, "article_id": article_id,
                "topic": "sports"}

    def arts(self):
        return {"a1": {"id": "a1", "headline": "Ferry crew cheer", "body_text": "The ferry sailed."}}

    def test_the_answer_is_never_in_the_prompt(self):
        items = [self.item("FERRY", "Boat on the water", "article")]
        prompt = creator.openbook_prompt(items, self.arts(), None)
        self.assertNotIn("ANSWER", prompt)
        self.assertIn("LETTERS: 5", prompt)
        self.assertNotIn("FERRY", prompt.replace("FERRY sailed", ""))

    def test_a_headline_clue_gets_all_the_headlines_of_the_day(self):
        items = [self.item("FERRY", "Boat", "headline")]
        prompt = creator.openbook_prompt(items, self.arts(), ["Ferry crew cheer", "Rain again"])
        self.assertIn("HEADLINES OF THE DAY", prompt)
        self.assertIn("- Ferry crew cheer", prompt)
        self.assertIn("- Rain again", prompt)

    def test_an_article_clue_gets_its_own_article(self):
        items = [self.item("FERRY", "Boat", "article")]
        prompt = creator.openbook_prompt(items, self.arts(), None)
        self.assertIn("The ferry sailed.", prompt)
        self.assertNotIn("HEADLINES OF THE DAY", prompt)

    def test_a_right_answer_passes_and_a_wrong_one_fails_with_a_reason(self):
        items = [self.item("FERRY", "Boat", "article"), self.item("TRAIN", "Goes on rails", "article")]

        def ask(prompt, stage=""):
            return {"results": [{"i": 0, "answer": "ferry"}, {"i": 1, "answer": "TRAM"}]}
        reasons = creator.openbook_reasons(items, self.arts(), ask)
        self.assertNotIn(0, reasons)
        self.assertIn("open-book solve", reasons[1])

    def test_a_missing_answer_fails(self):
        items = [self.item("FERRY", "Boat", "article")]
        reasons = creator.openbook_reasons(items, self.arts(), lambda p, s="": {"results": []})
        self.assertIn(0, reasons)

    def test_a_failed_open_book_clue_gets_one_rewrite_then_is_dropped(self):
        arts = self.arts()
        items = [dict(self.item("FERRY", "Boat on the water", "article"), fact_quotes=["The ferry sailed."])]
        calls = {"openbook": 0, "rewrite": 0}

        def ask(prompt, stage="", topic=""):
            if "Using only the NEWS" in prompt:
                calls["openbook"] += 1
                return {"results": [{"i": 0, "answer": "NOPE"}]}
            if "Then decide the verdict" in prompt:
                return {"results": [{"i": 0, "verdict": "ok", "quote": ""}]}
            if "List every answer" in prompt:
                return {"results": [{"i": 0, "answers": []}]}
            if "Rewrite the clue" in prompt:
                calls["rewrite"] += 1
                return {"results": [{"i": 0, "clue": "Still a boat", "fact_quotes": ["The ferry sailed."]}]}
            raise AssertionError("unexpected prompt")
        creator.review(items, arts, ask)
        self.assertIn("open-book", items[0]["problem"])
        creator.repair(items, arts, ask)
        self.assertEqual(calls["rewrite"], 1)
        self.assertEqual(calls["openbook"], 2)          # once before the rewrite, once after
        accepted, dropped = creator.finalize(items, arts)
        self.assertEqual(accepted, [])
        self.assertEqual(dropped[0]["stage"], "openbook")


class TipRetry(unittest.TestCase):
    """One better tip after a rejection (code or rule check), with the reason; then none."""

    def round_dir(self, tmp):
        make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": "CATS"}]),
                         play("entertainment_fan", [{"word": "2A", "guess": "CATS"}])])
        save_new_memory(tmp)

    def test_a_tip_rejected_by_the_rule_check_gets_one_retry_and_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.round_dir(tmp)
            fake = FakeLearnGemini(tips=["Give the event and the date in the clue",
                                         "Name the place the event happened in"],
                                   reject_texts=["Give the event and the date in the clue"])
            entry = learn.learn_round(tmp, 1, DATE, fake)
        self.assertEqual(entry["tip_retries"][0]["result"], "saved")
        self.assertEqual(entry["tip_retries"][0]["first_tip"], "Give the event and the date in the clue")
        self.assertEqual(entry["tip_retries"][0]["second_tip"], "Name the place the event happened in")
        self.assertEqual([t["text"] for t in entry["tips_added"]],
                         ["Name the place the event happened in"])

    def test_the_retry_prompt_gives_the_rejected_tip_and_the_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.round_dir(tmp)
            fake = FakeLearnGemini(tips=["Use simple dictionary meanings", "Name the place in the clue"])
            learn.learn_round(tmp, 1, DATE, fake)
        retry = [p for s, p in fake.calls if s == "learn-tip-retry"]
        self.assertEqual(len(retry), 1)
        self.assertIn("REJECTED TIP: Use simple dictionary meanings", retry[0])
        self.assertIn("REASON FOR REJECTION: tip pushes towards dictionary clues", retry[0])

    def test_a_tip_rejected_twice_is_not_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.round_dir(tmp)
            bad = "Give the event and the date in the clue"
            fake = FakeLearnGemini(tips=[bad, bad], reject_texts=[bad])
            entry = learn.learn_round(tmp, 1, DATE, fake)
            mem = learn.read_memory(os.path.join(tmp, "memory.json"))
        self.assertEqual(entry["tip_retries"][0]["result"], "no tip saved")
        self.assertEqual(entry["tips_added"], [])
        self.assertEqual(mem["tips"]["entertainment"], [])

    def test_every_rejection_and_retry_is_logged_with_reason_and_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.round_dir(tmp)
            fake = FakeLearnGemini(tips=["Use simple dictionary meanings", "Name the place in the clue"])
            entry = learn.learn_round(tmp, 1, DATE, fake)
        first = entry["tip_retries"][0]
        for key in ("from_word", "first_tip", "first_reason", "second_tip", "second_reason", "result"):
            self.assertIn(key, first)
        self.assertEqual(first["first_reason"], "tip pushes towards dictionary clues")
        self.assertEqual(first["result"], "saved")

    def test_the_tip_prompts_ask_for_one_specific_thing_to_do_or_avoid(self):
        self.assertIn("one specific thing to do or avoid when", learn.TIP_PROMPT)
        self.assertIn("one specific thing to do or avoid when", learn.TIP_RETRY_PROMPT)


if __name__ == "__main__":
    unittest.main()
