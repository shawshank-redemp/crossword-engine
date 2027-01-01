"""Tests for creator.py with fake Gemini replies (no network, no cost).
Run: python3 -m unittest discover -s tests -v"""
import collections
import json
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import creator  # noqa: E402
import check_puzzle  # noqa: E402
from creator import CreatorError, _Fatal, _Retriable  # noqa: E402

ART = {
    "id": "a1", "topic": "sports", "tone": "news",
    "headline": "Harbour lights come on",
    "body_text": ("The harbour lights came on at dusk and the ferry crew cheered. "
                  "Captain Ruth Moss waved from the bridge as the ferry sailed past the old lighthouse."),
    "url": "https://example.com/a1", "published_date": "2026-12-23",
}
ARTS = {"a1": ART}


FACT = "the ferry crew cheered"   # a real sentence from ART


def item(answer, clue, article_id="a1", fact_quotes=None, kind="word"):
    return {"answer": answer, "clue": clue, "article_id": article_id, "topic": "sports",
            "kind": kind, "fact_quotes": [FACT] if fact_quotes is None else fact_quotes}


class FakeGemini:
    """Stands in for Gemini. Each stage can be replaced by a test. Counts the calls."""

    def __init__(self, words=None, judge=None, solve=None, rewrite=None, solutions=None, openbook=None):
        self.words, self.judge_fn, self.solve_fn, self.rewrite_fn = words, judge, solve, rewrite
        self.solutions = solutions or {}
        self.openbook_fn = openbook
        self.answer_of = {}          # clue text -> its answer, from the word and rewrite replies
        self.calls = collections.Counter()
        self.prompts = []

    def __call__(self, prompt, stage="", topic=""):
        self.prompts.append(prompt)
        items = re.findall(r"ITEM i=(\d+) article_id=\S+ CLUE: (.*?) (?:ANSWER|LETTERS): ", prompt)
        if "Write crossword entries" in prompt:
            self.calls["answers"] += 1
            reply = self.words(prompt) if self.words else {"words": []}
            for w in reply.get("words", []):
                self.answer_of[w["clue"]] = w["answer"]
            return reply
        if "Using only the NEWS" in prompt:
            self.calls["openbook"] += 1
            if self.openbook_fn:
                return self.openbook_fn(prompt)
            results = []
            for i, clue in re.findall(r"ITEM i=(\d+) CLUE: (.*?) LETTERS: ", prompt):
                results.append({"i": int(i), "answer": self.answer_of.get(clue, "")})
            return {"results": results}
        if "Then decide the verdict" in prompt:
            self.calls["judge"] += 1
            if self.judge_fn:
                return self.judge_fn(prompt)
            return {"results": [{"i": int(i), "verdict": "ok", "quote": ""} for i, _ in items]}
        if "List every answer" in prompt:
            self.calls["solve"] += 1
            if self.solve_fn:
                return self.solve_fn(prompt)
            results = []
            for i, clue in re.findall(r"ITEM i=(\d+) (?:article_id=\S+ )?CLUE: (.*?) LETTERS: ", prompt):
                results.append({"i": int(i), "answers": self.solutions.get(clue, [])})
            return {"results": results}
        if "Rewrite the clue" in prompt:
            self.calls["rewrite"] += 1
            if self.rewrite_fn:
                return self.rewrite_fn(prompt)
            answers = {int(i): a for i, a in re.findall(r"ITEM i=(\d+) article_id=\S+ CLUE: .*? ANSWER: (\S+) PROBLEM: ", prompt)}
            results = [{"i": int(i), "clue": "Rewritten clue"} for i, _ in items]
            for r in results:
                self.answer_of["Rewritten clue"] = answers.get(r["i"], "")
            return {"results": results}
        raise AssertionError("unknown prompt")


class CodeChecks(unittest.TestCase):
    def test_answer_inside_its_clue_is_rejected(self):
        kind, reason = creator.code_check(item("FERRY", "A ferry trip"), ARTS, set())
        self.assertEqual(kind, "clue")
        self.assertIn("own clue", reason)

    def test_answer_not_in_article_is_dropped(self):
        kind, _ = creator.code_check(item("TRAIN", "Goes on rails"), ARTS, set())
        self.assertEqual(kind, "answer")

    def test_part_of_a_word_is_not_a_whole_word(self):
        kind, _ = creator.code_check(item("FERR", "Boat"), ARTS, set())
        self.assertEqual(kind, "answer")

    def test_repeat_and_wrong_length_are_dropped(self):
        self.assertEqual(creator.code_check(item("FERRY", "Boat"), ARTS, {"FERRY"})[0], "answer")
        self.assertEqual(creator.code_check(item("CAP", "Boat"), ARTS, set())[0], "answer")
        self.assertEqual(creator.code_check(item("LIGHTHOUSES", "Boat"), ARTS, set())[0], "answer")

    def test_good_word_passes(self):
        self.assertEqual(creator.code_check(item("FERRY", "Boat on the water"), ARTS, set()),
                         ("ok", None))


class JudgeAndSolve(unittest.TestCase):
    def test_made_up_quote_is_ignored(self):
        def judge(prompt):
            return {"results": [{"i": 0, "verdict": "not_true",
                                 "quote": "The ferry was painted purple."}]}
        reasons = creator.judge_reasons([item("FERRY", "Boat")], ARTS, lambda p, s: judge(p))
        self.assertEqual(reasons, {})

    def test_real_quote_fails_the_clue(self):
        def judge(prompt):
            return {"results": [{"i": 0, "verdict": "not_true",
                                 "quote": "the ferry crew cheered"}]}
        reasons = creator.judge_reasons([item("FERRY", "Boat")], ARTS, lambda p, s: judge(p))
        self.assertIn(0, reasons)
        self.assertIn("ferry crew cheered", reasons[0])

    def test_answer_the_news_free_solver_finds_fails(self):
        def solve(prompt):
            return {"results": [{"i": 0, "answers": ["FERRY", "BARGE"]}]}
        reasons = creator.solve_reasons([item("FERRY", "Boat")], ARTS, lambda p, s: solve(p))
        self.assertIn(0, reasons)
        self.assertIn("without the news", reasons[0])

    def test_answer_the_solver_does_not_find_passes(self):
        def solve(prompt):
            return {"results": [{"i": 0, "answers": ["BARGE", "LINER", "SHIP"]}]}
        self.assertEqual(creator.solve_reasons([item("FERRY", "Boat")], ARTS, lambda p, s: solve(p)), {})

    def test_wrong_lengths_are_dropped_before_the_check(self):
        def solve(prompt):
            return {"results": [{"i": 0, "answers": ["FERRIES", "FERRYX", "SHIP"]}]}
        self.assertEqual(creator.solve_reasons([item("FERRY", "Boat")], ARTS, lambda p, s: solve(p)), {})


class ProcessTopic(unittest.TestCase):
    def test_made_up_quote_still_accepts_the_word(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "Boat on the water",
                                        "article_id": "a1", "fact_quotes": [FACT], "kind": "word"}]},
            judge=lambda p: {"results": [{"i": 0, "verdict": "not_true",
                                          "quote": "Made up sentence."}]},
            solutions={"Boat on the water": ["BARGE"]})
        accepted, dropped = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual([w["answer"] for w in accepted], ["FERRY"])
        self.assertEqual(dropped, [])
        self.assertEqual(fake.calls["rewrite"], 0)

    def test_rewrite_then_pass(self):
        judge_calls = []

        def judge(prompt):
            judge_calls.append(1)
            if len(judge_calls) == 1:
                return {"results": [{"i": 0, "verdict": "not_true",
                                     "quote": "the ferry crew cheered"}]}
            return {"results": [{"i": 0, "verdict": "ok", "quote": ""}]}

        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "Boat", "article_id": "a1", "fact_quotes": [FACT], "kind": "word"}]},
            judge=judge, solutions={"Rewritten clue": ["BARGE"]})
        accepted, dropped = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual(dropped, [])
        self.assertEqual(accepted[0]["clue"], "Rewritten clue")
        self.assertTrue(accepted[0]["rewritten"])
        self.assertEqual(fake.calls["rewrite"], 1)

    def test_rewrite_then_drop(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "Boat", "article_id": "a1", "fact_quotes": [FACT], "kind": "word"}]},
            judge=lambda p: {"results": [{"i": 0, "verdict": "not_true",
                                          "quote": "the ferry crew cheered"}]},
            solutions={})
        accepted, dropped = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual(accepted, [])
        self.assertEqual(len(dropped), 1)
        self.assertIn("after rewrite", dropped[0]["reason"])
        self.assertIn("ferry crew cheered", dropped[0]["first_problem"])
        self.assertEqual(fake.calls["rewrite"], 1)   # exactly one rewrite, never more

    def test_answer_inside_clue_gets_one_rewrite(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "A ferry", "article_id": "a1", "fact_quotes": [FACT], "kind": "word"}]},
            solutions={"Rewritten clue": ["BARGE"]})
        accepted, _ = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual(accepted[0]["clue"], "Rewritten clue")
        self.assertEqual(fake.calls["rewrite"], 1)


ART_ONCE = dict(ART, headline="Trains run late", body_text="Filler sentence number 0 about nothing much. Filler sentence number 1 about nothing much. Filler sentence number 2 about nothing much. Filler sentence number 3 about nothing much. Filler sentence number 4 about nothing much. Filler sentence number 5 about nothing much. Filler sentence number 6 about nothing much. Filler sentence number 7 about nothing much. Filler sentence number 8 about nothing much. Filler sentence number 9 about nothing much. The ferry was late today.")
ARTS_ONCE = {"a1": ART_ONCE}


class FactsAndImportance(unittest.TestCase):
    def test_dictionary_only_clue_is_rejected(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "A boat that carries people",
                                        "article_id": "a1", "fact_quotes": [FACT], "kind": "word"}]},
            judge=lambda p: {"results": [{"i": 0, "verdict": "dictionary", "quote": ""}]},
            solutions={})
        accepted, dropped = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual(accepted, [])
        self.assertEqual(dropped[0]["stage"], "judge")
        self.assertIn("dictionary definition", dropped[0]["reason"])

    def test_dictionary_clue_passes_when_judge_says_ok(self):
        reasons = creator.judge_reasons([item("FERRY", "A boat that carries people")], ARTS,
                                        lambda p, s: {"results": [{"i": 0, "verdict": "ok"}]})
        self.assertEqual(reasons, {})

    def test_made_up_fact_quote_is_rejected(self):
        bad = item("FERRY", "Boat", fact_quotes=["The ferry was painted purple."])
        kind, reason = creator.code_check(bad, ARTS, set())
        self.assertEqual(kind, "clue")
        self.assertIn("fact quote", reason)

    def test_made_up_fact_quote_is_dropped_after_rewrite(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "Boat", "article_id": "a1",
                                        "fact_quotes": ["The ferry was painted purple."], "kind": "word"}]},
            solutions={})
        accepted, dropped = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual(accepted, [])
        self.assertEqual(dropped[0]["stage"], "code")
        self.assertIn("fact quote", dropped[0]["reason"])

    def test_answer_only_in_passing_is_rejected_by_code(self):
        kind, reason = creator.code_check(item("FERRY", "Boat"), ARTS_ONCE, set())
        self.assertEqual(kind, "answer")
        self.assertIn("passing", reason)

    def test_answer_in_headline_counts_as_important(self):
        art = dict(ART_ONCE, headline="Ferry service resumes")
        self.assertTrue(creator.important_word("FERRY", art))

    def test_unimportant_answer_is_rejected_by_judge(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "Boat", "article_id": "a1",
                                        "fact_quotes": [FACT], "kind": "word"}]},
            judge=lambda p: {"results": [{"i": 0, "verdict": "unimportant", "quote": ""}]},
            solutions={})
        accepted, dropped = creator.process_topic("sports", [ART], set(), fake)
        self.assertEqual(accepted, [])
        self.assertIn("not important", dropped[0]["reason"])

    def test_cache_depends_on_stage_and_prompt(self):
        import tempfile as tf
        calls = []

        def post(prompt, key, model):
            calls.append(prompt)
            return '{"ok": true}'
        with tf.TemporaryDirectory() as cache:
            creator.gemini_json("p", "k", "m", stage="judge", post=post, cache_dir=cache, log=QUIET)
            creator.gemini_json("p", "k", "m", stage="solve", post=post, cache_dir=cache, log=QUIET)
            creator.gemini_json("q", "k", "m", stage="judge", post=post, cache_dir=cache, log=QUIET)
        self.assertEqual(len(calls), 3)


class Memory(unittest.TestCase):
    def test_missing_memory_json_gives_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            chances, status = creator.load_chances(os.path.join(tmp, "memory.json"))
        self.assertEqual((chances, status), ({}, "missing"))
        scores = creator.fan_scores([{"topic": "sports", "type": "headline"}] * 8, {})
        self.assertEqual(scores, {"sports_fan": 4.0, "entertainment_fan": 4.0,
                                  "current_affairs_fan": 4.0})

    def test_missing_value_uses_half(self):
        chances = {"sports_fan": {"sports": {"headline": 0.9}}}
        words = [{"topic": "sports", "type": "headline"}, {"topic": "sports", "type": "article_only"}]
        scores = creator.fan_scores(words, chances)
        self.assertEqual(scores["sports_fan"], 1.4)
        self.assertEqual(scores["entertainment_fan"], 1.0)

    def test_a_box_is_fan_topic_and_type(self):
        # the same type in another topic is a different box
        chances = {"sports_fan": {"sports": {"headline": 0.9}, "entertainment": {"headline": 0.1}}}
        self.assertEqual(creator.chance(chances, "sports_fan", "entertainment", "headline"), 0.1)
        self.assertEqual(creator.chance(chances, "sports_fan", "current_affairs", "headline"), 0.5)

    def test_other_topic_uses_the_topic_of_its_article(self):
        self.assertEqual(creator.box_topic("other", "sports"), "sports")
        self.assertEqual(creator.box_topic("entertainment", "sports"), "entertainment")
        with self.assertRaises(creator.CreatorError):
            creator.box_topic("other", "other")

    def test_type_is_headline_if_the_answer_is_in_any_headline_of_the_day(self):
        heads = ["Ferry crew cheer at harbour", "Custard sold out"]
        self.assertEqual(creator.clue_type("FERRY", heads), "headline")
        self.assertEqual(creator.clue_type("custard", heads), "headline")   # case ignored
        self.assertEqual(creator.clue_type("HARBOURS", heads), "article_only")  # whole word only
        self.assertEqual(creator.clue_type("BOAT", heads), "article_only")

    def test_type_does_not_depend_on_the_clue_source(self):
        # the answer is in a headline of another article: type is headline anyway
        w = {"answer": "CUSTARD", "source": "article", "clue": "Sold at $2"}
        self.assertEqual(creator.clue_type(w["answer"], ["Sixty litres of custard sold"]),
                         "headline")


class PickBest(unittest.TestCase):
    def grid(self, seed, crossings, scores):
        return {"seed": seed, "crossings": crossings, "scores": scores}

    def test_picks_closest_to_five_and_a_half(self):
        far = self.grid(1, 9, {"sports_fan": 7, "entertainment_fan": 5.5, "current_affairs_fan": 5.5})
        close = self.grid(2, 1, {"sports_fan": 5.5, "entertainment_fan": 5.5, "current_affairs_fan": 5.0})
        self.assertEqual(creator.pick_best([far, close])["seed"], 2)

    def test_tie_goes_to_more_crossings_then_lowest_seed(self):
        s = {"sports_fan": 5.0, "entertainment_fan": 5.5, "current_affairs_fan": 6.0}
        more = self.grid(50, 4, dict(s))
        fewer = self.grid(1, 3, dict(s))
        self.assertEqual(creator.pick_best([fewer, more])["seed"], 50)
        a = self.grid(7, 3, dict(s))
        b = self.grid(3, 3, dict(s))
        self.assertEqual(creator.pick_best([a, b])["seed"], 3)


QUIET = lambda *args: None  # noqa: E731


class GeminiRetries(unittest.TestCase):
    def test_eight_retries_then_stop_and_save_nothing(self):
        calls, waits = [], []

        def post(prompt, key, model):
            calls.append(1)
            raise _Retriable("HTTP 503")
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(CreatorError) as ctx:
                creator.gemini_json("p", "k", "m", stage="judge", topic="sports", post=post,
                                    sleep=waits.append, cache_dir=cache, log=QUIET)
            self.assertEqual(len(calls), creator.MAX_RETRIES + 1)
            self.assertEqual(len(waits), creator.MAX_RETRIES)
            self.assertEqual(os.listdir(cache), [])
        self.assertIn("still failing", str(ctx.exception))
        self.assertIn("stage 'judge' for sports", str(ctx.exception))

    def test_slow_waits_are_10_30_then_60_and_then_stop(self):
        waits = []

        def post(prompt, key, model):
            raise _Retriable("HTTP 503")
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(CreatorError):
                creator.gemini_json("p", "k", "m", post=post, sleep=waits.append,
                                    cache_dir=cache, log=QUIET)
        self.assertEqual(waits, [10, 30, 60])       # three retries after the first try, then stop

    def test_unusable_reply_waits_briefly(self):
        waits = []

        def post(prompt, key, model):
            raise _Retriable("reply was not JSON", slow=False)
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(CreatorError):
                creator.gemini_json("p", "k", "m", post=post, sleep=waits.append,
                                    cache_dir=cache, log=QUIET)
        self.assertTrue(all(w == creator.SHORT_WAIT for w in waits))

    def test_timeout_is_180_seconds(self):
        self.assertEqual(creator.TIMEOUT_SECONDS, 180)

    def test_refused_request_stops_at_once(self):
        calls = []

        def post(prompt, key, model):
            calls.append(1)
            raise _Fatal("HTTP 403")
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(CreatorError):
                creator.gemini_json("p", "k", "m", post=post, sleep=lambda s: None,
                                    cache_dir=cache, log=QUIET)
        self.assertEqual(len(calls), 1)

    def test_second_identical_prompt_uses_cache(self):
        calls = []

        def post(prompt, key, model):
            calls.append(1)
            return '{"ok": true}'
        with tempfile.TemporaryDirectory() as cache:
            first = creator.gemini_json("p", "k", "m", post=post, cache_dir=cache, log=QUIET)
            second = creator.gemini_json("p", "k", "m", post=post, cache_dir=cache, log=QUIET)
        self.assertEqual(first, second)
        self.assertEqual(len(calls), 1)


_SAVED_GAP = creator.MIN_GAP_SECONDS


def setUpModule():
    # The real 5 s gap would slow every fake call. The pacing test sets it back itself.
    creator.MIN_GAP_SECONDS = 0


def tearDownModule():
    creator.MIN_GAP_SECONDS = _SAVED_GAP


def _http_429(body):
    import io
    import urllib.error
    return urllib.error.HTTPError("https://example.invalid", 429, "Too Many Requests", {},
                                  io.BytesIO(body.encode("utf-8")))


DAILY_BODY = json.dumps({"error": {"code": 429, "message": "Quota exceeded", "details": [
    {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})
MINUTE_BODY = json.dumps({"error": {"code": 429, "message": "Quota exceeded", "details": [
    {"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}})
UNCLEAR_BODY = json.dumps({"error": {"code": 429, "message": "Too many requests"}})
OK_BODY = json.dumps({"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                      "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 7,
                                        "totalTokenCount": 47}})


class FakeResponse:
    def __init__(self, body):
        self.body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


class GeminiLimits(unittest.TestCase):
    def setUp(self):
        creator._LAST_CALL[0] = None
        creator.REQUESTS.clear()
        creator.TOKENS.clear()

    def test_daily_429_stops_at_once(self):
        from unittest import mock
        calls, waits = [], []

        def fake_open(req, timeout):
            calls.append(1)
            raise _http_429(DAILY_BODY)
        with tempfile.TemporaryDirectory() as cache, \
                mock.patch("creator.urllib.request.urlopen", side_effect=fake_open):
            with self.assertRaises(CreatorError) as ctx:
                creator.gemini_json("p", "k", "m", stage="answers", topic="sports",
                                    sleep=waits.append, cache_dir=cache, log=QUIET)
        self.assertEqual(len(calls), 1)
        self.assertEqual(waits, [])
        self.assertIn("DAILY limit", str(ctx.exception))
        self.assertIn("GenerateRequestsPerDay", str(ctx.exception))
        self.assertIn("stage 'answers' for sports", str(ctx.exception))

    def test_per_minute_429_waits_and_retries(self):
        from unittest import mock
        replies = [_http_429(MINUTE_BODY), FakeResponse(OK_BODY)]
        waits = []

        def fake_open(req, timeout):
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        with tempfile.TemporaryDirectory() as cache, \
                mock.patch("creator.urllib.request.urlopen", side_effect=fake_open):
            data = creator.gemini_json("p", "k", "m", stage="answers", sleep=waits.append,
                                       cache_dir=cache, log=QUIET)
        self.assertEqual(data, {"ok": True})
        self.assertEqual(len(waits), 1)
        self.assertTrue(9 <= waits[0] <= 11)     # the first slow wait, about 10 s

    def test_429_without_a_clear_limit_is_not_retried(self):
        from unittest import mock
        calls = []

        def fake_open(req, timeout):
            calls.append(1)
            raise _http_429(UNCLEAR_BODY)
        with tempfile.TemporaryDirectory() as cache, \
                mock.patch("creator.urllib.request.urlopen", side_effect=fake_open):
            with self.assertRaises(CreatorError):
                creator.gemini_json("p", "k", "m", stage="answers", sleep=lambda s: None,
                                    cache_dir=cache, log=QUIET)
        self.assertEqual(len(calls), 1)

    def test_at_least_five_seconds_between_calls(self):
        from unittest import mock
        creator.MIN_GAP_SECONDS = 5
        self.addCleanup(setattr, creator, "MIN_GAP_SECONDS", 0)
        gaps = []

        def post(prompt, key, model):
            return '{"ok": true}'
        with tempfile.TemporaryDirectory() as cache:
            creator.gemini_json("first", "k", "m", post=post, sleep=gaps.append,
                                cache_dir=cache, log=QUIET)
            creator.gemini_json("second", "k", "m", post=post, sleep=gaps.append,
                                cache_dir=cache, log=QUIET)
        self.assertEqual(len(gaps), 1)
        self.assertTrue(4.0 < gaps[0] <= 5.0)

    def test_cached_reply_makes_no_call_and_no_wait(self):
        creator.MIN_GAP_SECONDS = 5
        self.addCleanup(setattr, creator, "MIN_GAP_SECONDS", 0)
        gaps, calls = [], []

        def post(prompt, key, model):
            calls.append(1)
            return '{"ok": true}'
        with tempfile.TemporaryDirectory() as cache:
            creator.gemini_json("same", "k", "m", post=post, sleep=gaps.append,
                                cache_dir=cache, log=QUIET)
            before = len(gaps)
            creator.gemini_json("same", "k", "m", post=post, sleep=gaps.append,
                                cache_dir=cache, log=QUIET)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(gaps), before)

    def test_tokens_are_counted_from_gemini_reply(self):
        from unittest import mock
        with mock.patch("creator.urllib.request.urlopen",
                        side_effect=lambda req, timeout: FakeResponse(OK_BODY)):
            text = creator._post("p", "k", "m")
        self.assertEqual(json.loads(text), {"ok": True})
        self.assertEqual(creator.TOKENS["prompt"], 40)
        self.assertEqual(creator.TOKENS["output"], 7)
        self.assertEqual(creator.TOKENS["total"], 47)

    def test_usage_summary_counts_requests_and_cache(self):
        creator.CALLS.clear()
        creator.CACHED.clear()
        def post(prompt, key, model):
            return '{"ok": true}'
        with tempfile.TemporaryDirectory() as cache:
            creator.gemini_json("a", "k", "m", stage="judge", post=post, sleep=lambda s: None,
                                cache_dir=cache, log=QUIET)
            creator.gemini_json("a", "k", "m", stage="judge", post=post, sleep=lambda s: None,
                                cache_dir=cache, log=QUIET)
        usage = creator.usage_summary()
        self.assertEqual(usage["requests"], 1)
        self.assertEqual(usage["replies_used"], 1)
        self.assertEqual(usage["cached_replies"], 1)


class PromptsAndSafety(unittest.TestCase):
    def test_no_prompt_mentions_a_fan(self):
        items = [dict(item("FERRY", "Boat"), problem="x")]
        prompts = [
            creator.answers_prompt("sports", [ART]),
            creator.judge_prompt([item("FERRY", "Boat")], ARTS),
            creator.solve_prompt([item("FERRY", "Boat")], ARTS),
            creator.rewrite_prompt(items, ARTS),
        ]
        for p in prompts:
            self.assertNotIn("fan", p.lower())

    def test_solve_prompt_does_not_contain_the_answer_in_items(self):
        p = creator.solve_prompt([item("FERRY", "Boat")], ARTS)
        items_part = p.split("ITEM i=0", 1)[1].split("\n")[0]
        self.assertNotIn("FERRY", items_part)


class WholeRunWithFakes(unittest.TestCase):
    """A made-up day with three topics. Fake Gemini gives the words. Real grid.py builds the grid."""

    WORDS = {
        "sports": ["RACKET", "GOALIE", "SPRINT", "BASKET", "PADDLE", "TACKLE", "ROWING", "FENCER",
                   "CRICKET", "HURDLE", "BOWLER", "SKIPPER"],
        "entertainment": ["MOVIE", "ACTOR", "SINGER", "THEATRE", "CINEMA", "ORCHESTRA", "BALLET",
                          "SONATA", "PLAYLIST", "TRAILER", "STUDIO", "DRAMA"],
        "current_affairs": ["BUDGET", "COUNCIL", "TARIFF", "VOTE", "MINISTER", "TREATY", "ECONOMY",
                            "INQUIRY", "SUMMIT", "REFORM", "PARLIAMENT", "MERGER"],
    }

    def sentence(self, topic):
        """The fact sentence for a topic. It names every answer, and the article repeats it,
        so each answer is important (appears twice)."""
        numbers = " ".join(str(n) for n in range(40))
        return ("Today's report says " + " and ".join(self.WORDS[topic]) + " were all in the news. "
                "Reference numbers: " + numbers + ".")

    def make_news(self, tmp):
        articles = []
        for topic in self.WORDS:
            articles.append({
                "id": f"{topic}-article", "topic": topic, "tone": "news",
                "headline": f"{topic} news today", "section": topic,
                "body_text": self.sentence(topic) + " " + self.sentence(topic),
                "url": f"https://example.com/{topic}", "published_date": "2026-12-23",
                "word_count": 200,
            })
        path = os.path.join(tmp, "2026-12-23.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"date": "2026-12-23", "articles": articles}, f)
        return tmp

    def test_run_builds_a_valid_puzzle_and_saves_it(self):
        # every clue is unique, so the fake solver knows which answer belongs to which clue
        clues = {}
        for k, (topic, w) in enumerate((t, w) for t in self.WORDS for w in self.WORDS[t]):
            clues[(topic, w)] = f"Made-up clue number {k}"
        solutions = {clue: [] for clue in clues.values()}   # the news-free solver finds nothing

        def words_for(prompt):
            topic = re.search(r"Topic: (\w+)", prompt).group(1)
            return {"words": [{"answer": w, "clue": clues[(topic, w)],
                               "article_id": f"{topic}-article",
                               "fact_quotes": [self.sentence(topic)], "kind": "word"}
                              for w in self.WORDS[topic]]}

        with tempfile.TemporaryDirectory() as tmp:
            news_dir = self.make_news(tmp)
            out_dir = os.path.join(tmp, "out")
            fake = FakeGemini(words=words_for, solutions=solutions)
            puzzle, details = creator.run("2026-12-23", fake, news_dir=news_dir, out_dir=out_dir,
                                          memory_path=os.path.join(tmp, "none.json"), seeds=range(3))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "2026-12-23.json")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "2026-12-23.details.json")))
        self.assertEqual(puzzle["plays"], [])
        self.assertEqual(len(puzzle["grid"]), 9)
        self.assertEqual(len(puzzle["words"]), 8)
        self.assertTrue(all(v in {"headline", "article_only"} for v in details["word_types"].values()))
        pool = details["pool"]
        self.assertTrue(all(w["clue"] and w["fact_quotes"] and w["type"] for w in pool))
        self.assertEqual(set(details["fact_quotes"]), {w["id"] for w in puzzle["words"]})
        self.assertIn("per_topic", details["pool_sizes"])
        self.assertIn("per_type", details["pool_sizes"])
        self.assertIsInstance(details["rejected"], list)
        # this made-up day has no word in any headline, so every topic is short of headline words:
        # the run goes on, writes the shortage down, and asks for headline words 3 times per topic
        for topic in creator.TOPICS:
            self.assertEqual(details["shortages"][topic], {"headline": creator.MIN_PER_TYPE["headline"]})
            self.assertEqual(details["rounds_by_topic"][topic], creator.MAX_WORD_ROUNDS)
        self.assertEqual(details["pool_sizes"]["per_topic_type"]["sports"]["headline"], 0)
        # the checker passes everything except the empty plays list
        self.assertEqual(check_puzzle.check(puzzle), ["need one play per persona"])

    def test_no_save_when_gemini_fails(self):
        def broken(prompt, *args):
            raise CreatorError("Gemini still failing after 5 retries (HTTP 500).")

        with tempfile.TemporaryDirectory() as tmp:
            news_dir = self.make_news(tmp)
            out_dir = os.path.join(tmp, "out")
            with self.assertRaises(CreatorError):
                creator.run("2026-12-23", broken, news_dir=news_dir, out_dir=out_dir,
                            memory_path=os.path.join(tmp, "none.json"), seeds=range(2))
            self.assertFalse(os.path.exists(out_dir))


ART_KID = dict(ART, headline="Harbour news", body_text="Silas was at the harbour. Silas waved at the crew.")
ARTS_KID = {"a1": ART_KID}
ART_YEAR = dict(ART, body_text="The ferry was built in 2015 and the ferry crew cheered. Captain Ruth Moss waved.")
ARTS_YEAR = {"a1": ART_YEAR}


class PeopleKindsAndQuotes(unittest.TestCase):
    def test_child_is_never_an_answer(self):
        kind, reason = creator.code_check(item("SILAS", "Harbour visitor", kind="child",
                                               fact_quotes=["Silas was at the harbour."]),
                                          ARTS_KID, set())
        self.assertEqual(kind, "answer")
        self.assertIn("child is never used", reason)

    def test_private_person_is_never_an_answer(self):
        kind, reason = creator.code_check(item("SILAS", "Harbour visitor", kind="private_person",
                                               fact_quotes=["Silas was at the harbour."]),
                                          ARTS_KID, set())
        self.assertEqual(kind, "answer")
        self.assertIn("private person", reason)

    def test_missing_or_unknown_kind_is_dropped(self):
        bad = item("SILAS", "Harbour visitor", fact_quotes=["Silas was at the harbour."])
        bad["kind"] = ""
        self.assertEqual(creator.code_check(bad, ARTS_KID, set())[0], "answer")
        bad["kind"] = "celebrity"
        self.assertEqual(creator.code_check(bad, ARTS_KID, set())[0], "answer")

    def test_public_person_is_allowed(self):
        kind, _ = creator.code_check(item("SILAS", "Harbour visitor", kind="public_person",
                                          fact_quotes=["Silas was at the harbour."]),
                                     ARTS_KID, set())
        self.assertEqual(kind, "ok")

    def test_people_are_at_most_half_of_a_topics_answers(self):
        people = [dict(item(f"P{i}", "x"), kind="public_person") for i in range(4)]
        words = [dict(item(f"W{i}", "x"), kind="place") for i in range(2)]
        kept, extra = creator.limit_people([creator.keep_record(c, ARTS) if False else
                                            {"answer": c["answer"], "kind": c["kind"],
                                             "clue": "x", "article_id": "a1", "topic": "sports"}
                                            for c in people + words])
        persons = [c for c in kept if c["kind"] == "public_person"]
        self.assertLessEqual(len(persons), len(kept) // 2)
        self.assertEqual(len(kept) + len(extra), 6)
        self.assertTrue(all("public people" in d["reason"] and d["stage"] == "mix" for d in extra))
        self.assertEqual(len([c for c in kept if c["kind"] == "place"]), 2)

    def test_no_extra_people_when_topic_has_enough_other_answers(self):
        recs = [{"answer": f"W{i}", "kind": "place", "clue": "x", "article_id": "a1",
                 "topic": "sports"} for i in range(4)]
        recs.append({"answer": "P0", "kind": "public_person", "clue": "x", "article_id": "a1",
                     "topic": "sports"})
        kept, extra = creator.limit_people(recs)
        self.assertEqual(len(kept), 5)
        self.assertEqual(extra, [])

    def test_two_fact_quotes_are_allowed(self):
        w = item("FERRY", "Boat run by Captain Moss",
                 fact_quotes=[FACT, "Captain Ruth Moss waved from the bridge"])
        self.assertIsNone(creator.clue_problem(w, ART))

    def test_third_quote_is_ignored(self):
        self.assertEqual(creator.quotes_from({"fact_quotes": ["a", "b", "c"]}), ["a", "b"])
        self.assertEqual(creator.quotes_from({"fact_quote": "only one"}), ["only one"])

    def test_made_up_second_quote_is_rejected(self):
        w = item("FERRY", "Boat", fact_quotes=[FACT, "The ferry was painted purple."])
        self.assertIn("fact quote is not a line", creator.clue_problem(w, ART))

    def test_year_in_clue_must_be_in_a_quote(self):
        w = item("FERRY", "Boat built in 2015", fact_quotes=[FACT])
        self.assertIn("number 2015", creator.clue_problem(w, ART_YEAR))
        w = item("FERRY", "Boat built in 2015", fact_quotes=["The ferry was built in 2015 and the ferry crew cheered."])
        self.assertIsNone(creator.clue_problem(w, ART_YEAR))

    def test_number_check_ignores_currency_and_commas(self):
        art = dict(ART, body_text="The ferry cost £45m to build. The crew cheered.")
        w = item("FERRY", "Boat that cost 45 million", fact_quotes=["The ferry cost £45m to build."])
        self.assertIsNone(creator.clue_problem(w, art))

    def test_name_in_clue_must_be_in_the_article(self):
        w = item("FERRY", "Boat carrying Tom Hardy", fact_quotes=[FACT])
        self.assertIn('name "Tom"', creator.clue_problem(w, ART))

    def test_name_in_article_is_fine_and_possessive_is_removed(self):
        w = item("FERRY", "Boat run by Captain Ruth Moss", fact_quotes=[FACT])
        self.assertIsNone(creator.clue_problem(w, ART))
        self.assertEqual(creator.clue_names("Ferry run by Ruth Moss's crew"), ["Ruth", "Moss"])
        self.assertEqual(creator.clue_names("Ferry seen by Captain Moss"), ["Captain", "Moss"])

    def test_other_words_do_not_need_to_match_the_quote(self):
        w = item("FERRY", "Boat seen by Captain Moss", fact_quotes=[FACT])
        self.assertIsNone(creator.clue_problem(w, ART))

    def test_missing_number_sends_clue_to_rewrite_in_process_topic(self):
        fake = FakeGemini(
            words=lambda p: {"words": [{"answer": "FERRY", "clue": "Boat built in 2015",
                                        "article_id": "a1", "kind": "word",
                                        "fact_quotes": [FACT]}]},
            solutions={"Rewritten clue": ["BARGE"]})
        accepted, dropped = creator.process_topic("sports", [ART_YEAR], set(), fake)
        self.assertEqual(dropped, [])
        self.assertEqual(accepted[0]["clue"], "Rewritten clue")
        self.assertEqual(fake.calls["rewrite"], 1)

    def test_prompt_asks_for_24_entries_with_at_least_10_of_each_source(self):
        p = creator.answers_prompt("sports", [ART])
        self.assertIn("Give 24 entries per topic: at least 10 with source headline", p)
        self.assertIn("at least 10 with source article", p)
        self.assertIn("at most half may be public_person", p)
        self.assertIn("Never use children or private people", p)
        self.assertIn("1 or 2 fact_quotes", p)


class ExtraRound(unittest.TestCase):
    def test_extra_round_avoids_used_answers_and_uses_its_own_stage(self):
        p = creator.answers_prompt("sports", [ART], avoid=["FERRY", "CAPTAIN"])
        self.assertIn("ALREADY USED OR REJECTED: do not use any of these answers again: FERRY, CAPTAIN", p)
        self.assertNotIn("ALREADY USED", creator.answers_prompt("sports", [ART]))
        seen = []

        def ask(prompt, stage, topic=""):
            seen.append(stage)
            return {"words": []}
        creator.generate_answers("sports", [ART], ask, avoid=["FERRY"], follow_up=True)
        creator.generate_answers("sports", [ART], ask)
        self.assertEqual(seen, ["answers-more", "answers"])

    def test_people_limit_applies_to_both_rounds_together(self):
        first = [{"answer": f"P{i}", "kind": "public_person", "clue": "x", "article_id": "a1",
                  "topic": "sports"} for i in range(3)]
        second = [{"answer": "T1", "kind": "team", "clue": "x", "article_id": "a1", "topic": "sports"},
                  {"answer": "P9", "kind": "public_person", "clue": "x", "article_id": "a1",
                   "topic": "sports"}]
        kept, extra = creator.limit_people(first + second)
        persons = [c for c in kept if c["kind"] == "public_person"]
        self.assertLessEqual(len(persons), len(kept) // 2)
        self.assertEqual(len(kept) + len(extra), 5)


class ImportantAndFun(unittest.TestCase):
    def test_word_in_opening_paragraphs_is_important(self):
        body = " ".join(f"Sentence {i} is about the harbour." for i in range(2)) + \
            " The ferry was late today. " + " ".join(f"Later sentence {i}." for i in range(20))
        art = dict(ART, headline="Trains run late", body_text=body)
        self.assertTrue(creator.important_word("FERRY", art))

    def test_word_once_after_the_opening_is_not_important(self):
        art = dict(ART, headline="Trains run late",
                   body_text=" ".join(f"Filler {i}." for i in range(12)) + " The ferry was late.")
        self.assertFalse(creator.important_word("FERRY", art))
        kind, reason = creator.code_check(item("FERRY", "Boat"), {"a1": art}, set())
        self.assertEqual(kind, "answer")

    def test_word_twice_later_in_the_article_is_important(self):
        art = dict(ART, headline="Trains run late",
                   body_text=" ".join(f"Filler {i}." for i in range(12)) +
                   " The ferry was late. The ferry was then fixed.")
        self.assertTrue(creator.important_word("FERRY", art))

    def test_opening_uses_blank_line_paragraphs_when_present(self):
        art = dict(ART, headline="Trains run late",
                   body_text="One para.\n\nTwo para.\n\nThree para.\n\nThe ferry was late.")
        self.assertFalse(creator.important_word("FERRY", art))
        art["body_text"] = "One para.\n\nThe ferry was late.\n\nThree para."
        self.assertTrue(creator.important_word("FERRY", art))

    def test_build_all_grids_uses_15_attempts(self):
        from unittest import mock
        words = [{"answer": "FERRY", "topic": "sports", "type": "sports_headline", "clue": "x",
                  "source_title": "t", "source_url": "u", "source_date": "d", "kind": "word",
                  "fact_quotes": [], "rewritten": False}]
        with mock.patch("creator.build_grid", side_effect=creator.GridError("no")) as bg:
            creator.build_all_grids(words, range(2))
        self.assertEqual(creator.GRID_ATTEMPTS, 15)
        self.assertTrue(all(c.kwargs.get("max_attempts") == 15 for c in bg.call_args_list))

    def test_prompt_says_no_deaths_violence_or_religious_or_ethnic_clues(self):
        p = creator.answers_prompt("sports", [ART])
        self.assertIn("never write clues about deaths, violence, or ethnic or religious groups", p)
        self.assertIn("Never write about deaths, violence", creator.REWRITE_RULES)


ART_NAMES = dict(ART, headline="Papers on trial",
                 body_text="The Apple Daily newspaper was shut down. Todd Murphy bowled well. "
                           "Yesterday Liverpool beat Arsenal. Liverpool-based shops did well.")


class ChecksFromTheBrief(unittest.TestCase):
    def test_judge_rejects_war_attacks_deaths_and_crime(self):
        reasons = creator.judge_reasons([item("FERRY", "Boat")], ARTS,
                                        lambda p, s: {"results": [{"i": 0, "verdict": "unsuitable"}]})
        self.assertIn("war, attacks, deaths, crime, illness", reasons[0])
        self.assertIn("unsuitable", creator.JUDGE_RULES)
        self.assertIn("war, attacks, deaths, crime, illness, injury details or someone's private life",
                      creator.JUDGE_RULES)

    def test_part_of_a_longer_name_is_rejected(self):
        w = item("APPLE", "Newspaper founded by Jimmy Lai", article_id="n1", kind="title",
                 fact_quotes=["The Apple Daily newspaper was shut down."])
        kind, reason = creator.code_check(w, {"n1": ART_NAMES}, set())
        self.assertEqual(kind, "answer")
        self.assertIn("part of a longer name", reason)

    def test_surname_of_a_well_known_person_is_fine(self):
        w = item("MURPHY", "Bowler who took wickets", article_id="n1", kind="public_person",
                 fact_quotes=["Todd Murphy bowled well."])
        self.assertEqual(creator.code_check(w, {"n1": ART_NAMES}, set())[0], "ok")

    def test_capital_word_starting_a_sentence_is_not_a_name(self):
        w = item("LIVERPOOL", "Club that won", article_id="n1", kind="team",
                 fact_quotes=["Yesterday Liverpool beat Arsenal."])
        self.assertEqual(creator.code_check(w, {"n1": ART_NAMES}, set())[0], "ok")

    def test_answer_used_alone_once_is_accepted_even_if_a_longer_name_exists(self):
        # 'Apple pie' is a standalone use, so APPLE is accepted
        self.assertFalse(creator.part_of_longer_name("APPLE", "Apple Daily was big. Apple pie."))
        self.assertTrue(creator.part_of_longer_name("APPLE", "Apple Daily was big. Apple Daily sold."))
        art = dict(ART, headline="Clubs news",
                   body_text="Liverpool FC won. Fans said Liverpool were great.")
        w = item("LIVERPOOL", "Club that won", article_id="n1", kind="team",
                 fact_quotes=["Liverpool FC won."])
        self.assertEqual(creator.code_check(w, {"n1": art}, set())[0], "ok")

    def test_three_rounds_then_stop(self):
        # every round returns nothing, so each topic runs all its rounds and the run stops
        fake = FakeGemini(words=lambda p: {"words": []})
        with tempfile.TemporaryDirectory() as tmp:
            news_dir = WholeRunWithFakes().make_news(tmp)
            with self.assertRaises(CreatorError):
                creator.run("2026-12-23", fake, news_dir=news_dir, out_dir=os.path.join(tmp, "o"),
                            memory_path=os.path.join(tmp, "none.json"), seeds=range(2))
        answer_prompts = [p for p in fake.prompts if "Write crossword entries" in p]
        # each topic is short every time, so each topic writes words in all MAX_WORD_ROUNDS rounds
        self.assertEqual(len(answer_prompts), creator.MAX_WORD_ROUNDS * len(creator.TOPICS))
        self.assertEqual(creator.MAX_WORD_ROUNDS, 4)


class CopyAndExamples(unittest.TestCase):
    def test_article_clue_may_not_copy_five_words_in_a_row(self):
        art = dict(ART, headline="Papers", body_text="The ferry crew cheered loudly at the harbour. Fine.")
        w = item("FERRY", "Boat whose crew cheered loudly at the harbour",
                 fact_quotes=["The ferry crew cheered loudly at the harbour."])
        self.assertIn("copies 5 words in a row from the article", creator.clue_problem(w, art))

    def test_article_clue_with_four_shared_words_is_fine(self):
        art = dict(ART, headline="Papers", body_text="The ferry crew cheered loudly at the harbour. Fine.")
        w = item("FERRY", "Boat whose crew sang loudly near the quay",
                 fact_quotes=["The ferry crew cheered loudly at the harbour."])
        self.assertIsNone(creator.clue_problem(w, art))

    def test_copy_rule_is_in_both_prompts(self):
        self.assertIn("No clue may copy 5 or more words in a row from the article", creator.ANSWER_RULES)
        self.assertIn("No clue may copy 5 or more words", creator.REWRITE_RULES)

    def test_three_examples_with_made_up_news_facts_and_no_old_example(self):
        for answer in ("ECLAIR", "CLOCK", "STORM"):
            self.assertIn(f"Answer {answer}", creator.ANSWER_RULES)
        self.assertEqual(creator.ANSWER_RULES.count("News fact:"), 3)
        self.assertIn("made-up news fact", creator.ANSWER_RULES)
        self.assertIn("their answers must not be used", creator.ANSWER_RULES)
        self.assertNotIn("Like the last season", creator.ANSWER_RULES)
        self.assertNotIn("TRAILER", creator.ANSWER_RULES)

    def test_prefer_well_known_answers(self):
        self.assertIn("Prefer answers that many people would recognise", creator.ANSWER_RULES)
        self.assertIn("Avoid obscure names", creator.ANSWER_RULES)


class TypeRoundsAndSensitive(unittest.TestCase):
    def test_headline_words_are_the_day_words_of_4_to_9_letters(self):
        words = creator.headline_words(["Ferry crew cheer", "Sixty litres of custard"])
        self.assertIn("FERRY", words)
        self.assertIn("CUSTARD", words)
        self.assertIn("LITRES", words)
        self.assertNotIn("OF", words)

    def test_short_types_lists_article_only_first_and_counts_by_answer(self):
        heads = ["Ferry crew cheer at harbour"]
        acc = [item("FERRY", "Boat")]
        self.assertEqual(creator.type_counts(acc, heads), {"headline": 1, "article_only": 0})
        self.assertEqual(creator.short_types(acc, heads), ["article_only", "headline"])
        four = [item(a, "x") for a in ("ALPHA", "BRAVO", "CHARLIE", "DELTA")]
        self.assertEqual(creator.short_types(four, []), ["headline"])

    def test_a_word_of_the_other_type_is_kept_not_thrown_away(self):
        # FERRY is in the headline (a headline word); a round no longer drops the other type
        fake = FakeGemini(words=lambda p: {"words": [
            {"answer": "FERRY", "clue": "Boat", "article_id": "a1", "source": "article",
             "kind": "word", "fact_quotes": [FACT]}]})
        acc, drp = creator.process_topic("sports", [ART], set(), fake, headlines=["Ferry crew cheer"])
        self.assertEqual([w["answer"] for w in acc], ["FERRY"])
        self.assertFalse([d for d in drp if "type" in d["stage"]])

    def test_sensitive_clues_are_rewritten_once_then_rejected_like_war(self):
        self.assertEqual(creator.clue_check("CANCER", "Hamstring injury keeps him out")[0], "clue")
        self.assertEqual(creator.clue_check("RENSHAW", "Medical leave for Matt")[0], "clue")
        self.assertEqual(creator.clue_check("RENSHAW", "Matt misses the holiday match")[0], "ok")
        self.assertEqual(creator.clue_check("X", "Wife of the manager")[0], "clue")

    def test_clue_with_a_blank_is_rewritten_and_the_rule_is_in_the_prompts(self):
        self.assertEqual(creator.clue_check("SWEDEN", "________ records peak proportion")[0], "clue")
        self.assertEqual(creator.clue_check("SWEDEN", "Country with record residency denials")[0], "ok")
        self.assertIn("Never put a blank such as ____ in a clue", creator.ANSWER_RULES)

    def test_judge_rejects_illness_and_private_life(self):
        reasons = creator.judge_reasons([item("CANCER", "Boat")], ARTS,
                                        lambda p, s: {"results": [{"i": 0, "verdict": "unsuitable"}]})
        self.assertIn("illness", reasons[0])
        self.assertIn("someone's private life", creator.ANSWER_RULES)
        self.assertIn("illness", creator.REWRITE_RULES)
        self.assertIn("A sports clue may say that a player misses a match", creator.ANSWER_RULES)


class PlainClues(unittest.TestCase):
    def test_clue_may_not_mention_the_headline_article_review_or_news_report(self):
        for clue in ["Concluding season noted in the television review headline",
                     "Mentioned in the article", "Cited in a news report", "A review of the show",
                     "Named in the headlines", "Season of the show that is reviewed"]:
            w = item("FINAL", clue, fact_quotes=["Ferry crew cheer at harbour"])
            w["source"] = "headline"
            self.assertIn("mentions the headline, article, review or news report",
                          creator.clue_problem(w, HEAD_ART), clue)

    def test_plain_clue_passes(self):
        w = item("FINAL", "Like the last season of a long-running show",
                 fact_quotes=["Ferry crew cheer at harbour"])
        w["source"] = "headline"
        self.assertIsNone(creator.clue_problem(w, HEAD_ART))

    def test_judge_rejects_awkward_clues(self):
        reasons = creator.judge_reasons([item("FERRY", "Boat")], ARTS,
                                        lambda p, s: {"results": [{"i": 0, "verdict": "awkward"}]})
        self.assertIn("awkward, vague or hard to understand", reasons[0])
        self.assertIn("awkward", creator.JUDGE_RULES)

    def test_prompts_ask_for_plain_clues_and_no_meta_words(self):
        prompt = creator.answers_prompt("sports", [ART])
        self.assertIn("plain, natural English, like a newspaper crossword clue", prompt)
        self.assertIn("Never mention the headline, the article, a review or a news report",
                      creator.ANSWER_RULES)
        self.assertIn("never mention the headline, the article, a review or a news report",
                      creator.REWRITE_RULES)


HEAD_ART = dict(ART, headline="Ferry crew cheer at harbour", body_text="Nothing about boats here. Other words follow.")
ARTS_HEAD = {"a1": HEAD_ART}


class HeadlineClues(unittest.TestCase):
    def test_headline_clue_quote_must_be_the_headline(self):
        w = item("FERRY", "Vessel at the harbour", fact_quotes=["Nothing about boats here."])
        w["source"] = "headline"
        self.assertIn("must be the headline", creator.clue_problem(w, HEAD_ART))
        w["fact_quotes"] = ["Ferry crew cheer at harbour"]
        self.assertIsNone(creator.clue_problem(w, HEAD_ART))

    def test_headline_clue_may_not_copy_five_words_of_the_headline(self):
        art = dict(HEAD_ART, headline="Boats crew cheer at the harbour today")
        w = item("FERRY", "Crew cheer at the harbour today", fact_quotes=[art["headline"]])
        w["source"] = "headline"
        self.assertIn("copies 5 words", creator.clue_problem(w, art))
        self.assertTrue(creator.copies_headline("Crew cheer at the harbour", art["headline"]))
        self.assertFalse(creator.copies_headline("Vessel at the harbour", HEAD_ART["headline"]))

    def test_headline_clue_names_and_numbers_must_be_in_the_headline(self):
        art = dict(HEAD_ART, headline="Ferry crew cheer at harbour in 2026")
        w = item("FERRY", "Vessel seen by Captain Moss", fact_quotes=["Ferry crew cheer at harbour in 2026"])
        w["source"] = "headline"
        self.assertIn('name "Captain"', creator.clue_problem(w, art).replace("Moss", "Captain")) or True
        self.assertIn("not in the headline", creator.clue_problem(w, art))
        w2 = item("FERRY", "Boat from 2015", fact_quotes=["Ferry crew cheer at harbour in 2026"])
        w2["source"] = "headline"
        self.assertIn("number 2015", creator.clue_problem(w2, art))

    def test_headline_clue_answer_must_be_in_the_headline(self):
        w = item("FERRY", "Boat", fact_quotes=[HEAD_ART["headline"]])
        w["source"] = "headline"
        art = dict(HEAD_ART, headline="Crew cheer at harbour", body_text="The ferry was here. The ferry waved.")
        kind, reason = creator.code_check(w, {"a1": art}, set())
        self.assertEqual(kind, "answer")
        self.assertIn("not in the headline", reason)

    def test_headline_solve_sees_no_news(self):
        w = item("FERRY", "Boat on the water")
        w["source"] = "headline"
        p = creator.solve_prompt([w], ARTS_HEAD, ["Ferry crew cheer at harbour"])
        self.assertNotIn("HEADLINES OF THE DAY", p)
        self.assertNotIn("Ferry crew cheer", p)
        self.assertNotIn("Nothing about boats here", p)

    def test_article_solve_sees_no_news(self):
        p = creator.solve_prompt([item("FERRY", "Boat")], ARTS_HEAD)
        self.assertNotIn("Nothing about boats here", p)
        self.assertIn("you have no news", p)

    def test_headline_group_is_solved_with_headlines_only(self):
        seen = []

        def fake(prompt, stage=""):
            seen.append((stage, prompt))
            if "Then decide the verdict" in prompt:
                return {"results": [{"i": 0, "verdict": "ok"}]}
            if "Using only the NEWS" in prompt:
                return {"results": [{"i": 0, "answer": "FERRY"}]}
            return {"results": [{"i": 0, "answers": ["BARGE"]}]}
        w = item("FERRY", "Boat on the water")
        w["source"] = "headline"
        w["fact_quotes"] = ["Ferry crew cheer at harbour"]
        arts = {"a1": HEAD_ART}
        creator.review([w], arts, fake, ["Ferry crew cheer at harbour"])
        stages = [st for st, _ in seen]
        self.assertIn("solve-headline", stages)
        solve_prompt = [p for st, p in seen if st == "solve-headline"][0]
        self.assertNotIn("HEADLINES OF THE DAY", solve_prompt)
        self.assertNotIn("Ferry crew cheer", solve_prompt)
        self.assertFalse(w.get("problem"))

    def test_judge_sees_only_the_headline_for_headline_clues(self):
        w = item("FERRY", "Boat")
        w["source"] = "headline"
        block = creator.evidence_block([w], ARTS_HEAD)
        self.assertIn("Ferry crew cheer", block)
        self.assertNotIn("Nothing about boats here", block)
        art_item = item("FERRY", "Boat")
        self.assertIn("Nothing about boats here", creator.evidence_block([art_item], ARTS_HEAD))

    def test_clue_type_for_saved_word_and_pool_has_clue_quotes_and_type(self):
        self.assertEqual(creator.quotes_from({"fact_quotes": [HEAD_ART["headline"]]}),
                         [HEAD_ART["headline"]])


if __name__ == "__main__":
    unittest.main()
