"""Tests for player.py with a fake model (no Ollama, no network).
Run: python3 -m unittest discover -s tests -v"""
import collections
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import player  # noqa: E402
from check_puzzle import check  # noqa: E402

SAMPLE = os.path.join(ROOT, "sample_puzzle.json")
DATE = "2026-12-23"


def sample_puzzle():
    with open(SAMPLE, encoding="utf-8") as f:
        return json.load(f)


def neutral_articles(date):
    """Three articles with no answer words in them (the sample answers are not used)."""
    bodies = {
        "sports": "The team trained hard today. The coach praised the squad. Fans came to watch.",
        "entertainment": "A new film opened this week. Critics liked the music. Tickets sold well.",
        "current_affairs": "Ministers met in town. The budget was debated. Talks will continue.",
    }
    return [{"id": f"{t}-1", "topic": t, "tone": "news", "headline": f"{t} today",
             "body_text": body, "url": f"https://example.com/{t}", "published_date": date,
             "section": t, "word_count": 20} for t, body in bodies.items()]


class FakeModel:
    """Answers each clue from a table, records every prompt it was sent."""

    def __init__(self, replies=None, default="PASS"):
        self.replies = replies or {}
        self.default = default
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        for clue, reply in self.replies.items():
            if f"Clue: {clue}\n" in prompt:
                return reply(prompt) if callable(reply) else reply
        return self.default


def write_day(tmp, puzzle, articles, details=None):
    date = puzzle["news_date"]
    pdir, ndir = os.path.join(tmp, "puzzles"), os.path.join(tmp, "news")
    os.makedirs(pdir)
    os.makedirs(ndir)
    with open(os.path.join(pdir, f"{date}.json"), "w", encoding="utf-8") as f:
        json.dump(puzzle, f)
    with open(os.path.join(ndir, f"{date}.json"), "w", encoding="utf-8") as f:
        json.dump({"date": date, "articles": articles}, f)
    if details is not None:
        with open(os.path.join(pdir, f"{date}.details.json"), "w", encoding="utf-8") as f:
            json.dump(details, f)
    return pdir, ndir


class PublicView(unittest.TestCase):
    def test_view_has_clues_and_positions_but_no_answers_or_extras(self):
        p = sample_puzzle()
        p["plays"] = []
        view = player.public_view(p)
        text = json.dumps(view)
        for w in p["words"]:
            self.assertNotIn(f'"{w["answer"]}"', text)
        for key in ("answer", "source", "topic", "fact_quotes", "word_types", "plays", "grid"):
            self.assertNotIn(f'"{key}"', text)
        self.assertEqual(set(view[0]), {"id", "clue", "direction", "row", "col", "length"})

    def test_no_answer_reaches_the_player(self):
        """The model is sent only the view and texts. No answer may appear in any prompt."""
        p = sample_puzzle()
        p["plays"] = []
        answers = [w["answer"] for w in p["words"]]
        with tempfile.TemporaryDirectory() as tmp:
            pdir, ndir = write_day(tmp, p, neutral_articles(p["news_date"]))
            model = FakeModel(default="PASS")
            player.play_day(p["news_date"], ask=model, puzzle_dir=pdir, news_dir=ndir)
        self.assertTrue(model.prompts)
        for prompt in model.prompts:
            for a in answers:
                self.assertNotIn(a, prompt)
                self.assertNotIn(a.lower(), prompt.lower())

    def test_fact_quote_field_is_not_sent_as_a_field(self):
        p = sample_puzzle()
        p["plays"] = []
        details = {"fact_quotes": {w["id"]: ["FIELD_ONLY_TEXT"] for w in p["words"]}}
        with tempfile.TemporaryDirectory() as tmp:
            pdir, ndir = write_day(tmp, p, neutral_articles(p["news_date"]), details)
            model = FakeModel(default="PASS")
            player.play_day(p["news_date"], ask=model, puzzle_dir=pdir, news_dir=ndir)
        self.assertFalse(any("FIELD_ONLY_TEXT" in pr for pr in model.prompts))


class Search(unittest.TestCase):
    def test_own_topic_gives_pieces_other_topics_give_headlines_only(self):
        arts = neutral_articles(DATE)
        units = player.units_for(arts, "sports")
        own = [u for u in units if u["text"]]
        other = [u for u in units if not u["text"]]
        self.assertEqual(len(own), 1)          # one piece of 3 sentences from the sports article
        self.assertEqual(len(other), 2)        # entertainment and current affairs headlines
        self.assertIn("The team trained hard today.", own[0]["text"])

    def test_pieces_are_three_sentences(self):
        body = "One. Two. Three. Four. Five. Six. Seven."
        self.assertEqual(player.pieces(body), ["One. Two. Three.", "Four. Five. Six.",
                                               "Seven."])

    def test_rare_words_count_more(self):
        units = [
            {"headline": "Daily news", "text": "The ferry sailed. The dog barked."},
            {"headline": "Daily news", "text": "A dog and a cat. The dog slept."},
            {"headline": "Daily news", "text": "The dog ran. The cat sat."},
        ]
        # 'ferry' is in one unit only, 'dog' is in all three: the ferry unit wins a ferry clue
        best = player.best_units("Ferry trip", units)
        self.assertEqual(best[0][1]["text"], "The ferry sailed. The dog barked.")

    def test_at_most_three_units_and_only_matches(self):
        units = [{"headline": f"h{i}", "text": "ferry"} for i in range(6)]
        self.assertEqual(len(player.best_units("ferry", units)), player.TOP_PIECES)
        self.assertEqual(player.best_units("zebra", units), [])


class Candidates(unittest.TestCase):
    def test_right_length_and_fitting_letters_only(self):
        texts = ["Headline: Wick cricket run\nThe wick was hit for four runs."]
        self.assertEqual(player.candidates("A cricket dismissal", texts, 4, "____"),
                         ["WICK", "FOUR", "RUNS"])
        self.assertEqual(player.candidates("A cricket dismissal", texts, 4, "W___"), ["WICK"])
        self.assertEqual(player.candidates("A cricket dismissal", texts, 4, "Z___"), [])

    def test_common_words_and_the_clues_own_words_are_left_out(self):
        texts = ["Headline: Before the match\nBefore it, the team met in Leeds before dinner."]
        self.assertNotIn("BEFORE", player.candidates("x", texts, 6, "______"))
        self.assertIn("LEEDS", player.candidates("x", texts, 5, "_____"))
        self.assertNotIn("LEEDS", player.candidates("Leeds club", texts, 5, "_____"))

    def test_each_word_once(self):
        texts = ["Leeds Leeds leeds and Leeds."]
        self.assertEqual(player.candidates("x", texts, 5, "_____"), ["LEEDS"])

    def test_prompt_lists_the_candidates_and_says_the_answer_is_usually_one_of_them(self):
        prompt = player.prompt_for("Club", 5, "_____", ["text"], ["LEEDS", "YORK", "HULL"])
        self.assertIn("Words in the texts with 5 letters that fit the known letters: LEEDS, YORK, HULL",
                      prompt)
        self.assertIn("The answer is usually one of the listed words", prompt)
        self.assertIn("Another word is allowed", prompt)
        self.assertIn("Always answer with one word of exactly 5 letters. Use the texts first. "
                      "If they don't help, give your best guess.", prompt)

    def test_no_list_line_when_there_are_no_candidates(self):
        prompt = player.prompt_for("Club", 5, "_____", ["text"], [])
        self.assertNotIn("Words in the texts", prompt)
        self.assertNotIn("usually one of the listed words", prompt)

    def test_list_is_sent_only_when_three_or_more_words_have_the_right_length(self):
        seen = []
        player.guess_word("Club", 5, "_____", ["Leeds Derby"],      # 2 words of length 5
                          lambda p: (seen.append(p), "LEEDS")[1])
        self.assertNotIn("Words in the texts", seen[0])
        self.assertNotIn("LEEDS", seen[0].split("Texts:")[0])
        seen.clear()
        player.guess_word("Club", 5, "_____", ["Leeds Derby Stoke"],  # 3 words of length 5
                          lambda p: (seen.append(p), "LEEDS")[1])
        self.assertIn("LEEDS, DERBY, STOKE", seen[0].split("Texts:")[0])

    def test_list_holds_only_the_words_that_fit_even_when_just_one_is_left(self):
        seen = []
        player.guess_word("Club", 5, "L____", ["Leeds Derby Stoke"],
                          lambda p: (seen.append(p), "LEEDS")[1])
        head = seen[0].split("Texts:")[0]
        self.assertIn("letters that fit the known letters: LEEDS", head)
        self.assertNotIn("DERBY", head)
        self.assertIn("usually one of the listed words", seen[0])

    def test_no_list_when_three_have_the_right_length_but_none_fit(self):
        seen = []
        player.guess_word("Club", 5, "Z____", ["Leeds Derby Stoke"],
                          lambda p: (seen.append(p), "ZEBRA")[1])
        self.assertNotIn("Words in the texts", seen[0])
        self.assertNotIn("usually one of the listed words", seen[0])

    def test_without_a_list_the_model_is_told_to_look_in_the_texts_first(self):
        prompt = player.prompt_for("Club", 5, "_____", ["text"], [])
        self.assertNotIn("PASS", prompt)
        self.assertIn("Always answer with one word of exactly 5 letters. Use the texts first. "
                      "If they don't help, give your best guess.", prompt)
        self.assertNotIn("list", prompt.lower())
        self.assertNotIn("usually one of", prompt)

    def test_with_a_list_the_list_hint_is_used_instead(self):
        prompt = player.prompt_for("Club", 5, "_____", ["text"], ["LEEDS", "YORK", "HULL"])
        self.assertIn("usually one of the listed words", prompt)
        self.assertNotIn("Look for the answer in the texts first", prompt)

    def test_one_candidate_is_not_sent(self):
        seen = []
        player.guess_word("A club", 5, "_____", ["Headline: Leeds win\nLeeds won."],
                          lambda p: (seen.append(p), "LEEDS")[1])
        self.assertNotIn("Words in the texts", seen[0])

    def test_guess_sends_the_list_with_the_texts(self):
        seen = []
        player.guess_word("A club", 5, "_____",
                          ["Headline: Leeds Derby Stoke win\nLeeds won."],
                          lambda p: (seen.append(p), "LEEDS")[1])
        self.assertIn("LEEDS, DERBY, STOKE", seen[0].split("Texts:")[0])


class Guessing(unittest.TestCase):
    def test_length_wrong_then_right_asks_once_more(self):
        calls = []

        def ask(prompt):
            calls.append(prompt)
            return "TOOLONGWORD" if len(calls) == 1 else "WICK"
        self.assertEqual(player.guess_word("A cricket dismissal", 4, "____", [], ask), "WICK")
        self.assertEqual(len(calls), 2)
        self.assertIn("Give 5 different words of exactly 4 letters that fit the pattern", calls[1])

    def test_length_wrong_twice_is_a_pass(self):
        self.assertEqual(player.guess_word("x", 4, "____", [], lambda p: "TOOLONGWORD"), "")

    def test_pass_is_saved_as_empty(self):
        self.assertEqual(player.guess_word("x", 4, "____", [], lambda p: "PASS"), "")
        self.assertEqual(player.guess_word("x", 4, "____", [], lambda p: "I am not sure"), "")

    def test_known_letters_are_sent(self):
        words = [{"id": "1A", "clue": "Bird", "direction": "across", "row": 1, "col": 1,
                  "length": 3},
                 {"id": "1D", "clue": "Wise", "direction": "down", "row": 1, "col": 1,
                  "length": 4}]
        seen = {}

        def judge(wid, guess):
            return wid == "1A" and guess == "OWL"

        def ask(prompt):
            seen[prompt.split("Clue: ")[1].split("\n")[0]] = prompt
            return "OWL" if "Bird" in prompt else "WISE"
        player.play_persona(words, lambda wid: [], ["1A", "1D"], ask, judge, None)
        self.assertIn("Known letters: O___", seen["Wise"])


class BackupAndFallback(unittest.TestCase):
    def test_backup_ask_gives_the_first_of_five_that_fits(self):
        calls = []
        replies = iter(["DOGS", "TROUT\nCATS\nBIRD"])
        self.assertEqual(player.guess_word("Pet", 4, "C___", [],
                                           lambda p: (calls.append(p), next(replies))[1]), "CATS")
        self.assertEqual(len(calls), 2)

    def test_backup_ask_is_not_sent_when_the_first_word_fits(self):
        calls = []
        self.assertEqual(player.guess_word("Pet", 4, "C___", [],
                                           lambda p: (calls.append(p), "CATS")[1]), "CATS")
        self.assertEqual(len(calls), 1)

    def test_the_first_ask_is_for_one_word_and_the_backup_is_for_five(self):
        calls = []
        player.guess_word("Pet", 5, "_____", [], lambda p: (calls.append(p), "TOOLONGWORD")[1])
        self.assertIn("Always answer with one word of exactly 5 letters", calls[0])
        self.assertIn("Give 5 different words of exactly 5 letters that fit the pattern, "
                      "best first, one per line.", calls[1])

    def test_no_fit_and_a_list_uses_the_list_word_from_the_best_matching_text(self):
        # the first text has DERBY, the second has LEEDS and STOKE: DERBY comes first
        texts = ["Derby match report", "Leeds Stoke"]
        self.assertEqual(player.guess_word("Club", 5, "_____", texts,
                                           lambda p: "TOOLONGWORD\nTOOLONGER"), "DERBY")

    def test_list_word_is_used_only_when_a_list_was_sent(self):
        # one word of length 5 in the texts: no list is sent, so nothing to fall back to
        self.assertEqual(player.guess_word("Club", 5, "_____", ["Leeds"],
                                           lambda p: "TOOLONGWORD\nTOOLONGER"), "")

    def test_empty_only_when_nothing_valid_at_all(self):
        calls = []
        self.assertEqual(player.guess_word("Club", 5, "Z____", ["Derby Leeds Stoke"],
                                           lambda p: (calls.append(p), "DERBY")[1]), "")
        self.assertEqual(len(calls), 2)

    def test_answer_words_takes_the_first_word_of_each_line(self):
        self.assertEqual(player.answer_words("1. DEFENCE\n2. Defense\nPASS\n3) DEFENCE\n4, SHIELD"),
                         ["DEFENCE", "DEFENSE", "SHIELD"])

    def test_the_first_of_five_that_fits_is_the_guess(self):
        self.assertEqual(player.guess_word("Protection", 7, "DEF_NCE", [],
                                           lambda p: "DEFENSE\nDEFENCE\nTROUT"), "DEFENCE")


class Play(unittest.TestCase):
    def test_gives_up_after_the_limit(self):
        words = [{"id": f"{i}A", "clue": f"Clue {i}", "direction": "across", "row": i + 1,
                  "col": 1, "length": 4} for i in range(6)]
        asked = []

        def ask(prompt):
            asked.append(prompt)
            return "NOPE"
        attempts, gave_up, solved = player.play_persona(
            words, lambda wid: [], [w["id"] for w in words], ask,
            lambda wid, g: False, limit=3)
        self.assertEqual(len(attempts), 3)
        self.assertTrue(gave_up)
        self.assertEqual(solved, 0)

    def test_hit_resets_the_streak(self):
        words = [{"id": f"{i}A", "clue": f"Clue {i}", "direction": "across", "row": i + 1,
                  "col": 1, "length": 4} for i in range(5)]
        hits = {"0A", "3A"}
        attempts, gave_up, solved = player.play_persona(
            words, lambda wid: [], [w["id"] for w in words], lambda p: "NOPE",
            lambda wid, g: wid in hits, limit=3)
        self.assertEqual(len(attempts), 5)
        self.assertFalse(gave_up)
        self.assertEqual(solved, 2)

    def test_checker_compares_guesses(self):
        self.assertTrue(player.check_guess("WICKET", " wicket "))
        self.assertFalse(player.check_guess("WICKET", "WICKER"))
        self.assertFalse(player.check_guess("WICKET", ""))

    def test_whole_day_plays_pass_the_checker(self):
        p = sample_puzzle()
        p["plays"] = []
        with tempfile.TemporaryDirectory() as tmp:
            pdir, ndir = write_day(tmp, p, neutral_articles(p["news_date"]))
            puzzle, texts = player.play_day(p["news_date"], ask=FakeModel(default="PASS"),
                                            puzzle_dir=pdir, news_dir=ndir)
            with open(os.path.join(pdir, f"{p['news_date']}.json"), encoding="utf-8") as f:
                saved = json.load(f)
            self.assertTrue(os.path.exists(os.path.join(pdir, f"{p['news_date']}.player-texts.json")))
        self.assertEqual(check(saved), [])
        self.assertEqual({x["persona"] for x in puzzle["plays"]}, set(player.PERSONAS))
        self.assertEqual(set(texts), set(player.PERSONAS))


class SecondChance(unittest.TestCase):
    """1A CART and 1D CODE cross at their first letter C. 2D PEAS crosses nothing."""
    ANSWERS = {"1A": "CART", "1D": "CODE", "2D": "PEAS"}

    def words(self, with_crossing=True):
        words = [{"id": "1A", "clue": "Across clue", "direction": "across", "row": 1, "col": 1,
                  "length": 4},
                 {"id": "2D", "clue": "Far clue", "direction": "down", "row": 5, "col": 5,
                  "length": 4}]
        if with_crossing:
            words.append({"id": "1D", "clue": "Down clue", "direction": "down", "row": 1,
                          "col": 1, "length": 4})
        return words

    def play(self, order, limit, with_crossing=True, wrong=(), wrong_once=()):
        """wrong: always passes on these words. wrong_once: passes only the first time."""
        answers = dict(self.ANSWERS)
        clue_of = {"1A": "Across clue", "1D": "Down clue", "2D": "Far clue"}
        by_clue = {clue_of[k]: v for k, v in answers.items()}
        asked = collections.Counter()

        def ask(prompt):
            clue = prompt.split("Clue: ")[1].split("\n")[0]
            wid = [k for k, v in clue_of.items() if v == clue][0]
            asked[wid] += 1
            if wid in wrong or (wid in wrong_once and asked[wid] == 1):
                return "ZZZZ"
            return by_clue[clue]
        judge = lambda wid, guess: guess == answers[wid]  # noqa: E731
        return player.play_persona(self.words(with_crossing), lambda wid: [], order, ask, judge,
                                   limit)

    def test_missed_word_is_retried_once_a_crossing_word_gives_it_a_letter(self):
        attempts, gave_up, solved = self.play(["1A", "1D"], None, wrong_once=("1A",))
        self.assertEqual([a["word"] for a in attempts], ["1A", "1D", "1A"])
        self.assertEqual(attempts[-1]["guess"], "CART")
        self.assertEqual(solved, 2)

    def test_a_word_with_no_new_letter_is_not_retried(self):
        attempts, _, solved = self.play(["1A", "2D"], None, wrong=("1A",))  # 2D crosses nothing
        self.assertEqual([a["word"] for a in attempts], ["1A", "2D"])
        self.assertEqual(solved, 1)

    def test_a_fan_who_has_given_up_never_returns(self):
        attempts, gave_up, solved = self.play(["1A", "2D", "1D"], 2, wrong=("1A", "2D"))
        self.assertEqual([a["word"] for a in attempts], ["1A", "2D"])
        self.assertTrue(gave_up)
        self.assertEqual(solved, 0)

    def test_wrong_and_empty_guesses_still_count_as_misses_in_a_row(self):
        attempts, gave_up, _ = self.play(["1A", "2D", "1D"], 2, wrong=("1A", "2D"))
        self.assertTrue(gave_up)
        self.assertEqual(len(attempts), 2)

    def test_a_retry_that_misses_is_not_tried_a_third_time(self):
        attempts, _, solved = self.play(["1A", "1D"], None, wrong=("1A",))
        self.assertEqual([a["word"] for a in attempts], ["1A", "1D", "1A"])
        self.assertEqual(solved, 1)

    def test_a_word_solved_at_first_try_is_not_retried(self):
        attempts, _, _ = self.play(["1D", "2D"], None)
        self.assertEqual([a["word"] for a in attempts], ["1D", "2D"])


class HeadlineHits(unittest.TestCase):
    def test_best_headlines_of_other_topics_are_added_to_the_texts(self):
        articles = [
            {"id": "s1", "topic": "sports", "headline": "Cricket team wins Ashes",
             "body_text": "The squad played well. Nothing about trains here."},
            {"id": "e1", "topic": "entertainment", "headline": "Cinema opens a new studio",
             "body_text": "Films and stars. Nothing about cricket here."},
        ]
        units = player.units_for(articles, "sports")
        shown = player.texts_for_clue("Cinema studio", units, articles)
        self.assertTrue(any(t.startswith("Headline: Cinema opens a new studio") for t in shown))

    def test_headline_hits_are_at_most_eight_and_never_repeat(self):
        articles = [{"id": f"x{i}", "topic": "sports", "headline": f"Leeds news number {i}",
                     "body_text": "Leeds Leeds. Leeds."} for i in range(12)]
        units = player.units_for(articles, "sports")
        shown = player.texts_for_clue("Leeds", units, articles)
        self.assertLessEqual(len(shown), player.TOP_PIECES + player.HEADLINE_HITS)
        self.assertEqual(len(shown), len(set(shown)))


class NoPass(unittest.TestCase):
    def test_prompts_never_offer_pass(self):
        with_list = player.prompt_for("Club", 5, "_____", ["t"], ["LEEDS", "DERBY", "STOKE"])
        without = player.prompt_for("Club", 5, "_____", ["t"], [])
        self.assertNotIn("PASS", with_list)
        self.assertNotIn("PASS", without)
        self.assertIn("Always answer with one word of exactly 5 letters. Use the texts first. "
                      "If they don't help, give your best guess.", without)

    def test_empty_reply_is_asked_again_and_a_second_word_is_kept(self):
        replies = iter(["", "CATS"])
        calls = []
        self.assertEqual(player.guess_word("Pet", 4, "____", [],
                                           lambda p: (calls.append(p), next(replies))[1]), "CATS")
        self.assertEqual(len(calls), 2)
        self.assertIn("Give 5 different words of exactly 4 letters", calls[1])

    def test_a_pass_reply_is_never_saved_as_a_word_and_is_asked_again(self):
        calls = []
        self.assertEqual(player.guess_word("Pet", 4, "____", [],
                                           lambda p: (calls.append(p), "PASS")[1]), "")
        self.assertEqual(len(calls), 2)

    def test_two_replies_that_do_not_fit_the_known_letters_give_empty(self):
        calls = []
        self.assertEqual(player.guess_word("Pet", 4, "C___", [],
                                           lambda p: (calls.append(p), "DOGS")[1]), "")
        self.assertEqual(len(calls), 2)

    def test_a_reply_that_fits_is_never_asked_again(self):
        calls = []
        self.assertEqual(player.guess_word("Pet", 4, "____", [],
                                           lambda p: (calls.append(p), "ZZZZ")[1]), "ZZZZ")
        self.assertEqual(len(calls), 1)


class GuessFit(unittest.TestCase):
    def test_reply_that_does_not_fit_the_known_letters_is_asked_again(self):
        calls = []

        def ask(prompt):
            calls.append(prompt)
            return "DOGS" if len(calls) == 1 else "CATS"
        self.assertEqual(player.guess_word("Pet", 4, "C___", [], ask), "CATS")
        self.assertEqual(len(calls), 2)
        self.assertIn("Give 5 different words of exactly 4 letters that fit the pattern", calls[1])

    def test_second_reply_that_does_not_fit_is_saved_as_empty(self):
        replies = iter(["DOGS", "BIRD"])
        self.assertEqual(player.guess_word("Pet", 4, "C___", [], lambda p: next(replies)), "")

    def test_reply_that_fits_is_kept_with_no_second_ask(self):
        calls = []
        self.assertEqual(player.guess_word("Pet", 4, "C___",
                                           [], lambda p: (calls.append(p), "CATS")[1]), "CATS")
        self.assertEqual(len(calls), 1)

    def test_fits_checks_length_and_known_letters(self):
        self.assertTrue(player.fits("CATS", 4, "C___"))
        self.assertFalse(player.fits("DOGS", 4, "C___"))
        self.assertFalse(player.fits("CAT", 4, "C___"))


class Exam(unittest.TestCase):
    def pool_details(self, p, answers_in_clues=True):
        """A pool like creator.py saves it: clue, quotes, type and the source headline."""
        pool = []
        for i, w in enumerate(p["words"]):
            pool.append({"answer": w["answer"], "clue": w["clue"], "topic": w["topic"],
                         "type": "headline" if i % 2 else "article_only",
                         "kind": "word",
                         "fact_quotes": [f"The word {w['answer']} was in the news."],
                         "source_title": "Some headline"})
        return {"pool": pool}

    def test_exam_uses_the_full_pool_and_counts_quote_no_news_and_by_fan_and_kind(self):
        p = sample_puzzle()
        p["plays"] = []
        pool = self.pool_details(p)["pool"]
        clues = {e["clue"]: e["answer"] for e in pool}

        def cheat(prompt):
            # test only: answers the clue it is shown
            for clue, ans in clues.items():
                if f"Clue: {clue}\n" in prompt:
                    return ans
            return "PASS"
        with tempfile.TemporaryDirectory() as tmp:
            pdir, ndir = write_day(tmp, p, neutral_articles(p["news_date"]), self.pool_details(p))
            results = player.run_exam(p["news_date"], ask=cheat, puzzle_dir=pdir, news_dir=ndir)
        n = len(pool)
        self.assertEqual(results["words"], n)
        self.assertEqual(results["a_exact_quote"], n)
        self.assertEqual(results["b_no_news"], n)
        self.assertEqual(set(results["c_by_fan"]), set(player.PERSONAS))
        for fan in results["c_by_fan"].values():
            self.assertEqual(sum(total for _, total in fan.values()), n)
            self.assertEqual(set(fan), set(player.WORD_CELLS))

    def test_exam_part_a_shows_the_headline_with_the_quote(self):
        p = sample_puzzle()
        p["plays"] = []
        details = self.pool_details(p)
        seen = []

        def ask(prompt):
            seen.append(prompt)
            return "PASS"
        with tempfile.TemporaryDirectory() as tmp:
            pdir, ndir = write_day(tmp, p, neutral_articles(p["news_date"]), details)
            player.run_exam(p["news_date"], ask=ask, puzzle_dir=pdir, news_dir=ndir)
        self.assertTrue(any("Headline: Some headline\nThe word" in x for x in seen))

    def test_exam_does_not_save_anything(self):
        p = sample_puzzle()
        p["plays"] = []
        with tempfile.TemporaryDirectory() as tmp:
            pdir, ndir = write_day(tmp, p, neutral_articles(p["news_date"]), self.pool_details(p))
            before = sorted(os.listdir(pdir))
            player.run_exam(p["news_date"], ask=lambda prompt: "PASS", puzzle_dir=pdir,
                            news_dir=ndir)
            self.assertEqual(sorted(os.listdir(pdir)), before)

if __name__ == "__main__":
    unittest.main()
