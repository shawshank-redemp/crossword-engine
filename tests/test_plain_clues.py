"""Plain clues: straight, at most 15 words, no wordplay, a 15-year-old can follow, the news fact
leads to the answer, and a news-free solver must not find the answer.
Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402


class ClueWordLimit(unittest.TestCase):
    def test_a_clue_of_15_words_is_fine(self):
        clue = " ".join(["word"] * 15)
        self.assertEqual(creator.clue_check("CATS", clue), ("ok", None))

    def test_a_clue_of_16_words_is_sent_back_for_a_rewrite(self):
        kind, reason = creator.clue_check("CATS", " ".join(["word"] * 16))
        self.assertEqual(kind, "clue")
        self.assertIn("more than 15 words", reason)

    def test_the_good_example_from_the_user_passes(self):
        self.assertEqual(creator.clue_check("CLEANUP", "Nuclear site job whose cost has jumped this year"),
                         ("ok", None))


class JudgeWordplay(unittest.TestCase):
    ARTS = {"a1": {"id": "a1", "headline": "Cake queue", "body_text": "Queues formed for the eclair.",
                   "url": "u", "published_date": "2026-12-23", "topic": "sports"}}

    def test_wordplay_verdict_fails_the_clue(self):
        item = {"clue": "Cake in a queue, mixed", "answer": "ECLAIR", "article_id": "a1",
                "topic": "sports", "source": "article", "fact_quotes": ["Queues formed for the eclair."]}
        reasons = creator.judge_reasons([item], self.ARTS, lambda p, s: {"results": [
            {"i": 0, "verdict": "wordplay", "quote": ""}]})
        self.assertIn(0, reasons)
        self.assertIn("wordplay", reasons[0])

    def test_awkward_verdict_covers_a_clue_a_15_year_old_cannot_follow(self):
        self.assertIn("awkward", creator.JUDGE_RULES)
        self.assertIn("15-year-old", creator.JUDGE_RULES)

    def test_judge_rules_name_the_wordplay_verdict(self):
        self.assertIn('"wordplay"', creator.JUDGE_RULES)


class SolverSeesNoNews(unittest.TestCase):
    ARTS = {"a1": {"id": "a1", "headline": "Nothing about boats", "body_text": "Nothing about boats here.",
                   "url": "u", "published_date": "2026-12-23", "topic": "sports"}}

    def item(self, answer, clue):
        return {"answer": answer, "clue": clue, "article_id": "a1", "topic": "sports",
                "source": "article"}

    def test_solve_prompt_has_the_clue_and_letters_only(self):
        p = creator.solve_prompt([self.item("FERRY", "Boat")], self.ARTS)
        self.assertIn("CLUE: Boat LETTERS: 5", p)
        self.assertNotIn("Nothing about boats", p)
        self.assertNotIn("FERRY", p)

    def test_a_clue_the_news_free_solver_answers_is_rejected(self):
        reasons = creator.solve_reasons([self.item("FERRY", "Boat")], self.ARTS,
                                        lambda p, s: {"results": [{"i": 0, "answers": ["FERRY"]}]})
        self.assertIn("without the news", reasons[0])

    def test_a_clue_the_news_free_solver_cannot_answer_passes(self):
        self.assertEqual(creator.solve_reasons([self.item("FERRY", "Boat")], self.ARTS,
                                               lambda p, s: {"results": [{"i": 0, "answers": []}]}), {})


class ExactAnswer(unittest.TestCase):
    """The answer must be exactly what the clue asks for: 'Job of Harvey Goldsmith' is not CONCERT."""
    ARTS = {"a1": {"id": "a1", "headline": "Goldsmith", "body_text": "Harvey Goldsmith created Live Aid.",
                   "url": "u", "published_date": "2026-12-17", "topic": "entertainment"}}

    def test_the_judge_rules_name_the_wrong_answer_verdict(self):
        self.assertIn('"wrong_answer"', creator.JUDGE_RULES)
        self.assertIn("job", creator.JUDGE_RULES)
        self.assertIn("concert", creator.JUDGE_RULES)

    def test_the_answer_rules_say_the_answer_must_be_what_the_clue_asks_for(self):
        self.assertIn("exactly what the clue asks for", creator.ANSWER_RULES)

    def test_a_wrong_answer_verdict_fails_the_clue(self):
        item = {"clue": "Job of Harvey Goldsmith, creator of Live Aid", "answer": "CONCERT",
                "article_id": "a1", "topic": "entertainment", "source": "article",
                "fact_quotes": ["Harvey Goldsmith created Live Aid."]}
        reasons = creator.judge_reasons([item], self.ARTS, lambda p, s: {"results": [
            {"i": 0, "verdict": "wrong_answer", "quote": ""}]})
        self.assertIn("not exactly what the clue asks for", reasons[0])


class ParseReplies(unittest.TestCase):
    def test_a_bare_list_of_results_is_read_as_results(self):
        data = creator._parse('[{"i": 0, "answers": ["FERRY"]}]')
        self.assertEqual(data["results"][0]["answers"], ["FERRY"])

    def test_an_object_is_read_as_it_is(self):
        self.assertEqual(creator._parse('{"results": []}'), {"results": []})


class PromptRules(unittest.TestCase):
    def test_answer_prompt_asks_for_straight_short_clues_with_a_news_fact(self):
        p = creator.answers_prompt("sports", [])
        for phrase in ["straight clues only", "no wordplay", "15 words at most",
                       "Names from the news are welcome", "Scottish city", "Merseyside team",
                       "15-year-old"]:
            self.assertIn(phrase, p, phrase)

    def test_rewrite_rules_ask_for_the_same_plain_clue(self):
        self.assertIn("15 words", creator.REWRITE_RULES)
        self.assertIn("no cryptic style", creator.REWRITE_RULES)

    def test_no_prompt_asks_for_a_cryptic_clue(self):
        self.assertNotIn("cryptic clue", creator.ANSWER_RULES.replace("no cryptic style", ""))


if __name__ == "__main__":
    unittest.main()
