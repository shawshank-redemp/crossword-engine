"""Tests for the death and serious violence check: rejected straight away, whole words, any case,
in the clue or the source headline. Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402

LISTED = ["died", "dies", "dead", "death", "killed", "kills", "murder", "murdered", "fatal",
          "tragic", "tragically", "passed away", "funeral", "suicide", "stabbing", "shooting",
          "rape", "abuse"]

ART = {"a1": {"id": "a1", "headline": "Ferry crew cheer at harbour", "body_text": "The ferry sailed.",
              "url": "u", "published_date": "2026-12-19"}}


def word(clue, answer="FERRY", source="article"):
    return {"answer": answer, "clue": clue, "article_id": "a1", "topic": "sports", "kind": "word",
            "source": source, "fact_quotes": ["The ferry sailed."]}


class ListedWords(unittest.TestCase):
    def test_every_listed_word_is_caught_in_a_clue(self):
        for term in LISTED:
            with self.subTest(term=term):
                self.assertTrue(creator.death_or_violence(f"A boat that {term} today"))

    def test_the_check_ignores_case(self):
        for text in ["DIED in the crash", "Tragically short", "PASSED AWAY last week", "Murder mystery"]:
            with self.subTest(text=text):
                self.assertTrue(creator.death_or_violence(text))

    def test_whole_words_only(self):
        self.assertFalse(creator.death_or_violence("Deadline day for transfers"))
        self.assertFalse(creator.death_or_violence("Abusers were jailed"))   # not the whole word
        self.assertFalse(creator.death_or_violence("A fatherly figure"))


class Headlines(unittest.TestCase):
    def test_a_death_in_the_source_headline_is_caught(self):
        art = dict(ART["a1"], headline="Striker dies after collapse at training")
        self.assertTrue(creator.death_or_violence(art["headline"]))
        kind, reason = creator.code_check(word("A striker who trained hard"), {"a1": art}, set())
        self.assertEqual(kind, "answer")
        self.assertIn("death or serious violence", reason)


class RejectedAtOnce(unittest.TestCase):
    def test_a_death_clue_is_dropped_with_no_rewrite(self):
        kind, reason = creator.code_check(word("Ferry that was tragically lost"), ART, set())
        self.assertEqual(kind, "answer")             # "answer" means dropped, not "clue" (rewrite)
        self.assertIn("death or serious violence", reason)

    def test_a_fun_clue_passes_the_check(self):
        kind, reason = creator.code_check(word("Boat on the water"), ART, set())
        self.assertEqual(kind, "ok")

    def test_a_rewritten_clue_with_a_death_word_is_not_kept(self):
        reason = creator.clue_problem(word("Ferry that was tragically lost"), ART["a1"])
        self.assertIsNotNone(reason)
        self.assertIn("death or serious violence", reason)


if __name__ == "__main__":
    unittest.main()
