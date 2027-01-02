"""Tests: the word type uses the word's own headline, and children are never answers."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import creator  # noqa: E402


class OwnHeadline(unittest.TestCase):
    def test_another_storys_headline_does_not_count(self):
        own = "Air traffic boss defends the system"
        self.assertEqual(creator.clue_type("REVIEW", [own]), "article_only")
        self.assertEqual(creator.clue_type("SYSTEM", [own]), "headline")

    def test_run_uses_the_words_own_headline(self):
        with open(os.path.join(creator.ROOT, "creator.py"), encoding="utf-8") as f:
            self.assertIn('w["type"] = clue_type(w["answer"], [w["source_title"]])', f.read())


class Children(unittest.TestCase):
    def test_ages_under_18_are_found(self):
        for text in ("Chess prodigy Ana Lee, 11, breaks new ground", "11-year-old Ana Lee won",
                     "The 9-year-old chess star Ana won", "Ana Lee, aged 17, won"):
            self.assertTrue(creator.named_child("ANA", text), text)

    def test_adults_and_other_numbers_are_fine(self):
        for text in ("Ana Lee, 31, won", "Ana Lee scored 11, then rested", "32-year-old Ana Lee won",
                     "Ana won in 11 moves", "An 11-year-old fan. Later that day the famous Ana won"):
            self.assertFalse(creator.named_child("ANA", text), text)

    def test_only_people_are_dropped(self):
        arts = {"a": {"headline": "Ana Lee, 11, wins", "body_text": ""}}
        word = {"answer": "ANA", "clue": "c", "article_id": "a", "topic": "sports"}
        kept, dropped = creator.drop_children([dict(word, kind="public_person"),
                                               dict(word, kind="team")], arts)
        self.assertEqual((len(kept), len(dropped)), (1, 1))


if __name__ == "__main__":
    unittest.main()
