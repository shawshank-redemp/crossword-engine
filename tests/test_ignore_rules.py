"""The ignore rules: the player's texts (article text) stay out of git; the training log is
shared, so training/ must not be ignored. Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ignore_lines():
    with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


class IgnoreRules(unittest.TestCase):
    def test_player_texts_files_are_ignored(self):
        self.assertIn("*.player-texts.json", ignore_lines())

    def test_training_folder_is_not_ignored_so_the_log_can_be_shared(self):
        self.assertFalse(any(line.rstrip("/") == "training" for line in ignore_lines()))

    def test_practice_comparison_and_puzzle_folders_stay_ignored(self):
        for name in ("practice*/", "comparison*/", "puzzles/", "news/", "cache/", ".env"):
            self.assertIn(name, ignore_lines())

    def test_the_single_folder_lines_it_replaces_are_gone(self):
        for name in ("practice/", "practice2/", "practice3/", "practice4/", "practice5/", "practice6/",
                     "practice7/", "practice3_rebuilt/", "comparison/"):
            self.assertNotIn(name, ignore_lines())


if __name__ == "__main__":
    unittest.main()
