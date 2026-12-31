"""Unit tests for grid.py. Run: python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import grid  # noqa: E402

POOL = ("TRAILER WICKET ALBUM BUDGET MEDAL MERGER ACTOR SINGER PLANET ORANGE "
        "BRIDGE CASTLE DRIVER FOREST GARDEN HAMMER JACKET KETTLE LADDER MARKET "
        "NATION OYSTER PARADE RIBBON SADDLE TUNNEL VELVET WINDOW YELLOW ZIPPER").split()


def runs_match_words(rows, words):
    """Independent check: every 2+ letter run in the grid is a listed word, and vice versa."""
    size = len(rows)
    at = lambda r, c: rows[r][c] if 0 <= r < size and 0 <= c < size else "#"
    found = set()
    for r in range(size):
        for c in range(size):
            if at(r, c) == "#":
                continue
            for name, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    w, y, x = "", r, c
                    while at(y, x) != "#":
                        w += at(y, x)
                        y, x = y + dr, x + dc
                    found.add((name, r + 1, c + 1, w))
    listed = {(w["direction"], w["row"], w["col"], w["answer"]) for w in words}
    return found == listed


class CleanWords(unittest.TestCase):
    def test_uppercases_dedupes_and_drops_bad_words(self):
        raw = ["album", "ALBUM", "Ab", "toolongwordhere", "two words", "dog-house",
               "R2D2", "", "medal", "  ", "Actor"]
        self.assertEqual(grid.clean_words(raw), ["ALBUM", "MEDAL", "ACTOR"])

    def test_length_limits(self):
        self.assertEqual(grid.clean_words(["AB", "CAT", "NINELETTR", "TENLETTERS"]),
                         ["NINELETTR", "CAT"])  # 4+ letters first

    def test_four_letter_words_come_first(self):
        self.assertEqual(grid.clean_words(["CAT", "HOUSE", "DOG", "PLANET"]),
                         ["HOUSE", "PLANET", "CAT", "DOG"])


class Numbering(unittest.TestCase):
    def test_numbers_follow_reading_order_like_checker(self):
        g = [[None] * 9 for _ in range(9)]
        # CAT across at row 1 col 1; CAR down from C at row 1 col 1
        for i, ch in enumerate("CAT"):
            g[0][i] = ch
        for i, ch in enumerate("CAR"):
            g[i][0] = ch
        entries = grid._entries(g)
        ids = {(e["id"], e["answer"]) for e in entries}
        self.assertEqual(ids, {("1A", "CAT"), ("1D", "CAR")})


class BuildGrid(unittest.TestCase):
    def test_exactly_eight_words_and_valid_grid(self):
        for seed in range(10):
            result = grid.build_grid(POOL, seed=seed)
            rows = result["grid"]
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(len(r) == 9 for r in rows))
            self.assertEqual(len(result["words"]), 8)
            self.assertTrue(runs_match_words(rows, result["words"]), f"seed {seed}")

    def test_same_seed_same_result(self):
        a = grid.build_grid(POOL, seed=7)
        b = grid.build_grid(POOL, seed=7)
        self.assertEqual(a, b)

    def test_too_few_words_raises(self):
        with self.assertRaises(grid.GridError):
            grid.build_grid(POOL[:5], seed=1)

    def test_impossible_input_raises_not_broken_grid(self):
        # Words that cannot all cross each other on a 9x9 grid
        words = ["QQQQQQQQ", "ZZZZZZZZ", "XXXXXXXX", "JJJJJJJJ",
                 "KKKKKKKK", "VVVVVVVV", "WWWWWWWW", "YYYYYYYY"]
        with self.assertRaises(grid.GridError):
            grid.build_grid(words, seed=1, max_attempts=3, node_budget=20)


if __name__ == "__main__":
    unittest.main()
