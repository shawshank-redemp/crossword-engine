"""The player is locked: its code, prompts and settings must match player.lock.json.
If any of these change, these tests fail. Run: python3 -m unittest discover -s tests -v"""
import hashlib
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import player  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PlayerLock(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "player.lock.json"), encoding="utf-8") as f:
            self.lock = json.load(f)

    def test_player_file_is_unchanged(self):
        with open(os.path.join(ROOT, "player.py"), "rb") as f:
            self.assertEqual(sha(f.read()), self.lock["player_py_sha256"])

    def test_prompts_are_unchanged(self):
        with_list = player.prompt_for("Club", 5, "_____", ["Headline: x\nText."],
                                      ["LEEDS", "DERBY", "STOKE"])
        without = player.prompt_for("Club", 5, "_____", ["Headline: x\nText."], [])
        self.assertEqual(sha(with_list.encode()), self.lock["prompt_with_list_sha256"])
        self.assertEqual(sha(without.encode()), self.lock["prompt_without_list_sha256"])

    def test_settings_are_unchanged(self):
        settings = {"model": player.MODEL, "seed": player.SEED, "temperature": 0,
                    "timeout_seconds": player.TIMEOUT_SECONDS,
                    "piece_sentences": player.PIECE_SENTENCES, "top_pieces": player.TOP_PIECES,
                    "headline_hits": player.HEADLINE_HITS,
                    "min_list": player.MIN_LIST, "personas": player.PERSONAS,
                    "common_words": sorted(player.COMMON_WORDS),
                    "word_kinds_cells": player.WORD_CELLS,
                    "max_reply_tokens": player.MAX_REPLY_TOKENS,
                    "timeout_tries": player.TIMEOUT_TRIES}
        self.assertEqual(json.loads(json.dumps(settings)), self.lock["settings"])
        self.assertEqual(sha(json.dumps(settings, sort_keys=True).encode()),
                         self.lock["settings_sha256"])


if __name__ == "__main__":
    unittest.main()
