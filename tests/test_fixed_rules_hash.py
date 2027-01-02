"""The fixed-rules hash covers every fixed rule, word limit, grid search setting and check pattern:
changing any one of them changes the hash (so learning stops). Timing settings are left out.
Run: python3 -m unittest discover -s tests -v"""
import os
import re
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402

# every fixed rule text, word limit, grid setting and check pattern named in the hash
FIXED = [
    "ANSWER_RULES", "JUDGE_RULES", "SOLVE_RULES", "OPENBOOK_RULES", "REWRITE_RULES",
    "TOPICS", "FANS", "ANSWERS_PER_TOPIC", "ASK_PER_TYPE", "MIN_PER_TYPE", "MAX_WORD_ROUNDS",
    "CHECK_BATCH", "REQUEST_LIMIT", "FAILURE_LIMIT", "COPY_WORDS", "WORDS_IN_GRID", "TARGET_SCORE",
    "DEFAULT_CHANCE", "MAX_QUOTES", "MAX_CLUE_WORDS", "OPENING_PARAGRAPHS",
    "SENTENCES_PER_PARAGRAPH", "SOURCES", "MIN_PRIMARY_ARTICLES", "PUBLIC_PERSON", "KINDS",
    "BANNED_KINDS", "MONTHS_AND_DAYS", "SENTENCE_END", "GRID_ATTEMPTS", "MAX_SEEDS", "GRID_TARGET",
    "SENSITIVE", "DEATH_VIOLENCE", "META_WORDS", "BLANK", "NUMBER", "NAME_WORD",
]
# settings that change speed or retries only: not in the hash
TIMING = ["LONG_WAITS", "SHORT_WAIT", "TIMEOUT_SECONDS", "MIN_GAP_SECONDS", "MAX_RETRIES"]


def changed(value):
    """A different value of the same kind, so the hash must change."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 0.25
    if isinstance(value, str):
        return value + " changed"
    if isinstance(value, re.Pattern):
        return re.compile(value.pattern + "x")
    if isinstance(value, dict):
        return dict(value, zzz=1)
    if isinstance(value, (set, frozenset)):
        return set(value) | {"zzz"}
    if isinstance(value, tuple):
        return value + ("zzz",)
    if isinstance(value, list):
        return value + ["zzz"]
    raise TypeError(f"no test value for {type(value)}")


class FixedRulesHash(unittest.TestCase):
    def test_changing_any_one_fixed_setting_changes_the_hash(self):
        base = creator.fixed_rules_hash()
        for name in FIXED:
            original = getattr(creator, name)
            with mock.patch.object(creator, name, changed(original)):
                self.assertNotEqual(creator.fixed_rules_hash(), base, f"{name} is not in the hash")
        self.assertEqual(creator.fixed_rules_hash(), base)       # restored after each patch

    def test_the_named_settings_are_in_the_hash(self):
        for name in ("OPENBOOK_RULES", "DEATH_VIOLENCE", "MAX_SEEDS", "GRID_TARGET", "GRID_ATTEMPTS",
                     "MAX_CLUE_WORDS"):
            self.assertIn(name, FIXED)

    def test_timing_settings_do_not_change_the_hash(self):
        base = creator.fixed_rules_hash()
        for name in TIMING:
            if not hasattr(creator, name):
                continue
            with mock.patch.object(creator, name, changed(getattr(creator, name))):
                self.assertEqual(creator.fixed_rules_hash(), base, f"{name} should not be in the hash")


if __name__ == "__main__":
    unittest.main()
