"""Tests for learn.py with a fake Gemini (no network). Run: python3 -m unittest discover -s tests -v"""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import creator  # noqa: E402
import learn  # noqa: E402

DATE = "2026-12-23"


def word(wid, answer, clue, topic, wtype, title="Headline about the news"):
    return {"id": wid, "answer": answer, "clue": clue, "topic": topic, "direction": "across",
            "row": 1, "col": 1,
            "source": {"title": title, "url": "https://example.com/a", "published_date": DATE}}


def make_round(out, plays, types=None):
    """A saved round: puzzle with plays, and details. Words 1A..3A."""
    words = [word("1A", "CATS", "Pets in a story", "sports", "article_only"),
             word("2A", "DOGS", "Loyal animals here", "entertainment", "headline"),
             word("3A", "BIRD", "Flying creature", "current_affairs", "headline")]
    puzzle = {"puzzle_id": "creator-" + DATE, "news_date": DATE, "words": words, "plays": plays}
    details = {"predicted_scores": {f: 4.0 for f in creator.FANS},
               "word_types": types or {"1A": "article_only", "2A": "headline", "3A": "headline"},
               "gemini": {"requests": 7}}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{DATE}.json"), "w", encoding="utf-8") as f:
        json.dump(puzzle, f)
    with open(os.path.join(out, f"{DATE}.details.json"), "w", encoding="utf-8") as f:
        json.dump(details, f)


def play(persona, attempts):
    solved = sum(1 for a in attempts if a["guess"] == {"1A": "CATS", "2A": "DOGS", "3A": "BIRD"}[a["word"]])
    return {"persona": persona, "attempts": attempts, "gave_up": False, "words_solved": solved}


def save_new_memory(out, article_chance=None):
    """Round 0. article_chance (optional) sets every fan's chance for article_only words."""
    memory = learn.new_memory()
    if article_chance is not None:
        for fan in creator.FANS:
            for topic in creator.TOPICS:
                memory["chances"][fan][topic]["article_only"] = article_chance
    learn.save_memory(out, memory, round_no=0)
    return memory


class FakeLearnGemini:
    """Answers the learner's prompts. Tip prompts return a tip (or 'clue was fine'); the rule
    check keeps every tip unless its text is in reject_texts."""

    def __init__(self, tips=None, reject_texts=(), fine=False):
        self.tips = list(tips or [])
        self.reject_texts = set(reject_texts)
        self.fine = fine
        self.calls = []

    def __call__(self, prompt, stage="", topic=""):
        self.calls.append((stage, prompt))
        if "A crossword clue was solved wrongly" in prompt:
            if self.fine or not self.tips:
                return {"verdict": "clue was fine"}
            return {"verdict": "tip", "tip": self.tips.pop(0)}
        if "Check each TIP below" in prompt:
            results = []
            for line in prompt.split("TIPS:\n")[1].split("\n\n")[0].split("\n"):
                i, rest = line.split(". ", 1)
                text = rest.split("] ", 1)[1]
                verdict = "reject" if text in self.reject_texts else "keep"
                results.append({"i": int(i), "verdict": verdict,
                                "reason": "breaks rule 2" if verdict == "reject" else ""})
            return {"results": results}
        raise AssertionError("unknown prompt")


class Guardrail1LockTheCore(unittest.TestCase):
    def test_only_memory_copies_and_log_can_be_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ("creator.py", "check_puzzle.py", "sample_puzzle.json", "player.py",
                        "../creator.py", "memory_round_x.json", "puzzle.json", "memory.json.bak"):
                with self.assertRaises(ValueError, msg=bad):
                    learn.write_file(tmp, bad, {})
            for good in ("memory.json", "memory_round_3.json", "log.json", "log.md"):
                learn.write_file(tmp, good, {} if good.endswith(".json") else "x")
                self.assertTrue(os.path.exists(os.path.join(tmp, good)))

    def test_a_round_writes_only_memory_copies_and_log_and_leaves_the_rules_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "DOGS"}])])
            save_new_memory(tmp)
            before_names = set(os.listdir(tmp))
            rules_before = creator.fixed_rules_hash()
            learn.learn_round(tmp, 1, DATE, FakeLearnGemini())
            new = set(os.listdir(tmp)) - before_names
            self.assertEqual(new, {"memory_round_1.json", "log.json", "log.md"})
            self.assertEqual(creator.fixed_rules_hash(), rules_before)

    def test_fixed_rules_hash_changes_when_a_rule_changes(self):
        before = creator.fixed_rules_hash()
        self.assertEqual(before, creator.fixed_rules_hash())
        with mock.patch.object(creator, "JUDGE_RULES", creator.JUDGE_RULES + " Be kind."):
            self.assertNotEqual(before, creator.fixed_rules_hash())

    def test_a_changed_rule_stops_learning_before_anything_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            save_new_memory(tmp)
            original = learn.guard_now()
            changed = dict(original, fixed_rules_sha256="0" * 64)
            with mock.patch.object(learn, "guard_now", side_effect=[original, changed]):
                with self.assertRaises(learn.GuardError):
                    learn.learn_round(tmp, 1, DATE, FakeLearnGemini())
            self.assertFalse(os.path.exists(os.path.join(tmp, "memory_round_1.json")))
            self.assertEqual(learn.read_memory(os.path.join(tmp, "memory.json"))["rounds_done"], 0)

    def test_the_rules_are_not_editable_by_learning(self):
        # learn.py has no function that writes creator.py or the rule texts
        self.assertFalse(hasattr(learn, "write_rules"))
        self.assertFalse(hasattr(learn, "set_rule"))


class Guardrail2TipsChecked(unittest.TestCase):
    PUZZLE = {"words": [word("1A", "CATS", "Pets in a story", "sports", "article_only",
                             title="Leeds Rovers win the match")]}

    def test_bad_tip_use_simple_dictionary_meanings_is_rejected_by_code(self):
        self.assertIn("dictionary", learn.code_problem("Use simple dictionary meanings"))

    def test_a_tip_that_mentions_wordplay_is_rejected_by_code(self):
        self.assertIn("wordplay", learn.code_problem("Use cryptic wordplay in the clue"))
        self.assertIn("wordplay", learn.code_problem("Hide an anagram in the clue"))

    def test_tips_about_fans_personas_or_what_someone_has_read_are_rejected_by_code(self):
        for tip in ["Fans should read the headline first", "Readers like short clues here",
                    "Give the reader a clear fact", "Write for each persona in turn",
                    "Anything someone reads should be clear", "Make it match what they have read"]:
            self.assertIn("fan, a persona", learn.code_problem(tip), tip)

    def test_the_word_reading_about_the_surface_of_a_clue_is_allowed(self):
        self.assertIsNone(learn.code_problem("Make the surface reading of the clue natural"))

    def test_a_tip_with_a_puzzle_answer_or_name_is_rejected_by_code(self):
        answers, names = learn.puzzle_terms(self.PUZZLE)
        self.assertIn("answer CATS", learn.code_problem("Name the pet called CATS here",
                                                        answers, names))
        self.assertIn("name Leeds", learn.code_problem("Name the club Leeds in the clue",
                                                       answers, names))
        self.assertIn("name Rovers", learn.code_problem("Name the club rovers in the clue",
                                                        answers, names))

    def test_puzzle_terms_are_the_answers_and_the_capitalised_names(self):
        answers, names = learn.puzzle_terms(self.PUZZLE)
        self.assertEqual(answers, ["CATS"])
        self.assertIn("Leeds", names)
        self.assertNotIn("The", names)

    def test_good_tip_passes_code(self):
        answers, names = learn.puzzle_terms(self.PUZZLE)
        self.assertIsNone(learn.code_problem("Give the event and the date in the clue",
                                             answers, names))

    def test_rule_check_sees_all_tips_together_and_rejects_a_tip_that_breaks_a_rule(self):
        fake = FakeLearnGemini(reject_texts={"Write the clue in plain words"})
        items = [{"text": "Write the clue in plain words", "topic": "sports", "origin": "existing",
                  "round": 1, "backed_by": 2},
                 {"text": "Give the event and the date in the clue", "topic": "sports",
                  "origin": "new", "round": 2, "backed_by": 1}]
        kept, rejected, calls = learn.vet(items, self.PUZZLE, fake)
        self.assertEqual([k["text"] for k in kept], ["Give the event and the date in the clue"])
        self.assertEqual(rejected[0]["text"], "Write the clue in plain words")
        self.assertIn("rule check", rejected[0]["reason"])
        self.assertEqual(calls, 1)
        review = [p for s, p in fake.calls if s == "learn-review"]
        self.assertEqual(len(review), 1)
        self.assertIn("Write the clue in plain words", review[0])
        self.assertIn("Give the event and the date in the clue", review[0])

    def test_a_fan_tip_is_rejected_by_code_without_reaching_gemini(self):
        fake = FakeLearnGemini()
        kept, rejected, calls = learn.vet(
            [{"text": "Fans should read the headline first", "topic": "sports", "origin": "new",
              "round": 1, "backed_by": 2}], self.PUZZLE, fake)
        self.assertEqual(kept, [])
        self.assertIn("fan", rejected[0]["reason"])
        self.assertEqual(calls, 0)

    def test_dictionary_tip_is_rejected_and_logged_without_reaching_gemini(self):
        fake = FakeLearnGemini()
        kept, rejected, calls = learn.vet(
            [{"text": "Use simple dictionary meanings", "topic": "sports", "origin": "new",
              "round": 1, "backed_by": 1}], self.PUZZLE, fake)
        self.assertEqual(kept, [])
        self.assertIn("dictionary", rejected[0]["reason"])
        self.assertEqual(calls, 0)
        self.assertEqual(fake.calls, [])

    def test_a_tip_the_rule_check_does_not_answer_is_rejected(self):
        class Silent(FakeLearnGemini):
            def __call__(self, prompt, stage="", topic=""):
                return {"results": []}
        kept, rejected, _ = learn.vet(
            [{"text": "Give the event and the date in the clue", "topic": "sports",
              "origin": "new", "round": 1, "backed_by": 1}], self.PUZZLE, Silent())
        self.assertEqual(kept, [])
        self.assertIn("no verdict", rejected[0]["reason"])

    def test_at_most_five_tips_per_topic_and_the_least_backed_goes_first(self):
        items = [{"text": f"tip {i}", "topic": "sports", "round": i, "backed_by": b}
                 for i, b in enumerate([3, 1, 2, 3, 2, 1])]
        kept, removed = learn.cap_per_topic(items)
        self.assertEqual(len(kept), learn.MAX_TIPS_PER_TOPIC)
        self.assertEqual(len(removed), 1)
        self.assertIn("fewest misses", removed[0]["reason"])
        self.assertEqual(removed[0]["backed_by"], 1)
        self.assertEqual(removed[0]["round"], 1)       # of the two 1s, the oldest one goes

    def test_at_most_two_new_tips_per_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "DOGS"},
                                                 {"word": "2A", "guess": "CATS"},
                                                 {"word": "3A", "guess": "CATS"}]),
                             play("entertainment_fan", [{"word": "1A", "guess": "DOGS"},
                                                        {"word": "2A", "guess": "CATS"},
                                                        {"word": "3A", "guess": "CATS"}])])
            save_new_memory(tmp, article_chance=0.9)       # 1A counts as a clue problem too
            fake = FakeLearnGemini(tips=["Name the event and its date clearly",
                                         "Add one specific number from the story",
                                         "Say who did what in one short clause"])
            entry = learn.learn_round(tmp, 1, DATE, fake)
            self.assertEqual(len(entry["tips_added"]), learn.TIPS_PER_ROUND)
            self.assertTrue(any("more than 2 new tips" in t["reason"]
                                for t in entry["tips_rejected"]))

    def test_bad_tip_from_a_clue_problem_is_logged_as_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": "CATS"}]),
                             play("entertainment_fan", [{"word": "2A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini(
                tips=["Use simple dictionary meanings"]))
            self.assertEqual(entry["tips_added"], [])
            self.assertIn("dictionary", entry["tips_rejected"][0]["reason"])
            mem = learn.read_memory(os.path.join(tmp, "memory.json"))
            self.assertEqual(mem["tips"]["entertainment"], [])


class Guardrail3SaveEveryVersion(unittest.TestCase):
    def test_round_zero_is_saved_with_the_guard_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            save_new_memory(tmp)
            self.assertTrue(os.path.exists(os.path.join(tmp, "memory_round_0.json")))
            mem = learn.read_memory(os.path.join(tmp, "memory_round_0.json"))
            self.assertEqual(mem["guard"], learn.guard_now())

    def test_each_round_saves_a_copy_and_the_log_has_both_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini())
            self.assertTrue(os.path.exists(os.path.join(tmp, "memory_round_1.json")))
            self.assertEqual(entry["hashes"]["fixed_rules_sha256"], creator.fixed_rules_hash())
            self.assertIn("player_sha256", entry["hashes"])
            with open(os.path.join(tmp, "log.json"), encoding="utf-8") as f:
                log = json.load(f)
            self.assertEqual(log[0]["hashes"], entry["hashes"])
            with open(os.path.join(tmp, "log.md"), encoding="utf-8") as f:
                md = f.read()
            self.assertIn("Round 1", md)
            self.assertIn("Predicted vs real", md)

    def test_the_log_entry_has_predicted_and_real_scores_and_the_gemini_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini())
            self.assertEqual(entry["predicted_scores"], {f: 4.0 for f in creator.FANS})
            self.assertEqual(entry["real_scores"]["sports_fan"], 1)
            self.assertIn("gemini_calls_learn", entry)
            self.assertEqual(entry["gemini_requests_creator"], 7)

    def test_rounds_must_run_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            save_new_memory(tmp)
            with self.assertRaises(learn.GuardError):
                learn.learn_round(tmp, 2, DATE, FakeLearnGemini())


class LearningRules(unittest.TestCase):
    def test_a_word_counts_once_and_is_right_if_solved_in_the_end(self):
        puzzle = {"words": [word("1A", "CATS", "c", "sports", "article_only")]}
        details = {"word_types": {"1A": "article_only"}}
        plays = [play("sports_fan", [{"word": "1A", "guess": "DOGS"}, {"word": "1A", "guess": "CATS"}])]
        puzzle["plays"] = plays
        outs = learn.outcomes(puzzle, details, plays)
        self.assertEqual(len(outs), 1)
        self.assertTrue(outs[0]["right"])

    def test_words_never_tried_change_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            memory = save_new_memory(tmp)
            learn.learn_round(tmp, 1, DATE, FakeLearnGemini())
            mem = learn.read_memory(os.path.join(tmp, "memory.json"))
            # 1A is a sports article_only word: only that box moves
            self.assertEqual(mem["counts"]["sports_fan"]["sports"]["article_only"], {"right": 1, "tried": 1})
            self.assertEqual(mem["counts"]["sports_fan"]["sports"]["headline"],
                             memory["counts"]["sports_fan"]["sports"]["headline"])
            self.assertEqual(mem["counts"]["sports_fan"]["entertainment"],
                             memory["counts"]["sports_fan"]["entertainment"])
            self.assertEqual(mem["counts"]["entertainment_fan"], memory["counts"]["entertainment_fan"])

    def test_chance_uses_two_pretend_tries_at_the_fans_average_for_that_kind(self):
        counts = learn.new_memory()["counts"]
        self.assertEqual(learn.chances_of(counts)["sports_fan"]["sports"]["headline"], 0.5)
        # sports_fan: headline right 2 of 3 in sports. Headline average for this fan is
        # (2 + 1) / (3 + 2) = 0.6, so the box is (2 + 2 * 0.6) / (3 + 2) = 0.64
        counts["sports_fan"]["sports"]["headline"] = {"right": 2, "tried": 3}
        self.assertAlmostEqual(learn.chances_of(counts)["sports_fan"]["sports"]["headline"],
                               0.64, places=4)
        # the other topic's box of the same kind uses the same average: (0 + 1.2) / 2 = 0.6
        self.assertAlmostEqual(learn.chances_of(counts)["sports_fan"]["entertainment"]["headline"],
                               0.6, places=4)
        # another fan's average is not used
        self.assertAlmostEqual(learn.chances_of(counts)["entertainment_fan"]["sports"]["headline"],
                               0.5, places=4)

    def test_average_is_per_kind_so_article_plays_do_not_move_headline_boxes(self):
        counts = learn.new_memory()["counts"]
        counts["sports_fan"]["sports"]["article_only"] = {"right": 0, "tried": 4}
        chances = learn.chances_of(counts)
        # article average (0 + 1) / (4 + 2) = 1/6; box (0 + 2/6) / (4 + 2)
        self.assertAlmostEqual(chances["sports_fan"]["sports"]["article_only"], 0.0556, places=4)
        self.assertAlmostEqual(chances["sports_fan"]["sports"]["headline"], 0.5, places=4)

    def test_there_are_18_empty_boxes_and_every_chance_starts_at_a_half(self):
        memory = learn.new_memory()
        boxes = [(f, t, ty) for f in creator.FANS for t in creator.TOPICS for ty in learn.TYPES]
        self.assertEqual(len(boxes), 18)
        for f, t, ty in boxes:
            self.assertEqual(memory["counts"][f][t][ty], {"right": 0, "tried": 0})
            self.assertEqual(memory["chances"][f][t][ty], 0.5)

    def test_a_word_counts_in_its_own_topic_box_only(self):
        puzzle = {"words": [word("1A", "CATS", "c", "entertainment", "headline")]}
        details = {"word_types": {"1A": "headline"}}
        plays = [play("entertainment_fan", [{"word": "1A", "guess": "CATS"}])]
        memory = learn.new_memory()
        learn.count_outcomes(memory["counts"], learn.outcomes(puzzle, details, plays))
        self.assertEqual(memory["counts"]["entertainment_fan"]["entertainment"]["headline"],
                         {"right": 1, "tried": 1})
        self.assertEqual(memory["counts"]["entertainment_fan"]["sports"]["headline"],
                         {"right": 0, "tried": 0})

    def test_other_topic_word_counts_under_its_article_topic(self):
        puzzle = {"words": [word("1A", "CATS", "c", "other", "headline")]}
        details = {"word_types": {"1A": "headline"},
                   "pool": [{"answer": "CATS", "article_id": "a7"}]}
        plays = [play("sports_fan", [{"word": "1A", "guess": "CATS"}])]
        outs = learn.outcomes(puzzle, details, plays, news_topics={"a7": "sports"})
        self.assertEqual(outs[0]["topic"], "sports")

    def test_log_lists_all_18_boxes_each_round(self):
        entry = {"round": 1, "news_date": DATE, "predicted_scores": {f: 4.0 for f in creator.FANS},
                 "real_scores": {f: 4 for f in creator.FANS}, "misses": [], "clue_notes": [],
                 "chances_before": learn.new_memory()["chances"],
                 "chances_after": learn.new_memory()["chances"], "tips_added": [],
                 "tips_rejected": [], "tips_removed": [], "gemini_calls_learn": 0,
                 "gemini_requests_creator": 0,
                 "hashes": {"fixed_rules_sha256": "x", "player_sha256": "y"}}
        md = learn.markdown([entry])
        box_lines = [l for l in md.splitlines() if l.startswith("- ") and " -> " in l]
        self.assertEqual(len(box_lines), 18)
        self.assertIn("- sports_fan sports headline: 0.5 -> 0.5", md)

    def test_reasons_for_misses(self):
        self.assertEqual(learn.reason_for_miss({"type": "article_only"}, 0.65), "clue problem")
        self.assertEqual(learn.reason_for_miss({"type": "article_only"}, 0.64), "probably not read")
        self.assertEqual(learn.reason_for_miss({"type": "headline"}, 0.1), "clue problem")
        self.assertEqual(learn.reason_for_miss({"type": "headline", "guess": ""}, 0.1),
                         "no valid guess")
        self.assertEqual(learn.reason_for_miss({"type": "article_only", "guess": ""}, 0.9),
                         "no valid guess")

    def test_article_miss_uses_the_chance_before_the_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "DOGS"}]),
                             play("entertainment_fan", [{"word": "1A", "guess": "DOGS"}])])
            save_new_memory(tmp, article_chance=0.7)
            fake = FakeLearnGemini(fine=True)
            entry = learn.learn_round(tmp, 1, DATE, fake)
            self.assertEqual(entry["misses"][0]["reason"], "clue problem")
            self.assertTrue(any(s == "learn-tip" for s, _ in fake.calls))

    def test_low_chance_article_miss_is_not_read_and_sends_no_tip(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "DOGS"}])])
            save_new_memory(tmp)
            fake = FakeLearnGemini()
            entry = learn.learn_round(tmp, 1, DATE, fake)
            self.assertEqual(entry["misses"][0]["reason"], "probably not read")
            self.assertFalse(any(s == "learn-tip" for s, _ in fake.calls))

    def test_clue_was_fine_adds_no_tip(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": "CATS"}]),
                             play("entertainment_fan", [{"word": "2A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini(fine=True))
            self.assertEqual(entry["tips_added"], [])
            self.assertEqual(entry["clue_notes"][0]["note"], "clue was fine")

    def test_a_single_clue_problem_miss_sends_no_tip_and_is_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": "CATS"}])])
            save_new_memory(tmp)
            fake = FakeLearnGemini(tips=["Give the event and the date in the clue"])
            entry = learn.learn_round(tmp, 1, DATE, fake)
            self.assertFalse(any(s == "learn-tip" for s, _ in fake.calls))
            self.assertEqual(entry["tips_added"], [])
            self.assertEqual(entry["clue_notes"][0]["note"], "single miss, no tip")

    def test_an_empty_last_guess_is_no_valid_guess_and_sends_no_tip(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": ""}]),
                             play("entertainment_fan", [{"word": "2A", "guess": ""}])])
            save_new_memory(tmp)
            fake = FakeLearnGemini()
            entry = learn.learn_round(tmp, 1, DATE, fake)
            self.assertEqual([m["reason"] for m in entry["misses"]], ["no valid guess"] * 2)
            self.assertFalse(any(s == "learn-tip" for s, _ in fake.calls))
            self.assertEqual(entry["clue_notes"][0]["note"], "no valid guess, no tip")
            self.assertIn("no valid guess", learn.markdown([entry]))

    def test_one_tip_is_asked_per_word_not_per_fan(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": "CATS"}]),
                             play("entertainment_fan", [{"word": "2A", "guess": "CATS"}]),
                             play("current_affairs_fan", [{"word": "2A", "guess": "CATS"}])])
            save_new_memory(tmp)
            fake = FakeLearnGemini(fine=True)
            learn.learn_round(tmp, 1, DATE, fake)
            tip_prompts = [p for s, p in fake.calls if s == "learn-tip"]
            self.assertEqual(len(tip_prompts), 1)
            self.assertIn("WRONG GUESSES: CATS, CATS, CATS", tip_prompts[0])

    def test_tip_prompt_says_a_miss_can_be_chance_and_that_a_fine_clue_is_fine(self):
        self.assertIn("A miss can happen by chance. If the clue is clear, say the clue was fine.",
                      learn.TIP_PROMPT)

    def test_a_good_tip_is_kept_in_memory_with_its_round_and_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "2A", "guess": "CATS"}]),
                             play("entertainment_fan", [{"word": "2A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini(
                tips=["Give the event and the date in the clue"]))
            self.assertEqual(len(entry["tips_added"]), 1)
            mem = learn.read_memory(os.path.join(tmp, "memory.json"))
            self.assertEqual(mem["tips"]["entertainment"][0]["text"],
                             "Give the event and the date in the clue")
            self.assertEqual(mem["tips"]["entertainment"][0]["round"], 1)
            self.assertEqual(mem["rounds_done"], 1)

    def test_least_tried_box_uses_topic_and_type(self):
        memory = learn.new_memory()
        self.assertEqual(learn.least_tried_box(memory), ("sports", "headline"))
        for f in creator.FANS:
            for topic in creator.TOPICS:
                memory["counts"][f][topic]["headline"]["tried"] = 9
        self.assertEqual(learn.least_tried_box(memory), ("sports", "article_only"))
        # one box is the least tried once every other box has been tried
        for f in creator.FANS:
            for topic in creator.TOPICS:
                for t in learn.TYPES:
                    memory["counts"][f][topic][t]["tried"] = 9
        memory["counts"]["sports_fan"]["current_affairs"]["article_only"]["tried"] = 1
        self.assertEqual(learn.least_tried_box(memory), ("current_affairs", "article_only"))


class CreatorChangesInLog(unittest.TestCase):
    """The log says what the creator changed each round: the 3 boxes that changed most, the tips
    added (or none), the box preferred next, and the headline/article mix of the puzzle."""

    def test_the_round_entry_and_memory_agree_on_the_preferred_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini(fine=True))
            after = learn.read_memory(os.path.join(tmp, learn.MEMORY_NAME))
        cc = entry["creator_changes"]
        self.assertEqual(cc["tips_added"], [])                               # "none" in the log
        self.assertEqual(cc["prefer_next"],
                         dict(zip(("topic", "type"), learn.least_tried_box(after))))
        self.assertLessEqual(len(cc["biggest_changes"]), 3)

    def test_the_mix_counts_the_headline_and_article_words_of_the_puzzle(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_round(tmp, [play("sports_fan", [{"word": "1A", "guess": "CATS"}])])
            save_new_memory(tmp)
            entry = learn.learn_round(tmp, 1, DATE, FakeLearnGemini(fine=True))
        mix = entry["creator_changes"]["mix"]
        self.assertEqual(mix["sports"], {"headline": 0, "article_only": 1})
        self.assertEqual(mix["entertainment"], {"headline": 1, "article_only": 0})
        self.assertEqual(mix["current_affairs"], {"headline": 1, "article_only": 0})

    def test_biggest_changes_are_the_three_largest_in_order(self):
        before = learn.new_memory()["chances"]
        after = json.loads(json.dumps(before))
        after["sports_fan"]["sports"]["headline"] = 0.9               # +0.4
        after["entertainment_fan"]["sports"]["article_only"] = 0.1    # -0.4 (tie: fan order)
        after["sports_fan"]["current_affairs"]["headline"] = 0.3      # -0.2
        after["current_affairs_fan"]["entertainment"]["headline"] = 0.55   # +0.05
        rows = learn.biggest_changes(before, after)
        self.assertEqual([(r["fan"], r["topic"], r["type"]) for r in rows],
                         [("sports_fan", "sports", "headline"),
                          ("entertainment_fan", "sports", "article_only"),
                          ("sports_fan", "current_affairs", "headline")])
        self.assertEqual(rows[0]["before"], 0.5)
        self.assertEqual(rows[0]["after"], 0.9)

    def test_no_change_gives_no_rows(self):
        before = learn.new_memory()["chances"]
        self.assertEqual(learn.biggest_changes(before, before), [])

    def test_the_log_markdown_has_the_creator_section(self):
        entry = {"round": 1, "news_date": DATE, "predicted_scores": {f: 4.0 for f in creator.FANS},
                 "real_scores": {f: 4 for f in creator.FANS}, "misses": [], "clue_notes": [],
                 "chances_before": learn.new_memory()["chances"],
                 "chances_after": learn.new_memory()["chances"], "tips_added": [],
                 "tips_rejected": [], "tips_removed": [], "gemini_calls_learn": 0,
                 "gemini_requests_creator": 0,
                 "hashes": {"fixed_rules_sha256": "x", "player_sha256": "y"},
                 "creator_changes": {
                     "biggest_changes": [{"fan": "sports_fan", "topic": "sports", "type": "headline",
                                          "before": 0.5, "after": 0.9, "change": 0.4}],
                     "tips_added": [], "prefer_next": {"topic": "current_affairs", "type": "article_only"},
                     "mix": {"sports": {"headline": 0, "article_only": 1},
                             "entertainment": {"headline": 1, "article_only": 0},
                             "current_affairs": {"headline": 1, "article_only": 0}}}}
        md = learn.markdown([entry])
        self.assertIn("What the creator changed:", md)
        self.assertIn("- sports_fan sports headline: 0.5 -> 0.9 (change +0.4)", md)
        self.assertIn("- Tips added: none", md)
        self.assertIn("- Box preferred next round: current_affairs article_only", md)
        self.assertIn("- Headline/article mix in this puzzle: sports: 0 headline, 1 article_only; "
                      "entertainment: 1 headline, 0 article_only; current_affairs: 1 headline, "
                      "0 article_only", md)


if __name__ == "__main__":
    unittest.main()
