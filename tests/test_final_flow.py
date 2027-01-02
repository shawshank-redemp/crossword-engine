"""A final run from start to end, then a comparison on its output. Gemini is faked (words, judge,
solve and open-book replies), and the player is faked (it gives each fan one correct guess). The
grid is built by the real grid code, and no news is read from the real news folder.
Run: python3 -m unittest discover -s tests -v"""
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import check_puzzle  # noqa: E402
import creator  # noqa: E402
import learn  # noqa: E402
import player  # noqa: E402
import run  # noqa: E402

DATE = "2026-12-23"
WORDS = {
    "sports": ["RACKET", "GOALIE", "SPRINT", "BASKET", "PADDLE", "TACKLE", "ROWING", "FENCER",
               "CRICKET", "HURDLE", "BOWLER", "SKIPPER"],
    "entertainment": ["MOVIE", "ACTOR", "SINGER", "THEATRE", "CINEMA", "ORCHESTRA", "BALLET",
                      "SONATA", "PLAYLIST", "TRAILER", "STUDIO", "DRAMA"],
    "current_affairs": ["BUDGET", "COUNCIL", "TARIFF", "VOTE", "MINISTER", "TREATY", "ECONOMY",
                        "INQUIRY", "SUMMIT", "REFORM", "PARLIAMENT", "MERGER"],
}
CLUE = {(topic, w): f"Made-up clue number {k}"
        for k, (topic, w) in enumerate((t, w) for t in WORDS for w in WORDS[t])}
ITEM = re.compile(r"ITEM i=(\d+) (?:article_id=\S+ )?CLUE: (.*?) (?:ANSWER|LETTERS): ")


def sentence(topic):
    numbers = " ".join(str(n) for n in range(40))
    return ("Today's report says " + " and ".join(WORDS[topic]) + " were all in the news. "
            "Reference numbers: " + numbers + ".")


def make_news(tmp):
    articles = [{"id": f"{topic}-article", "topic": topic, "tone": "news", "headline": f"{topic} news",
                 "section": topic, "body_text": sentence(topic) + " " + sentence(topic),
                 "url": f"https://example.com/{topic}", "published_date": DATE, "word_count": 200}
                for topic in WORDS]
    with open(os.path.join(tmp, f"{DATE}.json"), "w", encoding="utf-8") as f:
        json.dump({"date": DATE, "articles": articles}, f)
    return tmp


class FakeGemini:
    """Words for each topic; the judge passes every clue; the news-free solver finds nothing; the
    open-book solver knows the answer of each clue it was given a word for."""

    def __init__(self):
        self.answer_of = {}
        self.calls = 0

    def __call__(self, prompt, stage="", topic=""):
        self.calls += 1
        if "Write crossword entries" in prompt:
            name = re.search(r"Topic: (\w+)", prompt).group(1)
            words = []
            for w in WORDS[name]:
                clue = CLUE[(name, w)]
                self.answer_of[clue] = w
                words.append({"answer": w, "clue": clue, "article_id": f"{name}-article",
                              "fact_quotes": [sentence(name)], "kind": "word"})
            return {"words": words}
        items = ITEM.findall(prompt)
        if "Then decide the verdict" in prompt:
            return {"results": [{"i": int(i), "verdict": "ok", "quote": ""} for i, _ in items]}
        if "List every answer" in prompt:
            return {"results": [{"i": int(i), "answers": []} for i, _ in items]}
        if "Using only the NEWS" in prompt:
            return {"results": [{"i": int(i), "answer": self.answer_of.get(clue, "")}
                                for i, clue in items]}
        raise AssertionError("unexpected prompt: " + prompt[:80])


def fake_play_day(date, ask=None, puzzle_dir=None, news_dir=None):
    """Stands in for the locked player: every fan gets the first word right, then stops."""
    with open(os.path.join(puzzle_dir, f"{date}.json"), encoding="utf-8") as f:
        puzzle = json.load(f)
    first = puzzle["words"][0]
    puzzle["plays"] = [{"persona": fan, "attempts": [{"word": first["id"], "guess": first["answer"]}],
                        "gave_up": False, "words_solved": 1} for fan in creator.FANS]
    texts = {fan: {} for fan in creator.FANS}
    with open(os.path.join(puzzle_dir, f"{date}.json"), "w", encoding="utf-8") as f:
        json.dump(puzzle, f)
    return puzzle, texts


def file_sha(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class FinalRunFromStartToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.news = make_news(self.tmp)
        self.out = os.path.join(self.tmp, "training")
        learn.save_memory(self.out, learn.new_memory())
        self.memory = os.path.join(self.out, learn.MEMORY_NAME)
        self.fake = FakeGemini()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp)

    def test_final_builds_plays_checks_and_saves_then_compare_runs_on_it(self):
        memory_before = file_sha(self.memory)
        ollama = lambda *a, **k: ""  # noqa: E731  (not called: the player is faked)
        with mock.patch.object(player, "play_day", side_effect=fake_play_day):
            code = run.main(["--out", self.out, "--final", DATE, "final-1"], ask=self.fake,
                            ollama=ollama, news_dir=self.news, seeds=range(3))
        self.assertEqual(code, 0)

        # the saved puzzle has the plays, passes the checker, and sits beside its details
        with open(os.path.join(self.out, "final-1.json"), encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(sorted(p["persona"] for p in saved["plays"]), sorted(creator.FANS))
        self.assertEqual(check_puzzle.check(saved), [])
        self.assertTrue(os.path.exists(os.path.join(self.out, "final-1.details.json")))
        self.assertTrue(os.path.exists(os.path.join(self.out, "final-1.player-texts.json")))
        self.assertEqual(file_sha(self.memory), memory_before)          # memory unchanged
        self.assertEqual([f for f in os.listdir(self.out) if f.endswith(".tmp")], [])  # no temp files left

        # then the comparison reads the final run's details file and writes its output
        cmp_out = os.path.join(self.tmp, "comparison")
        with mock.patch.object(player, "play_day", side_effect=fake_play_day):
            code = run.main(["--compare", "--memory", self.memory,
                             "--pools", f"{DATE}={os.path.join(self.out, 'final-1.details.json')}",
                             "--out", cmp_out], ollama=ollama, news_dir=self.news, seeds=range(30))
        self.assertEqual(code, 0)
        with open(os.path.join(cmp_out, "comparison.json"), encoding="utf-8") as f:
            result = json.load(f)
        self.assertEqual(result["exploration"], "off")
        self.assertGreater(result["summary"]["trained"]["puzzles"], 0)
        self.assertEqual(result["summary"]["trained"]["puzzles"], result["summary"]["untrained"]["puzzles"])
        self.assertEqual(file_sha(self.memory), memory_before)

    def test_a_player_failure_stops_the_final_run_with_code_1(self):
        def broken(date, ask=None, puzzle_dir=None, news_dir=None):
            raise player.PlayerError("Ollama is not answering")

        with mock.patch.object(player, "play_day", side_effect=broken):
            code = run.main(["--out", self.out, "--final", DATE, "final-2"], ask=self.fake,
                            ollama=lambda *a, **k: "", news_dir=self.news, seeds=range(3))
        self.assertEqual(code, 1)

    def test_the_untrained_final_uses_an_empty_memory_in_the_baseline_folder(self):
        with mock.patch.object(player, "play_day", side_effect=fake_play_day):
            code = run.main(["--out", self.out, "--untrained", DATE, "untrained-1"], ask=self.fake,
                            ollama=lambda *a, **k: "", news_dir=self.news, seeds=range(3))
        self.assertEqual(code, 0)
        base = os.path.join(self.out, "baseline")
        with open(os.path.join(base, "untrained-1.json"), encoding="utf-8") as f:
            self.assertEqual(len(json.load(f)["plays"]), 3)
        self.assertTrue(os.path.exists(os.path.join(base, learn.MEMORY_NAME)))


if __name__ == "__main__":
    unittest.main()
