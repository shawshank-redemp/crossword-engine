"""Success-rate and checker sweep for grid.py.

For each input size (8, 10, 15, 20, 30 words) and each seed:
  1. build a grid with build_grid (exactly 8 words are placed);
  2. on success, wrap it in a full puzzle JSON with made-up clues, sources
     and plays, and run check_puzzle.py on it.

Run: python3 tests/sweep.py [seeds]
"""
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import grid  # noqa: E402
from test_grid import POOL  # noqa: E402

SIZES = [8, 10, 15, 20, 30]
NEWS_DATE = "2026-12-30"
TOPICS = ["sports", "entertainment", "current_affairs", "other"]


def input_words(size, seed):
    """Use the whole pool for 30; otherwise a seeded random subset of that size."""
    if size == len(POOL):
        return list(POOL)
    return random.Random(seed * 1000 + size).sample(POOL, size)


def make_puzzle(result, puzzle_id):
    """Wrap a grid in the full puzzle format check_puzzle.py expects.

    Clues, sources and plays are made up. The plays follow the checker's rules:
    sports_fan gives up after 3 misses, entertainment_fan solves everything,
    current_affairs_fan misses twice and stops without giving up.
    """
    words = []
    for i, e in enumerate(result["words"]):
        words.append({
            "id": e["id"],
            "direction": e["direction"],
            "row": e["row"],
            "col": e["col"],
            "answer": e["answer"],
            "clue": f"Made-up clue {e['id']}",
            "topic": TOPICS[i % len(TOPICS)],
            "source": {
                "title": "Made-up source",
                "url": f"https://example.com/test/{puzzle_id}/{e['id']}",
                "published_date": NEWS_DATE,
            },
        })
    ans = {w["id"]: w["answer"] for w in words}
    ids = [w["id"] for w in words]

    def att(word_id, guess):
        return {"word": word_id, "guess": guess}

    sports = [att(ids[0], ans[ids[0]])] + [att(i, "") for i in ids[1:4]]
    entertainment = [att(i, ans[i]) for i in ids]
    affairs = [att(i, ans[i]) for i in ids[:4]] + [att(i, "XXX") for i in ids[4:6]]
    plays = [
        {"persona": "sports_fan", "attempts": sports, "gave_up": True, "words_solved": 1},
        {"persona": "entertainment_fan", "attempts": entertainment,
         "gave_up": False, "words_solved": len(ids)},
        {"persona": "current_affairs_fan", "attempts": affairs,
         "gave_up": False, "words_solved": 4},
    ]
    return {"puzzle_id": puzzle_id, "news_date": NEWS_DATE,
            "grid": result["grid"], "words": words, "plays": plays}


def run_sweep(seeds):
    checker = os.path.join(ROOT, "check_puzzle.py")
    stats = {s: {"tried": 0, "built": 0, "passed": 0, "failed": 0} for s in SIZES}
    first_grid = None
    with tempfile.TemporaryDirectory() as tmp:
        files = {}  # basename -> size
        for size in SIZES:
            for seed in range(seeds):
                stats[size]["tried"] += 1
                try:
                    res = grid.build_grid(input_words(size, seed), seed=seed)
                except grid.GridError:
                    continue
                stats[size]["built"] += 1
                name = f"size{size:02d}_seed{seed:03d}.json"
                path = os.path.join(tmp, name)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(make_puzzle(res, f"test-{size}-{seed}"), f, indent=1)
                files[name] = size
                if first_grid is None and size == 8:
                    first_grid = res

        paths = [os.path.join(tmp, n) for n in sorted(files)]
        out = subprocess.run([sys.executable, checker, *paths],
                             capture_output=True, text=True).stdout
        failures = []
        for line in out.splitlines():
            if line.startswith(("PASS ", "FAIL ")):
                name = os.path.basename(line.split(" ", 1)[1])
                size = files[name]
                key = "passed" if line.startswith("PASS") else "failed"
                stats[size][key] += 1
            elif line.startswith("  - "):
                failures.append(line)

    print(f"{'input words':>12} {'tried':>6} {'built':>6} {'checker PASS':>13} {'FAIL':>5} {'success rate':>13}")
    for size in SIZES:
        s = stats[size]
        rate = 100.0 * s["built"] / s["tried"]
        print(f"{size:>12} {s['tried']:>6} {s['built']:>6} {s['passed']:>13} {s['failed']:>5} {rate:>12.1f}%")
    if failures:
        print("\nchecker messages (first 10):")
        for m in failures[:10]:
            print(m)
    return first_grid, stats


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    first, _ = run_sweep(n)
    if first:
        print("\nOne grid (first success with 8 input words):")
        print("\n".join(first["grid"]))
        for e in first["words"]:
            print(f"  {e['id']:>3} {e['direction']:<7} row {e['row']} col {e['col']}  {e['answer']}")
