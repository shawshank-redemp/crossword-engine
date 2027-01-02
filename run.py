"""run.py: trains the creator over several rounds, or makes one final puzzle.

Usage:
    python3 run.py                          5 training rounds on 2026-12-26 to 2026-12-30 (out: training/)
    python3 run.py --dates D1 D2 ... --out FOLDER
    python3 run.py --resume                 continue after a stop (rounds already done are skipped)
    python3 run.py --reset                  back up the old memory and start again
    python3 run.py --final DATE ID          one puzzle, built, played and checked; saved as ID.json
                                            (with plays), memory read-only
    python3 run.py --untrained DATE ID      the same with empty memory, in FOLDER/baseline/

Each training round: creator builds the puzzle (preferring the least-tried topic and word type), the
player (player.py, locked) plays it, and learn.py learns from the plays and writes memory.json.
Memory is written only at the end of a round, so a stopped round is simply done again.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import tempfile

import check_puzzle
import creator
import learn
import player

DEFAULT_DATES = ["2026-12-26", "2026-12-27", "2026-12-28", "2026-12-29", "2026-12-30"]
DEFAULT_OUT = "training"
EXIT_DAILY_LIMIT = 3


def out_folder(name):
    return name if os.path.isabs(name) else os.path.join(creator.ROOT, name)


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def backup_old_files(out):
    """--reset: move the old memory and log into a backup folder. Nothing is deleted."""
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = os.path.join(out, f"backup-{stamp}")
    os.makedirs(backup, exist_ok=True)
    names = [n for n in os.listdir(out) if n.startswith("memory") or n.startswith("log.")]
    for n in names:
        shutil.move(os.path.join(out, n), os.path.join(backup, n))
    return backup, names


def run_rounds(dates, out, ask, ollama, news_dir, resume=False, reset=False, seeds=creator.SEEDS):
    mem_path = os.path.join(out, learn.MEMORY_NAME)
    exists = os.path.exists(mem_path)
    if exists and not (resume or reset):
        print(f"memory.json already exists in {out}. Use --resume to continue, or --reset to "
              "start again.")
        return 2
    if exists and reset:
        backup, names = backup_old_files(out)
        print(f"reset: moved {', '.join(names)} to {backup}")
        exists = False
    if not exists:
        memory = learn.new_memory()
        learn.save_memory(out, memory, round_no=0)
        print("saved memory_round_0.json (before round 1)")
    try:
        memory = learn.read_memory(mem_path)
        learn.check_guard(memory)
    except learn.GuardError as e:
        print(f"STOPPED: {e}")
        return 1
    start = memory["rounds_done"]
    if start >= len(dates):
        print("all rounds are already done")
        return 0
    for i in range(start, len(dates)):
        date, round_no = dates[i], i + 1
        try:
            memory = learn.read_memory(mem_path)
            learn.check_guard(memory)
        except learn.GuardError as e:
            print(f"STOPPED: {e}")
            return 1
        prefer = learn.least_tried_box(memory)
        print(f"\n=== round {round_no}: news {date} (training; prefer {prefer[0]} {prefer[1]} grids) ===")
        try:
            puzzle, details = creator.run(date, ask, news_dir=news_dir, out_dir=out,
                                          memory_path=mem_path, prefer_box=prefer, seeds=seeds)
            creator.print_summary(puzzle, details, details["seconds"])
            puzzle, _ = player.play_day(date, ask=ollama, puzzle_dir=out, news_dir=news_dir)
            for p in puzzle["plays"]:
                print(f"  {p['persona']:<22} solved {p['words_solved']}, gave up: {p['gave_up']}")
            entry = learn.learn_round(out, round_no, date, ask, memory_path=mem_path)
            print(f"  learned: {len(entry['misses'])} misses, {len(entry['tips_added'])} tips added, "
                  f"{len(entry['tips_rejected'])} rejected, {len(entry['tips_removed'])} removed")
        except creator.DailyLimitError as e:
            print(f"STOPPED: {e}")
            print(f"Round {round_no} was not saved. Run again with --resume to continue it.")
            return EXIT_DAILY_LIMIT
        except (creator.CreatorError, player.PlayerError, learn.GuardError) as e:
            print(f"STOPPED: {e}")
            print(f"Round {round_no} was not saved. Fix the problem, then run with --resume.")
            return 1
    print(f"\nall {len(dates)} rounds done; memory at {mem_path}")
    return 0


def play_and_save(date, puzzle, details, out, name, news_dir, ollama):
    """The locked player plays the built puzzle. player.play_day reads DATE.json from a folder,
    so the puzzle is copied into a temporary folder for the game; nothing else is changed. The
    plays go into out/NAME.json, and the clue texts each fan saw into out/NAME.player-texts.json.
    Returns the puzzle with its plays."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, f"{date}.json"), "w", encoding="utf-8") as f:
            json.dump(puzzle, f, ensure_ascii=False, indent=2)
        played, texts = player.play_day(date, ask=ollama, puzzle_dir=tmp, news_dir=news_dir)
    creator.save_outputs(out, name, played, details)
    player.save_json(os.path.join(out, f"{name}.player-texts.json"), texts)
    return played


def run_final(date, name, out, ask, news_dir, mem_path, seeds=creator.SEEDS, ollama=None):
    if not os.path.exists(mem_path):
        print(f"no memory at {mem_path}. Run the training rounds first.")
        return 2
    memory = learn.read_memory(mem_path)
    learn.check_guard(memory)
    before = file_hash(mem_path)
    try:
        puzzle, details = creator.run(date, ask, news_dir=news_dir, out_dir=out,
                                      memory_path=mem_path, prefer_box=None, name=name,
                                      seeds=seeds)
    except creator.DailyLimitError as e:
        print(f"STOPPED: {e}")
        return EXIT_DAILY_LIMIT
    except creator.CreatorError as e:
        print(f"STOPPED: {e}")
        return 1
    try:
        puzzle = play_and_save(date, puzzle, details, out, name, news_dir,
                               ollama or player.ollama_ask)
    except player.PlayerError as e:
        print(f"STOPPED: {e}")
        print(f"{name}.json was saved without plays: the player did not finish.")
        return 1
    if file_hash(mem_path) != before:
        print("ERROR: memory changed during the final puzzle")
        return 1
    creator.print_summary(puzzle, details, details["seconds"])
    problems = check_puzzle.check(puzzle)
    for p in problems:
        print("  check:", p)
    print(f"saved {os.path.join(out, name + '.json')} with plays; memory unchanged")
    print("check_puzzle: " + ("PASS" if not problems else "FAIL"))
    return 0 if not problems else 1


COMPARE_TOP = 10          # each side plays its best this many grids of each day


def puzzle_from_grid(date, g, name):
    """A puzzle file (no plays) for one grid, in the same shape creator.run saves."""
    return {
        "puzzle_id": name, "news_date": date, "grid": g["grid"],
        "words": [{"id": w["id"], "direction": w["direction"], "row": w["row"], "col": w["col"],
                   "answer": w["answer"], "clue": w["clue"], "topic": w["topic"],
                   "source": {"title": w["source_title"], "url": w["source_url"],
                              "published_date": w["source_date"]}} for w in g["words"]],
        "plays": [],
    }


def fan_distance(score):
    """How far a fan score is from the band 5 to 6 (0 inside the band)."""
    return max(0.0, 5 - score, score - 6)


def compare_metrics(scores):
    """The share of fan scores that are 5 or 6, and the average distance from 5 to 6."""
    if not scores:
        return {"fan_scores": 0, "share_5_or_6": None, "avg_distance_from_5_6": None}
    return {"fan_scores": len(scores),
            "share_5_or_6": round(sum(1 for s in scores if s in (5, 6)) / len(scores), 4),
            "avg_distance_from_5_6": round(sum(fan_distance(s) for s in scores) / len(scores), 4)}


def parse_pools(pairs):
    """'DATE=WHERE' pairs -> [(date, details_path)]. WHERE is a folder holding DATE.details.json
    (a training round) or the details file itself (a final run, e.g. final-1.details.json).
    Each DATE must be a real calendar date (YYYY-MM-DD)."""
    out = []
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--pools needs DATE=FOLDER or DATE=FILE.details.json pairs, got {item!r}")
        date, where = item.split("=", 1)
        dt.date.fromisoformat(date)
        path = where if where.endswith(".json") else os.path.join(where, f"{date}.details.json")
        out.append((date, path))
    return out


def run_compare(pairs, memory_path, out, ollama, news_dir, seeds=creator.SEEDS, top=COMPARE_TOP):
    """Trained vs untrained on the same word pools and the same grids. Each side takes its best
    `top` grids for each day (closest fan scores to 5.5; ties: more crossings, then lowest seed),
    and the player plays every one of them. Exploration is off: no least-tried preference."""
    memory = read_memory_read_only(memory_path)
    sides = {"trained": memory["chances"], "untrained": learn.new_memory()["chances"]}
    records = []
    for date, details_path in parse_pools(pairs):
        with open(details_path, encoding="utf-8") as f:
            pool = json.load(f)["pool"]
        grids, _ = creator.build_all_grids(pool, seeds, target=creator.GRID_TARGET)
        grids, rule = creator.choose_grids(grids)
        if not grids:
            raise SystemExit(f"{date}: no grid without a clue leak from this pool")
        print(f"=== {date}: {len(grids)} grids ({rule}) ===", flush=True)
        for side, chances in sides.items():
            for g in grids:
                g["scores"] = creator.fan_scores(g["words"], chances)
            best = sorted(grids, key=lambda g: (round(creator.distance(g["scores"]), 9),
                                                -g["crossings"], g["seed"]))[:top]
            for k, g in enumerate(best, 1):
                name = f"{side}-{k:02d}"
                puzzle_dir = os.path.join(out, date, name)
                os.makedirs(puzzle_dir, exist_ok=True)
                with open(os.path.join(puzzle_dir, f"{date}.json"), "w", encoding="utf-8") as f:
                    json.dump(puzzle_from_grid(date, g, f"{date}-{name}"), f, ensure_ascii=False,
                              indent=2)
                played, _ = player.play_day(date, ask=ollama, puzzle_dir=puzzle_dir, news_dir=news_dir)
                real = {p["persona"]: p["words_solved"] for p in played["plays"]}
                records.append({"date": date, "side": side, "grid": name, "seed": g["seed"],
                                "predicted": g["scores"], "real": real, "grid_rule": rule})
                print(f"  {date} {name}: predicted {g['scores']} real {real}", flush=True)
    summary = {}
    for side in sides:
        mine = [r for r in records if r["side"] == side]
        fans = [v for r in mine for v in r["real"].values()]
        summary[side] = dict(compare_metrics(fans), puzzles=len(mine),
                             by_day={d: compare_metrics([v for r in mine if r["date"] == d
                                                         for v in r["real"].values()])
                                     for d in sorted({r["date"] for r in mine})})
    result = {"top_per_day": top, "memory": memory_path, "exploration": "off",
              "memory_guard_saved": memory.get("guard"), "memory_guard_now": learn.guard_now(),
              "summary": summary, "records": records}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    for side in sides:
        m = summary[side]
        print(f"{side:<10} puzzles {m['puzzles']:>3}  fan scores {m['fan_scores']:>3}  "
              f"5 or 6: {m['share_5_or_6']}  avg distance from 5-6: {m['avg_distance_from_5_6']}")
    return result


def read_memory_read_only(path):
    """The trained memory for the comparison. It is only read, never written, so the learning
    guard (which stops learning when the fixed rules change) is not applied here; the memory's
    guard values are reported in the output instead."""
    if not os.path.exists(path):
        raise SystemExit(f"no memory at {path}")
    return learn.read_memory(path)


def main(argv, ask=None, ollama=None, news_dir=creator.NEWS_DIR, seeds=creator.SEEDS):
    parser = argparse.ArgumentParser(description="Train the creator over rounds, or make a final puzzle.")
    parser.add_argument("--dates", nargs="+", default=DEFAULT_DATES, help="news dates, one per round")
    parser.add_argument("--out", default=None, help="output folder (default: training, or comparison with --compare)")
    parser.add_argument("--resume", action="store_true", help="continue after a stop")
    parser.add_argument("--reset", action="store_true", help="back up the old memory and start again")
    parser.add_argument("--final", nargs=2, metavar=("DATE", "ID"), help="one final puzzle")
    parser.add_argument("--untrained", nargs=2, metavar=("DATE", "ID"),
                        help="one puzzle with empty memory, in a baseline folder")
    parser.add_argument("--compare", action="store_true",
                        help="trained vs untrained on saved word pools; the player plays them (no Gemini)")
    parser.add_argument("--memory", help="with --compare: the trained memory.json")
    parser.add_argument("--pools", nargs="+", metavar="DATE=WHERE",
                        help="with --compare: a folder with DATE.details.json, or a details file "
                             "such as final-1.details.json, holding the word pool")
    args = parser.parse_args(argv)
    if args.compare:
        if not args.memory or not args.pools:
            raise SystemExit("--compare needs --memory PATH and --pools DATE=FOLDER ...")
        result = run_compare(args.pools, args.memory, out_folder(args.out or "comparison"),
                             ollama or player.ollama_ask, news_dir, seeds)
        return 0
    out = out_folder(args.out or DEFAULT_OUT)
    if ask is None:
        key, model = creator.read_settings()
        ask = creator.make_ask(key, model)
    ollama = ollama or player.ollama_ask
    if args.final:
        date, name = args.final
        return run_final(date, name, out, ask, news_dir, os.path.join(out, learn.MEMORY_NAME),
                         seeds, ollama=ollama)
    if args.untrained:
        date, name = args.untrained
        baseline = os.path.join(out, "baseline")
        mem = os.path.join(baseline, learn.MEMORY_NAME)
        if not os.path.exists(mem):
            learn.save_memory(baseline, learn.new_memory())
            print(f"created empty memory at {mem}")
        return run_final(date, name, baseline, ask, news_dir, mem, seeds, ollama=ollama)
    return run_rounds(args.dates, out, ask, ollama, news_dir, resume=args.resume, reset=args.reset,
                      seeds=seeds)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
