"""run.py: trains the creator over several rounds, or makes one final puzzle.

Usage:
    python3 run.py                          5 training rounds on 2026-12-26 to 2026-12-30 (out: training/)
    python3 run.py --dates D1 D2 ... --out FOLDER
    python3 run.py --resume                 continue after a stop (rounds already done are skipped)
    python3 run.py --reset                  back up the old memory and start again
    python3 run.py --final DATE ID          one puzzle, saved as ID.json, with memory read-only
    python3 run.py --untrained DATE ID      the same with empty memory, in FOLDER/baseline/

Each training round: creator builds the puzzle (preferring the least-tried word type), the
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
        prefer = learn.least_tried_type(memory)
        print(f"\n=== round {round_no}: news {date} (training; prefer {prefer} grids) ===")
        try:
            puzzle, details = creator.run(date, ask, news_dir=news_dir, out_dir=out,
                                          memory_path=mem_path, prefer_type=prefer, seeds=seeds)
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


def run_final(date, name, out, ask, news_dir, mem_path, seeds=creator.SEEDS):
    if not os.path.exists(mem_path):
        print(f"no memory at {mem_path}. Run the training rounds first.")
        return 2
    memory = learn.read_memory(mem_path)
    learn.check_guard(memory)
    before = file_hash(mem_path)
    try:
        puzzle, details = creator.run(date, ask, news_dir=news_dir, out_dir=out,
                                      memory_path=mem_path, prefer_type=None, name=name,
                                      seeds=seeds)
    except creator.DailyLimitError as e:
        print(f"STOPPED: {e}")
        return EXIT_DAILY_LIMIT
    except creator.CreatorError as e:
        print(f"STOPPED: {e}")
        return 1
    if file_hash(mem_path) != before:
        print("ERROR: memory changed during the final puzzle")
        return 1
    creator.print_summary(puzzle, details, details["seconds"])
    print(f"saved {os.path.join(out, name + '.json')}; memory unchanged")
    return 0


def main(argv, ask=None, ollama=None, news_dir=creator.NEWS_DIR, seeds=creator.SEEDS):
    parser = argparse.ArgumentParser(description="Train the creator over rounds, or make a final puzzle.")
    parser.add_argument("--dates", nargs="+", default=DEFAULT_DATES, help="news dates, one per round")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output folder")
    parser.add_argument("--resume", action="store_true", help="continue after a stop")
    parser.add_argument("--reset", action="store_true", help="back up the old memory and start again")
    parser.add_argument("--final", nargs=2, metavar=("DATE", "ID"), help="one final puzzle")
    parser.add_argument("--untrained", nargs=2, metavar=("DATE", "ID"),
                        help="one puzzle with empty memory, in a baseline folder")
    args = parser.parse_args(argv)
    out = out_folder(args.out)
    if ask is None:
        key, model = creator.read_settings()
        ask = creator.make_ask(key, model)
    ollama = ollama or player.ollama_ask
    if args.final:
        date, name = args.final
        return run_final(date, name, out, ask, news_dir, os.path.join(out, learn.MEMORY_NAME),
                         seeds)
    if args.untrained:
        date, name = args.untrained
        baseline = os.path.join(out, "baseline")
        mem = os.path.join(baseline, learn.MEMORY_NAME)
        if not os.path.exists(mem):
            learn.save_memory(baseline, learn.new_memory())
            print(f"created empty memory at {mem}")
        return run_final(date, name, baseline, ask, news_dir, mem, seeds)
    return run_rounds(args.dates, out, ask, ollama, news_dir, resume=args.resume, reset=args.reset,
                      seeds=seeds)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
