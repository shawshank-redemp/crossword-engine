"""Build a 9x9 crossword grid that holds exactly 8 words (standard library only).

Usage:
    from grid import build_grid
    puzzle = build_grid(["TRAILER", "WICKET", ...], seed=1)
    puzzle["grid"]   -> 9 strings of 9 characters, A-Z or #
    puzzle["words"]  -> list of {id, direction, row, col, answer}

The same words and seed always give the same grid. Only a fixed number of
search steps (node_budget per attempt) decides the result; the time limit is
a safety stop and should never be the reason a result changes.
"""
import random
import re
import time

SIZE = 9
WORDS = 8
MIN_LEN, MAX_LEN = 3, 9
PREFERRED_LEN = 4                 # words this long or longer are preferred
MAX_ATTEMPTS = 60                 # restarts, each with a different first word
NODE_BUDGET = 200                 # placement steps allowed per attempt
TIME_LIMIT = 5.0                  # seconds; safety stop only
DIRS = {"across": (0, 1), "down": (1, 0)}


class GridError(Exception):
    """Raised when no valid grid is found. Never returns a broken grid."""


class _OutOfBudget(Exception):
    """Internal: one attempt used up its step budget."""


def clean_words(words):
    """Return upper-case, unique A-Z words of 3-9 letters.

    Words of 4+ letters come first, so they are preferred when choosing.
    """
    seen, good = set(), []
    for raw in words:
        word = str(raw).upper()
        if not re.fullmatch(r"[A-Z]{%d,%d}" % (MIN_LEN, MAX_LEN), word):
            continue
        if word in seen:
            continue
        seen.add(word)
        good.append(word)
    good.sort(key=lambda w: len(w) < PREFERRED_LEN)  # stable: long words first
    return good


def _inside(r, c):
    return 0 <= r < SIZE and 0 <= c < SIZE


def _entries(g):
    """Find every across and down run of 2+ letters, numbered like check_puzzle.py.

    A cell that starts both an across and a down run gets one number and two
    entries. Numbers follow reading order (row by row, left to right).
    """
    out, number = [], 0
    for r in range(SIZE):
        for c in range(SIZE):
            if g[r][c] is None:
                continue
            starts = []
            for name, (dr, dc) in DIRS.items():
                before_empty = not _inside(r - dr, c - dc) or g[r - dr][c - dc] is None
                after_full = _inside(r + dr, c + dc) and g[r + dr][c + dc] is not None
                if before_empty and after_full:
                    word, y, x = "", r, c
                    while _inside(y, x) and g[y][x] is not None:
                        word += g[y][x]
                        y, x = y + dr, x + dc
                    starts.append((name, word))
            if starts:
                number += 1
                for name, word in starts:
                    out.append({
                        "id": f"{number}{name[0].upper()}",
                        "direction": name,
                        "row": r + 1,
                        "col": c + 1,
                        "answer": word,
                    })
    return out


def _keys(g):
    """The set of (direction, row, col, answer) for every entry in the grid."""
    return frozenset((e["direction"], e["row"], e["col"], e["answer"]) for e in _entries(g))


def _touch_ok(g, word, row, col, dr, dc):
    """Quick local check: the new word must not run into or touch other letters.

    The cells just before and after the word must be empty. Each new letter
    must have empty cells beside it (across the word), except where it crosses
    a word that is already there.
    """
    if _inside(row - dr, col - dc) and g[row - dr][col - dc] is not None:
        return False
    end_r, end_c = row + dr * len(word), col + dc * len(word)
    if _inside(end_r, end_c) and g[end_r][end_c] is not None:
        return False
    for i, ch in enumerate(word):
        r, c = row + dr * i, col + dc * i
        if g[r][c] is not None:
            continue  # crossing cell: already part of the other word
        # neighbours across the word's direction
        for pr, pc in ((r + dc, c + dr), (r - dc, c - dr)):
            if _inside(pr, pc) and g[pr][pc] is not None:
                return False
    return True


def _candidates(g, remaining, want):
    """Every legal way to add one of the remaining words.

    A legal placement crosses at least one letter already on the grid, and
    the only words in the grid afterwards are the wanted ones plus the new one.
    """
    out = []
    for word in remaining:
        n = len(word)
        for name, (dr, dc) in DIRS.items():
            for row in range(SIZE):
                for col in range(SIZE):
                    if not (_inside(row, col) and _inside(row + dr * (n - 1), col + dc * (n - 1))):
                        continue
                    cross, fits = 0, True
                    for i, ch in enumerate(word):
                        cur = g[row + dr * i][col + dc * i]
                        if cur is None:
                            continue
                        if cur != ch:
                            fits = False
                            break
                        cross += 1
                    if not fits or cross == 0:
                        continue
                    if not _touch_ok(g, word, row, col, dr, dc):
                        continue
                    new = [list(line) for line in g]
                    for i, ch in enumerate(word):
                        new[row + dr * i][col + dc * i] = ch
                    key = (name, row + 1, col + 1, word)
                    if _keys(new) != want | {key}:
                        continue  # would make an extra word or merge two words
                    out.append((cross, word, key, new))
    return out


def _search(g, placed, remaining, rng, budget, deadline):
    """Backtracking search. Tries placements with more crossings first."""
    if len(placed) == WORDS:
        return g, placed
    if budget[0] <= 0:
        raise _OutOfBudget()
    budget[0] -= 1
    if time.monotonic() > deadline:
        raise GridError("time limit reached before a grid was found")

    cands = _candidates(g, remaining, frozenset(placed))
    rng.shuffle(cands)  # random order among equal choices
    cands.sort(key=lambda t: (-t[0], len(t[1]) < PREFERRED_LEN))

    for _cross, word, key, new in cands:
        rest = [w for w in remaining if w != word]
        found = _search(new, placed + [key], rest, rng, budget, deadline)
        if found is not None:
            return found
    return None


def build_grid(words, seed=0, max_attempts=MAX_ATTEMPTS,
               node_budget=NODE_BUDGET, time_limit=TIME_LIMIT):
    """Place exactly 8 of the given words on a 9x9 grid, all connected.

    Raises GridError if no grid is found within max_attempts or time_limit.
    """
    pool = clean_words(words)
    if len(pool) < WORDS:
        raise GridError(f"need at least {WORDS} usable words, got {len(pool)}")

    rng = random.Random(seed)
    deadline = time.monotonic() + time_limit
    long_first = rng.sample([w for w in pool if len(w) >= PREFERRED_LEN], k=sum(len(w) >= PREFERRED_LEN for w in pool))
    short_first = rng.sample([w for w in pool if len(w) < PREFERRED_LEN], k=sum(len(w) < PREFERRED_LEN for w in pool))
    firsts = long_first + short_first

    for attempt in range(max_attempts):
        if time.monotonic() > deadline:
            raise GridError("time limit reached before a grid was found")
        first = firsts[attempt % len(firsts)]
        row = rng.randrange(SIZE)
        col = rng.randrange(SIZE - len(first) + 1)
        g = [[None] * SIZE for _ in range(SIZE)]
        for i, ch in enumerate(first):
            g[row][col + i] = ch
        placed = [("across", row + 1, col + 1, first)]
        remaining = [w for w in pool if w != first]
        try:
            found = _search(g, placed, remaining, rng, [node_budget], deadline)
        except _OutOfBudget:
            continue
        if found is None:
            continue
        final_grid, final_keys = found
        entries = _entries(final_grid)
        if _keys(final_grid) != frozenset(final_keys) or len(entries) != WORDS:
            continue  # defensive: never return a grid that fails the checks
        rows = ["".join(ch if ch else "#" for ch in line) for line in final_grid]
        return {"grid": rows, "words": entries}

    raise GridError(f"no grid found after {max_attempts} attempts for these words")


# ---------- the second search: clean grids from a difficult word pool ----------

def _fast_places(cells, remaining):
    """Every legal placement that crosses a letter already on the grid, as
    (distance from the grid edge, crossings, word, direction, row, col). cells: {(row, col): letter}."""
    out = []
    for word in remaining:
        n = len(word)
        for name, (dr, dc) in DIRS.items():
            tried = set()
            for i, ch in enumerate(word):
                for (r, c), letter in cells.items():
                    row, col = r - dr * i, c - dc * i
                    if letter != ch or (row, col) in tried:
                        continue
                    tried.add((row, col))
                    if not (_inside(row, col) and _inside(row + dr * (n - 1), col + dc * (n - 1))):
                        continue
                    if (row - dr, col - dc) in cells or (row + dr * n, col + dc * n) in cells:
                        continue
                    crossings = 0
                    for k, other in enumerate(word):
                        y, x = row + dr * k, col + dc * k
                        if (y, x) in cells:
                            if cells[y, x] != other:
                                break
                            crossings += 1
                        elif (y + dc, x + dr) in cells or (y - dc, x - dr) in cells:
                            break
                    else:
                        if crossings < n:
                            line = row if name == "across" else col
                            out.append((min(line, SIZE - 1 - line), crossings, word, name, row, col))
    return out


def build_clean_grid(words, conflicts, seed, node_budget=30):
    """One quick try at a grid of 8 words in which no two words conflict, or None.

    conflicts: {word: set of words that may not share a grid with it}. Conflicting words are left
    out while searching, not after. Words near the edge are placed first, which leaves the middle
    free. The same words, conflicts and seed always give the same result.
    """
    pool = clean_words(words)
    if len(pool) < WORDS:
        return None
    rng = random.Random(seed)
    budget = [node_budget]

    def search(cells, count, remaining):
        if count == WORDS:
            return cells
        if budget[0] <= 0 or count + len(remaining) < WORDS:
            return None
        budget[0] -= 1
        places = _fast_places(cells, remaining)
        rng.shuffle(places)
        places.sort(key=lambda t: (t[0], -t[1]))
        for _edge, _cross, word, name, row, col in places:
            dr, dc = DIRS[name]
            new = dict(cells)
            for k, ch in enumerate(word):
                new[row + dr * k, col + dc * k] = ch
            rest = [w for w in remaining if w != word and w not in conflicts.get(word, ())]
            found = search(new, count + 1, rest)
            if found or budget[0] <= 0:
                return found
        return None

    first = rng.choice(pool)
    row, col = rng.randrange(SIZE), rng.randrange(SIZE - len(first) + 1)
    cells = search({(row, col + k): ch for k, ch in enumerate(first)}, 1,
                   [w for w in pool if w != first and w not in conflicts.get(first, ())])
    if not cells:
        return None
    g = [[cells.get((r, c)) for c in range(SIZE)] for r in range(SIZE)]
    entries = _entries(g)
    answers = [e["answer"] for e in entries]
    if len(entries) != WORDS or len(set(answers)) != WORDS or not set(answers) <= set(pool):
        return None  # defensive: never return a grid that fails the checks
    return {"grid": ["".join(ch or "#" for ch in line) for line in g], "words": entries}
