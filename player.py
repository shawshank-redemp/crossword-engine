"""The player: three fans play one puzzle with a local model (qwen2.5:7b through Ollama).

Usage:
    python3 player.py DATE             # play the puzzle and save the plays
    python3 player.py --exam DATE      # test the player (for the user only)

The model sees only: the clue, the answer length, letters known from solved words, and the
texts the fan may read. It never sees answers, source articles, word types, fact quotes or
predictions. A separate judge compares each guess with the answer. Standard library only.
"""
import argparse
import collections
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

from check_puzzle import check

ROOT = os.path.dirname(os.path.abspath(__file__))
NEWS_DIR = os.path.join(ROOT, "news")
PUZZLE_DIR = os.path.join(ROOT, "puzzles")
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"
SEED = 42                      # fixed seed, temperature 0
TIMEOUT_SECONDS = 60           # one call; a normal answer takes a few seconds
MAX_REPLY_TOKENS = 60          # a reply is one word or five short words: this stops endless replies
TIMEOUT_TRIES = 2              # a call that times out is tried this many times, then gives ''
PIECE_SENTENCES = 3            # articles have no paragraph breaks: 3 sentences per piece
TOP_PIECES = 3                 # texts the model sees per clue
TOPIC_NAMES = ("sports", "entertainment", "current_affairs")
WORD_CELLS = [(t, ty) for t in TOPIC_NAMES for ty in ("headline", "article_only")]   # the six word types
PERSONAS = {                   # persona: (topic it reads in full, misses in a row before giving up)
    "sports_fan": ("sports", 3),
    "entertainment_fan": ("entertainment", 4),
    "current_affairs_fan": ("current_affairs", 6),
}
STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "were", "was", "are", "has", "have",
    "had", "its", "his", "her", "their", "who", "which", "what", "when", "where", "into", "over",
    "after", "before", "about", "than", "then", "also", "not", "but", "one", "two", "new",
}


class PlayerError(Exception):
    """A clear stop, for example when Ollama is not running."""


# ---------- what the player may see ----------

def public_view(puzzle):
    """The clues and the grid positions only. No answers, grid letters, sources, types,
    fact quotes, predictions or plays."""
    return [{"id": w["id"], "clue": w["clue"], "direction": w["direction"], "row": w["row"],
             "col": w["col"], "length": len(w["answer"])} for w in puzzle["words"]]


def cells_of(word):
    dr, dc = (0, 1) if word["direction"] == "across" else (1, 0)
    return [(word["row"] - 1 + dr * i, word["col"] - 1 + dc * i) for i in range(word["length"])]


def pattern_for(word, known):
    """'C_A__' style: a letter where a solved word already fixed the cell, '_' otherwise."""
    return "".join(known.get(cell, "_") for cell in cells_of(word))


# ---------- what each fan may read ----------

def pieces(body):
    """Split an article into pieces of PIECE_SENTENCES sentences."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s]
    return [" ".join(sentences[i:i + PIECE_SENTENCES])
            for i in range(0, len(sentences), PIECE_SENTENCES)]


def units_for(articles, topic):
    """Full text (in pieces) for the fan's own topic; headlines only for the other topics."""
    units = []
    for a in articles:
        if a["topic"] == topic:
            units += [{"headline": a["headline"], "text": p} for p in pieces(a["body_text"])]
        else:
            units.append({"headline": a["headline"], "text": ""})
    return units


def terms(text):
    return {t for t in re.findall(r"[a-z]{3,}", text.lower()) if t not in STOPWORDS}


def best_units(clue, units):
    """The TOP_PIECES units that best match the clue. Rare words count more (idf). Only the
    clue is used for the search. Returns [(score, unit), ...], best first."""
    clue_terms = terms(clue)
    unit_terms = [terms(u["headline"] + " " + u["text"]) for u in units]
    df = collections.Counter(t for ts in unit_terms for t in ts)
    n = len(units)
    scored = []
    for i, ts in enumerate(unit_terms):
        score = sum(math.log((n + 1) / (df[t] + 1)) + 1 for t in clue_terms & ts)
        if score > 0:
            scored.append((score, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [(score, units[i]) for score, i in scored[:TOP_PIECES]]


def shown_text(unit):
    return f"Headline: {unit['headline']}\n{unit['text']}".strip()


HEADLINE_HITS = 8              # the best-matching headlines of the day, added to every clue


def headline_units(articles):
    """Every headline of the day, with no text. Every fan reads all headlines."""
    return [{"headline": a["headline"], "text": ""} for a in articles]


def texts_for_clue(clue, units, articles):
    """What the model is shown for one clue: the TOP_PIECES best pieces for the fan, then the
    HEADLINE_HITS best-matching headlines of the day that are not already shown."""
    shown = [shown_text(u) for _, u in best_units(clue, units)]
    for _, u in best_units(clue, headline_units(articles))[:HEADLINE_HITS]:
        text = shown_text(u)
        if text not in shown:
            shown.append(text)
    return shown


# ---------- the model ----------

def ollama_ask(prompt):
    """One call to the local model. Temperature 0, a fixed seed, and at most MAX_REPLY_TOKENS.
    A call that times out is tried again (TIMEOUT_TRIES in all); if every try times out the reply
    is '' so the run goes on with the next question. A model that is not running stops the run."""
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                       "options": {"temperature": 0, "seed": SEED,
                                   "num_predict": MAX_REPLY_TOKENS}}).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    for _ in range(TIMEOUT_TRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
                return json.load(resp).get("response", "")
        except (TimeoutError, urllib.error.URLError) as e:
            if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                continue
            raise PlayerError(f"Ollama at {OLLAMA_URL} did not answer ({type(e).__name__}). "
                              "Is it running with qwen2.5:7b?")
        except (OSError, ValueError) as e:
            raise PlayerError(f"Ollama at {OLLAMA_URL} did not answer ({type(e).__name__}). "
                              "Is it running with qwen2.5:7b?")
    return ""


ANSWERS_BACKUP = 5             # the backup ask asks for this many words, best first
NOISE_WORDS = {"ANSWER", "ANSWERS", "PASS", "GUESS", "WORD", "WORDS", "OPTION", "OPTIONS"}


def answer_words(reply):
    """The words in the reply, in order: the first real word on each line (or after a comma or
    semicolon). Repeats are dropped."""
    out = []
    for line in re.split(r"[\n,;]+", reply or ""):
        words = [w.upper() for w in re.findall(r"[A-Za-z]+", line)]
        words = [w for w in words if w not in NOISE_WORDS]
        if words and words[0] not in out:
            out.append(words[0])
    return out


def first_word(reply):
    """The one word the model gave, in capitals. '' for PASS or anything unusable."""
    text = (reply or "").strip().upper()
    if not text or text.startswith("PASS"):
        return ""
    found = re.findall(r"[A-Z]+", text)
    return found[0] if found else ""


COMMON_WORDS = STOPWORDS | {
    "headline", "before", "since", "until", "while", "during", "under", "against", "between",
    "through", "again", "just", "only", "even", "still", "there", "here", "they", "them",
    "these", "those", "will", "would", "could", "should", "been", "being", "does", "did",
    "said", "says", "more", "most", "many", "much", "some", "such", "other", "others", "every",
    "where", "very", "make", "made", "take", "took", "come", "came",
}


def same_length(clue, texts, length):
    """Words in the texts with the right length (any letters). Common words and the clue's own
    words are left out, since the answer is never in its own clue. Each word once."""
    clue_words = {w.upper() for w in re.findall(r"[A-Za-z]+", clue)}
    seen, found = set(), []
    for text in texts:
        for raw in re.findall(r"[A-Za-z]+", text):
            word = raw.upper()
            if len(word) != length or word in seen or word in clue_words:
                continue
            if raw.lower() in COMMON_WORDS:
                continue
            seen.add(word)
            found.append(word)
    return found


def candidates(clue, texts, length, pattern):
    """The words from same_length that also fit the known letters."""
    return [w for w in same_length(clue, texts, length) if fits(w, length, pattern)]


MIN_LIST = 3    # the word list is sent only when at least this many words have the right length


def prompt_for(clue, length, pattern, texts, words, ask_for="one"):
    """words: the list to send (the words that fit the known letters), or [] for no list.
    ask_for="one": one answer (the first ask). "five": the backup ask, five words."""
    shown = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1)) or "(no texts)"
    listed = ""
    if words:
        listed = (f"Words in the texts with {length} letters that fit the known letters: "
                  + ", ".join(words) + "\n")
    hint = ("The answer is usually one of the listed words. Pick the one that fits the clue. "
            "Another word is allowed. ") if words else ""
    if ask_for == "one":
        final = (f"Always answer with one word of exactly {length} letters. Use the texts first. "
                 "If they don't help, give your best guess.")
    else:
        final = (f"Give {ANSWERS_BACKUP} different words of exactly {length} letters that fit the "
                 "pattern, best first, one per line. Use the texts first.")
    return ("You are solving one crossword clue. The texts may help.\n"
            f"Clue: {clue}\n"
            f"Answer: {length} letters. Known letters: {pattern} (_ means unknown).\n"
            f"{listed}"
            f"Texts:\n{shown}\n\n"
            f"{hint}"
            f"{final}")


def fits(word, length, pattern):
    """True if the word has the right length and matches every known letter."""
    return len(word) == length and all(p in ("_", c) for p, c in zip(pattern, word))


def guess_word(clue, length, pattern, texts, ask):
    """First ask for one word. If it does not fit the length or the known letters (or is empty),
    ask for ANSWERS_BACKUP words, best first, and use the first that fits. If none fits and a
    word list was sent, use the list word from the best-matching text: the first text, in the
    order the texts were given, that has a listed word. Otherwise the guess is ''. No PASS.
    The word list is sent only when at least MIN_LIST words in the texts have the right length;
    then the list holds the ones that also fit the known letters, even if only one or two."""
    same = same_length(clue, texts, length)
    listed = candidates(clue, texts, length, pattern) if len(same) >= MIN_LIST else []
    word = first_word(ask(prompt_for(clue, length, pattern, texts, listed)))
    if fits(word, length, pattern):
        return word
    for word in answer_words(ask(prompt_for(clue, length, pattern, texts, listed,
                                            ask_for="five"))):
        if fits(word, length, pattern):
            return word
    if listed:
        for text in texts:
            for raw in re.findall(r"[A-Za-z]+", text):
                if raw.upper() in listed:
                    return raw.upper()
    return ""


# ---------- the game ----------

def known_count(pattern):
    return sum(ch != "_" for ch in pattern)


def play_persona(words, texts_for, order, ask, judge, limit):
    """Play the words in this order, one guess each. Then a second chance: each missed word
    is tried once more, but only if crossing words have given it a new known letter since.
    judge(word_id, guess) -> bool is the checker; the model never sees it. Wrong or empty
    guesses are misses in a row. limit=None means no giving up; a fan who has given up never
    returns. Returns (attempts, gave_up, words_solved)."""
    known, attempts, streak, solved = {}, [], 0, 0
    by_id = {w["id"]: w for w in words}
    tried_with = {}          # word id -> its known-letter pattern at the last miss
    missed = []

    def attempt(wid):
        nonlocal streak, solved
        w = by_id[wid]
        pattern = pattern_for(w, known)
        guess = guess_word(w["clue"], w["length"], pattern, texts_for(wid), ask)
        attempts.append({"word": wid, "guess": guess})
        if judge(wid, guess):
            solved += 1
            streak = 0
            for cell, letter in zip(cells_of(w), guess):
                known[cell] = letter
            return True
        streak += 1
        tried_with[wid] = pattern
        return False

    for wid in order:
        if limit is not None and streak >= limit:
            break
        if not attempt(wid):
            missed.append(wid)
    for wid in missed:
        if limit is not None and streak >= limit:
            break
        if known_count(pattern_for(by_id[wid], known)) > known_count(tried_with[wid]):
            attempt(wid)
    gave_up = limit is not None and streak >= limit
    return attempts, gave_up, solved


def check_guess(answer, guess):
    """The checker: True if the guess is the answer (ignoring case and spaces)."""
    return (guess or "").strip().upper() == answer


# ---------- running the real puzzle ----------

def play_day(date, ask=ollama_ask, puzzle_dir=PUZZLE_DIR, news_dir=NEWS_DIR):
    """Play the three fans and save the plays in the puzzle JSON. The texts each clue showed
    go to a separate file. Returns (puzzle, texts)."""
    puzzle = load_puzzle(puzzle_dir, date)
    articles = load_news(news_dir, date)
    view = public_view(puzzle)
    answers = {w["id"]: w["answer"] for w in puzzle["words"]}
    judge = lambda wid, guess: check_guess(answers[wid], guess)  # noqa: E731
    plays, texts = [], {}
    for persona, (topic, limit) in PERSONAS.items():
        units = units_for(articles, topic)
        found = {w["id"]: best_units(w["clue"], units) for w in view}
        shown = {w["id"]: texts_for_clue(w["clue"], units, articles) for w in view}
        top = {wid: (hits[0][0] if hits else 0) for wid, hits in found.items()}
        order = sorted(top, key=lambda wid: -top[wid])   # strongest search match first
        attempts, gave_up, solved = play_persona(view, lambda wid: shown[wid], order, ask,
                                                 judge, limit)
        plays.append({"persona": persona, "attempts": attempts, "gave_up": gave_up,
                      "words_solved": solved})
        texts[persona] = shown
    puzzle["plays"] = plays
    save_json(os.path.join(puzzle_dir, f"{date}.json"), puzzle)
    save_json(os.path.join(puzzle_dir, f"{date}.player-texts.json"), texts)
    return puzzle, texts


def load_puzzle(puzzle_dir, date):
    path = os.path.join(puzzle_dir, f"{date}.json")
    if not os.path.exists(path):
        raise PlayerError(f"{path} not found. Build the puzzle first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_news(news_dir, date):
    path = os.path.join(news_dir, f"{date}.json")
    if not os.path.exists(path):
        raise PlayerError(f"{path} not found. Run news.py for that date first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["articles"]


def save_json(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


# ---------- the exam (for the user only) ----------

def run_exam(date, ask=ollama_ask, puzzle_dir=PUZZLE_DIR, news_dir=NEWS_DIR):
    """Three tests on every word in the day's pool (from details.json):
    a) the player gets the exact fact quote, with the article's headline;
    b) no news at all;
    c) each fan, with its own news, no giving up, counted by word type.
    Each word is guessed on its own (no crossing letters), so no answer is used to help."""
    details_path = os.path.join(puzzle_dir, f"{date}.details.json")
    if not os.path.exists(details_path):
        raise PlayerError(f"{details_path} not found. Build the puzzle first.")
    with open(details_path, encoding="utf-8") as f:
        pool = json.load(f)["pool"]
    articles = load_news(news_dir, date)

    def judged(entry, guess):
        return check_guess(entry["answer"], guess)

    def solved(texts_for):
        count = 0
        for entry in pool:
            guess = guess_word(entry["clue"], len(entry["answer"]), "_" * len(entry["answer"]),
                               texts_for(entry), ask)
            count += judged(entry, guess)
        return count

    results = {
        "words": len(pool),
        "a_exact_quote": solved(lambda e: [f"Headline: {e['source_title']}\n{q}"
                                           for q in e["fact_quotes"]]),
        "b_no_news": solved(lambda e: []),
        "c_by_fan": {},
    }
    for persona, (topic, _) in PERSONAS.items():
        units = units_for(articles, topic)
        by_cell = collections.Counter()
        total = collections.Counter()
        for entry in pool:
            shown = texts_for_clue(entry["clue"], units, articles)
            guess = guess_word(entry["clue"], len(entry["answer"]), "_" * len(entry["answer"]),
                               shown, ask)
            cell = (entry["topic"], entry["type"])
            total[cell] += 1
            by_cell[cell] += judged(entry, guess)
        results["c_by_fan"][persona] = {c: (by_cell[c], total[c]) for c in WORD_CELLS}
    return results


def print_exam(results, seconds):
    n = results["words"]
    print(f"EXAM: the full pool of {n} words for this day")
    print(f"  a) exact fact quote (with its headline): {results['a_exact_quote']}/{n} "
          f"({100 * results['a_exact_quote'] / n:.0f}%)")
    print(f"  b) no news at all:                       {results['b_no_news']}/{n} "
          f"({100 * results['b_no_news'] / n:.0f}%)")
    print("  c) by fan, topic and word type (no giving up):")
    for persona, by_cell in results["c_by_fan"].items():
        cells = ", ".join(f"{t} {ty} {solved}/{total}"
                          for (t, ty), (solved, total) in by_cell.items())
        print(f"     {persona:<22} {cells}")
    print(f"  time: {seconds:.1f}s")


# ---------- command line ----------

def main(argv):
    parser = argparse.ArgumentParser(description="The player: three fans play a puzzle.")
    parser.add_argument("date", help="YYYY-MM-DD")
    parser.add_argument("--exam", action="store_true", help="test the player (for the user)")
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        if args.exam:
            results = run_exam(args.date)
            print_exam(results, time.monotonic() - started)
            return 0
        puzzle, _ = play_day(args.date)
    except PlayerError as e:
        print(f"STOPPED: {e}")
        return 1
    errors = check(puzzle)
    for p in puzzle["plays"]:
        print(f"{p['persona']:<22} solved {p['words_solved']}, gave up: {p['gave_up']}")
        for a in p["attempts"]:
            print(f"   {a['word']:>3}  guess {a['guess'] or '(pass)':<12}")
    print("checker:", "PASS" if not errors else "FAIL " + "; ".join(errors))
    print(f"time: {time.monotonic() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
