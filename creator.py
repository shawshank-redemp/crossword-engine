"""The creator: builds one 9x9 crossword from one day's news.

Gemini writes candidate words and clues from the articles. Each clue is checked by code, then
by the judge, a news-free solver and an open-book solver; a failed clue gets one rewrite and
all checks again. The words that pass are placed on a grid (grid.py) and the grid closest to
the target fan scores is saved with the puzzle and its details.

Usage:
    python3 creator.py --test          # one tiny Gemini call
    python3 creator.py 2026-12-23      # build the puzzle for that day

Reads GEMINI_API_KEY and GEMINI_MODEL from .env. The key is never printed.
Only reads memory.json; never writes it. Standard library only.
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request

from grid import build_clean_grid, build_grid, GridError
from news import TONE_NEWS, TONE_REVIEWS

ROOT = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(ROOT, ".env")
NEWS_DIR = os.path.join(ROOT, "news")
CACHE_DIR = os.path.join(ROOT, "cache")
PUZZLE_DIR = os.path.join(ROOT, "puzzles")
MEMORY_PATH = os.path.join(ROOT, "memory.json")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CACHE_VERSION = "facts-v3"               # bump when prompts or rules change
LONG_WAITS = [10, 30, 60]                # seconds before retry 1, 2, 3 after a 503, a timeout or a per-minute 429
MAX_RETRIES = len(LONG_WAITS)            # retries after the first try (same cap for every kind of failure)
SHORT_WAIT = 2                           # seconds for a reply that was not usable JSON
TIMEOUT_SECONDS = 180                    # per Gemini call
NO_RETRY_CODES = {400, 401, 403, 404}    # these will not fix themselves: stop at once
MIN_GAP_SECONDS = 5                      # at least this long from one Gemini call to the next
DAILY_MARKERS = ("perday", "per day")    # in a 429 reply: a daily limit, stop at once
MINUTE_MARKERS = ("perminute", "per minute")  # in a 429 reply: a per-minute limit, wait and retry
TIMINGS = collections.Counter()          # seconds spent per stage in this run
CALLS = collections.Counter()            # Gemini replies used per stage in this run
REQUESTS = collections.Counter()         # HTTP requests sent per stage (retries included)
CACHED = collections.Counter()           # replies taken from cache/ per stage
TOKENS = collections.Counter()           # tokens Gemini reported for this run
_LAST_CALL = [None]                      # time the last Gemini request started
BUDGET = {"active": False}          # the request limit applies while a puzzle is built
FAILURES = []                           # every failed request: stage, topic, attempt, reason

TOPICS = ["sports", "entertainment", "current_affairs"]
FANS = ["sports_fan", "entertainment_fan", "current_affairs_fan"]
ANSWERS_PER_TOPIC = 24     # ask Gemini for this many entries per topic
ASK_PER_TYPE = 10          # ... and at least this many with source headline, and this many with source article
SOURCES = ("headline", "article")   # where a clue's facts come from (this is the word's type)
COPY_WORDS = 5             # a headline clue may not repeat this many headline words in a row
MIN_PER_TYPE = {"headline": 5, "article_only": 4}   # each topic's pool needs at least this many of each type
MAX_WORD_ROUNDS = 4        # word-writing rounds per topic: round 1 for all, then only short topics
CHECK_BATCH = 10           # clues per judge, solve or rewrite request (never more, never empty)
REQUEST_LIMIT = 70         # successful Gemini replies per puzzle (a reply that was used)
FAILURE_LIMIT = 40         # failed Gemini attempts per puzzle (503, timeout, bad reply, 429): counted apart
GRID_ATTEMPTS = 15         # build_grid restarts per seed (saves time)
OPENING_PARAGRAPHS = 3     # an answer in the opening counts as important
SENTENCES_PER_PARAGRAPH = 3  # news.py keeps no paragraph breaks, so this approximates one
KINDS = ("public_person", "private_person", "child", "team", "place", "title", "event", "word")
BANNED_KINDS = {"child", "private_person"}   # never used as answers
PUBLIC_PERSON = "public_person"              # at most half of a topic's answers
MIN_PRIMARY_ARTICLES = 3   # below this, a topic also gets feature articles
WORDS_IN_GRID = 8
MAX_SEEDS = 1000                 # grid search: seeds 0, 1, 2, ... at most this many
GRID_TARGET = 50                 # stop the search once this many usable grids are found
MIN_USABLE_GRIDS = 10            # below this, a second search looks for clean grids
SECOND_SEARCH_SEEDS = 5000      # second search: at most this many quick tries per step
MAX_EXTRA_ROUNDS = 3             # more word rounds if the words so far do not make enough grids
READY_TRIES = 1500               # quick grid tries used to see whether the words make enough grids
READY_GRIDS = 5                  # ... enough means at least this many different clean grids
SEEDS = range(MAX_SEEDS)
TARGET_SCORE = 5.5
DEFAULT_CHANCE = 0.5


class CreatorError(Exception):
    """A clear stop. Nothing is saved when this is raised."""


class DailyLimitError(CreatorError):
    """Gemini's daily free limit is used up. Stop at once; --resume continues later."""


class RequestLimitReached(CreatorError):
    """The puzzle's Gemini request limit is used up. Build with the words already checked."""


class _Retriable(Exception):
    """Gemini failed in a way that may pass on retry. slow=True means a long wait
    (503, 429, timeouts); slow=False means a short wait (unusable reply)."""

    def __init__(self, reason, slow=True):
        super().__init__(reason)
        self.slow = slow


class _Fatal(Exception):
    """Gemini refused the request; retrying will not help."""


# ---------- settings and Gemini ----------

def read_settings():
    """Read GEMINI_API_KEY and GEMINI_MODEL from .env. Never prints them."""
    values = {}
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, encoding="utf-8") as f:
            for line in f:
                if "=" not in line or line.lstrip().startswith("#"):
                    continue
                name, value = line.split("=", 1)
                name = name.strip()
                if name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
                    values[name] = value.strip().strip('"').strip("'")
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        if not values.get(name):
            raise CreatorError(f"{name} is missing from .env")
    return values["GEMINI_API_KEY"], values["GEMINI_MODEL"]


def _quota_reply(err):
    """Return 'daily', 'minute' or None for a 429. Reads the error reply, but only
    returns the quota id and the kind of limit, never the rest of the reply."""
    try:
        text = err.read().decode("utf-8", "replace")
    except Exception:
        text = ""
    finally:
        err.close()
    found = re.search(r'"quotaId"\s*:\s*"([^"]+)"', text)
    quota_id = found.group(1) if found else "unknown quota"
    low = text.lower()
    if any(m in low for m in DAILY_MARKERS):
        return "daily", quota_id
    if any(m in low for m in MINUTE_MARKERS):
        return "minute", quota_id
    return None, quota_id


def _count_tokens(payload):
    meta = payload.get("usageMetadata") if isinstance(payload, dict) else None
    if not isinstance(meta, dict):
        return
    for field, name in (("promptTokenCount", "prompt"), ("candidatesTokenCount", "output"),
                        ("totalTokenCount", "total")):
        try:
            TOKENS[name] += int(meta.get(field) or 0)
        except (TypeError, ValueError):
            pass


def _post(prompt, key, model):
    """One call to Gemini. Returns the reply text. Errors never include the key or URL."""
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }).encode("utf-8")
    req = urllib.request.Request(
        GEMINI_URL.format(model=model), data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code in NO_RETRY_CODES:
            raise _Fatal(f"HTTP {e.code}")
        if e.code == 429:
            kind, quota_id = _quota_reply(e)
            if kind == "daily":
                raise _Fatal(f"HTTP 429, DAILY limit used up ({quota_id}); "
                             "waiting will not fix it until the quota resets")
            if kind == "minute":
                raise _Retriable(f"HTTP 429, per-minute limit ({quota_id})", slow=True)
            raise _Fatal(f"HTTP 429, limit type not clear from the reply ({quota_id}); not retrying")
        raise _Retriable(f"HTTP {e.code}", slow=True)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise _Retriable(type(e).__name__, slow=True)
    _count_tokens(payload)
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError, TypeError):
        raise _Retriable("reply had no text", slow=False)


def _pace(sleep):
    """Leave at least MIN_GAP_SECONDS from the start of one Gemini request to the next."""
    last = _LAST_CALL[0]
    if last is not None and MIN_GAP_SECONDS > 0:
        gap = MIN_GAP_SECONDS - (time.monotonic() - last)
        if gap > 0:
            sleep(gap)
    _LAST_CALL[0] = time.monotonic()


def _parse(text):
    """Turn the reply text into a dict. Strips code fences if present."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except ValueError:
        raise _Retriable("reply was not JSON", slow=False)
    if isinstance(data, list):                 # some replies are a bare list of results
        data = {"results": data}
    if not isinstance(data, dict):
        raise _Retriable("reply was not a JSON object", slow=False)
    return data


def _wait_for(attempt, slow):
    """Seconds to wait before retry number attempt+1: 10, 30 then 60 after a 503, a timeout or a
    per-minute 429; 2 seconds after a reply that was not usable JSON."""
    if not slow:
        return SHORT_WAIT
    return LONG_WAITS[attempt]


def gemini_json(prompt, key, model, stage="call", topic="", post=_post, sleep=time.sleep,
                cache_dir=CACHE_DIR, log=print):
    """Ask Gemini for a JSON object. Uses the cache, retries up to MAX_RETRIES times.
    Prints the stage, topic and time for each call. Errors name the stage."""
    label = f"{stage} {topic}".strip()
    where = f"stage '{stage}'" + (f" for {topic}" if topic else "")
    # The key covers the cache version, model, stage and the full prompt, so changing any
    # prompt or rule means old replies are not reused.
    key_text = f"{CACHE_VERSION}\n{model}\n{stage}\n{prompt}"
    path = os.path.join(cache_dir, hashlib.sha256(key_text.encode()).hexdigest() + ".json")
    if os.path.exists(path):
        log(f"  {label}: cached")
        CACHED[stage] += 1
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    started = time.monotonic()
    last = "unknown"
    for attempt in range(MAX_RETRIES + 1):
        if BUDGET["active"] and sum(CALLS.values()) >= REQUEST_LIMIT:
            raise RequestLimitReached(f"the limit of {REQUEST_LIMIT} successful Gemini replies for this "
                                      f"puzzle was reached ({where})")
        if BUDGET["active"] and len(FAILURES) >= FAILURE_LIMIT:
            raise RequestLimitReached(f"the limit of {FAILURE_LIMIT} failed Gemini attempts for this "
                                      f"puzzle was reached ({where})")
        _pace(sleep)
        REQUESTS[stage] += 1
        try:
            data = _parse(post(prompt, key, model))
        except _Fatal as e:
            if "DAILY limit" in str(e):
                raise DailyLimitError(f"Gemini's DAILY limit is used up at {where} ({e}). "
                                      "Stopping cleanly; nothing saved for this round.")
            raise CreatorError(f"Gemini refused the request at {where} ({e}). "
                               "Stopping; nothing saved.")
        except _Retriable as e:
            last = str(e)
            FAILURES.append({"stage": stage, "topic": topic, "attempt": attempt + 1, "reason": last})
            if attempt == MAX_RETRIES:
                break
            wait = _wait_for(attempt, e.slow)
            log(f"  {label}: {last}; retry {attempt + 1} of {MAX_RETRIES} in {wait:.0f}s")
            sleep(wait)
            continue
        seconds = time.monotonic() - started
        TIMINGS[stage] += seconds
        CALLS[stage] += 1
        log(f"  {label}: done in {seconds:.1f}s")
        os.makedirs(cache_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return data
    raise CreatorError(f"Gemini still failing at {where} after {MAX_RETRIES} retries "
                       f"({last}). Stopping; nothing saved. Rerunning reuses cached replies.")


def make_ask(key, model):
    """The function the pipeline calls: ask(prompt, stage, topic) -> dict."""
    return lambda prompt, stage, topic="": gemini_json(prompt, key, model, stage=stage, topic=topic)


# ---------- prompts (no fan or reader information goes in here) ----------

ANSWER_RULES = (
    f"Write crossword entries from the news articles below. Each entry has: an answer, a clue, "
    "the id of the article it comes from, a kind, and 1 or 2 fact_quotes.\n"
    "Answer rules: one single word, 4 to 9 letters, A to Z only, and it must appear word for "
    "word in its article. The answer must be exactly what the clue asks for: if the clue asks for a "
    "job, the answer is a job (not a concert, a show or a company); if it asks for a team, a team; "
    "if it asks for a place, a place. Check this before anything else. The answer must be important to its story and fit the topic. Never a "
    "word that only appears in passing.\n"
    "Source: 'headline' if the clue uses only facts that are in the article's HEADLINE (then the "
    "fact_quotes is that headline, word for word, and the answer is in the headline; the clue must "
    "not copy the headline word for word); 'article' if the clue uses facts from the article text "
    "(then fact_quotes are 1 or 2 exact sentences from the text).\n"
    "Kind: one of public_person (a well-known public figure in the news), private_person, child, "
    "team, place, title, event, word.\n"
    "Never use children or private people as answers: do not write an entry for a child or a "
    "private person at all.\n"
    "Mix the answers: at most half may be public_person. The rest should be teams, places, titles, "
    "events or ordinary words that are important to the story.\n"
    "Prefer answers that many people would recognise: well-known names, clubs, places and everyday "
    "words. Avoid obscure names, such as a minor official, when a better answer is in the story.\n"
    "Headlines: prefer articles whose headline reports one clear event and names a person, team, "
    "place, company or title. Avoid reviews, opinion pieces, quizzes, lists and feature stories. When "
    "such an article names a person, team, place, company or title, prefer that name as the answer "
    "over a common word. If there are not enough clear headlines, use the others.\n"
    "Clue rules: straight clues only, like a plain newspaper clue: no cryptic style, no wordplay, "
    "no anagrams, no hidden words. Use everyday words that a 15-year-old understands. The clue has "
    "15 words at most. Names from the news are welcome.\n"
    "Each clue states ONE specific fact from the article (who, what, where, a result or a number), "
    "and that fact must be what leads to the answer. Never give a general description that anyone "
    "could guess without the news, such as 'Scottish city' or 'Merseyside team'. Pure dictionary "
    "definitions are not allowed. The clue must be true and must not contain the answer.\n"
    "Style example (no answer or news fact here, only the style): Bad: 'Atomic repository "
    "remediation expenditure increases substantially' (jargon, too long). Good: 'Nuclear site job "
    "whose cost has jumped this year' (plain, short, one fact).\n"
    "Puzzles should be fun: never write clues about deaths, violence, or ethnic or religious groups.\n"
    "Never write clues about illness, injury details, or someone's private life. A sports clue may "
    "say that a player misses a match.\n"
    "Never put a blank such as ____ in a clue: write the clue in full, without the answer.\n"
    "Clue style: plain, natural English, like a newspaper crossword clue: short, specific, lively, "
    "and easy to understand at first reading. Never mention the headline, the article, a review or "
    "a news report. Three good examples (each with a made-up news fact; these are not from today's "
    "news, and their answers must not be used):\n"
    "  News fact: 'Queues of six hours formed for the last chocolate eclair at a Leeds bakery.' "
    "Answer ECLAIR. Clue: 'Cake that kept Leeds shoppers queuing for six hours'.\n"
    "  News fact: 'Lightning struck the Blackpool Tower clock and stopped it for the first time since "
    "1958.' Answer CLOCK. Clue: 'Timepiece that a lightning strike stopped for the first time since "
    "1958'.\n"
    "  News fact: 'Storm Hilda cut power to 20,000 homes across Cornwall on Tuesday.' Answer STORM. "
    "Clue: 'Weather system that left 20,000 Cornish homes in the dark'.\n"
    "No clue may copy 5 or more words in a row from the article: write the clue in your own words.\n"
    "Use the complete name or word as the answer, never part of a longer name: APPLE is not "
    "allowed for the newspaper 'Apple Daily'. The surname of a well-known person is fine.\n"
    "fact_quotes: copy 1 or 2 exact sentences from the article that support the clue. Every number "
    "or year in the clue must appear in one of the fact_quotes. Every name in the clue must appear "
    "in the article. The other words of the clue do not need to match the quotes.\n"
    f"Give {ANSWERS_PER_TOPIC} entries per topic: at least {ASK_PER_TYPE} with source headline and "
    f"at least {ASK_PER_TYPE} with source article.\n"
    'Reply with JSON only: {"words": [{"answer": "...", "clue": "...", "article_id": "...", '
    '"source": "headline" or "article", "kind": "...", "fact_quotes": ["..."]}]}'
)
JUDGE_RULES = (
    "For each ITEM, write these before the verdict, in this order, using the ARTICLE:\n"
    "(a) asks_for: the kind of thing the clue asks for, in a few words.\n"
    "(b) answer_is_kind: \"yes\" if the ANSWER is exactly that kind of thing, otherwise \"no\" "
    "(a job is not a concert, a team is not a place).\n"
    "(c) alternatives: other words that would fit this clue as well as the answer does, using the "
    "article. Write none if the answer is the only word that fits. If there are two or more, the clue "
    "is vague.\n"
    "(d) pointer: the distinctive detail in the clue that leads to this answer. A detail counts if it "
    "names something a reader can match to this answer alone: a named opponent, scorer, person, "
    "organisation, result, or a place together with a specific event. A generic description does not "
    "count (for example 'a factory', 'an English village', 'a plan', 'an action', 'a word that means "
    "dismissive'). Write none if the clue has no such detail, or if it is only a sentence from the news "
    "that does not lead to the answer.\n"
    "Then decide the verdict: whether the clue is true and clear for the article, uses a specific fact "
    "from the article, and the answer is important to the story and fits its topic. Reply with verdict "
    '"ok" only if all of that is true, and answer_is_kind is "yes", and pointer is not "none". Otherwise '
    "use one verdict: \"not_true\" (the clue is false; quote the exact sentence from the article that "
    "shows it), \"dictionary\" (the clue is only a dictionary definition with no fact from the article), "
    "\"unimportant\" (the answer is a passing word, not important to its story, or does not fit the "
    "topic), \"wrong_answer\" (the answer is not exactly what the clue asks for), \"no_pointer\" (the "
    "pointer is none: the clue is only a news sentence that does not lead to the answer), \"unsuitable\" "
    "(the clue is about war, attacks, deaths, crime, illness, injury details or someone's private life), "
    "\"wordplay\" (the clue is cryptic, or uses wordplay, an anagram or a hidden word), \"vague\" (the "
    "alternatives are two or more: a reader who has read the article could not tell which answer the "
    "clue means), or \"awkward\" (a 15-year-old would not understand the clue at first reading, or it is "
    "clumsy or longer than 15 words). The fact in the clue must be the one from the article that leads "
    "to the answer; reject a clue that a reader could solve without the news.\n"
    'Reply with JSON only: {"results": [{"i": 0, "asks_for": "...", "answer_is_kind": "yes" or "no", '
    '"alternatives": ["..."], "pointer": "...", "verdict": "ok" or "not_true" or "dictionary" or '
    '"unimportant" or "unsuitable" or "wordplay" or "wrong_answer" or "no_pointer" or "vague" or '
    '"awkward", "quote": "..."}]}'
)
SOLVE_RULES = (
    "For each ITEM you get a clue and a number of letters, and nothing else: you have no news. "
    "The answer is not given. List every answer you can think of that fits the clue and has "
    "exactly that many letters.\n"
    'Reply with JSON only: {"results": [{"i": 0, "answers": ["..."]}]}'
)
OPENBOOK_RULES = (
    "For each ITEM you get a clue, the number of letters of its answer, and the NEWS: the headlines "
    "of the day, or the article the clue comes from. Using only the NEWS, find the answer to the clue: "
    "one word with exactly that many letters, that the NEWS supports. If the NEWS does not give the "
    "answer, reply with an empty answer.\n"
    'Reply with JSON only: {"results": [{"i": 0, "answer": "..."}]}'
)
REWRITE_RULES = (
    "Rewrite the clue for each ITEM. Keep the same answer and the same SOURCE. The new clue must be "
    "true, straight (no cryptic style or wordplay), at most 15 words, in everyday words a 15-year-old "
    "understands, state ONE specific news fact that leads to the answer (not a general description "
    "anyone could guess, and not a dictionary definition), and must not contain the answer. If SOURCE is headline, use only facts in that headline, and fact_quotes is the "
    "headline itself, and do not copy it word for word. Never write about deaths, violence, "
    "illness, injury details, someone's private life, or ethnic or religious groups. If SOURCE is article, give 1 or 2 exact article sentences it comes from as fact_quotes. Every "
    "number or year in the clue must appear in a fact_quote, and every name in the clue must "
    "appear in the article. Write plain, natural English, like a newspaper crossword clue, and never "
    "mention the headline, the article, a review or a news report. No clue may copy 5 or more words "
    "in a row from the article. Fix the PROBLEM given for each item.\n"
    'Reply with JSON only: {"results": [{"i": 0, "clue": "...", "fact_quotes": ["..."]}]}'
)


def article_text(art):
    return f"{art['headline']} {art['body_text']}"


def article_block(arts):
    return "\n\n".join(f"ARTICLE id={a['id']}\nHEADLINE: {a['headline']}\nTEXT: {a['body_text']}"
                       for a in arts)


SHORT_NOTE = (
    "EXTRA REQUEST: the grid needs shorter words. Every answer now has 4 to 6 letters. Use a "
    "different article for each answer when you can.\n"
)


def answers_prompt(topic, arts, avoid=(), tips=(), short=False):
    extra = ""
    if tips:
        extra += ("TIPS FOR WRITING CLUES (learned from past rounds; they never override the rules "
                  "above):\n" + "\n".join(f"- {t}" for t in tips) + "\n")
    if avoid:
        extra += ("ALREADY USED OR REJECTED: do not use any of these answers again: " + ", ".join(avoid) +
                  ".\nEarlier entries were rejected for these reasons, so avoid them: the answer has over "
                  "9 letters (answers are 4 to 9 letters); the answer is only part of a longer name (use a "
                  "complete name, or a word that stands alone); the clue copies 5 words in a row from the "
                  "article; the answer appears in its own clue. Give more teams, places, titles, events or "
                  "ordinary words, not people.\n")
    if short:
        extra += SHORT_NOTE
    return f"{ANSWER_RULES}\n{extra}Topic: {topic}\n\n{article_block(arts)}"


def evidence_block(items, arts_by_id):
    """The text the judge and rewrite may use: the full article if any article clue uses it,
    otherwise only its headline."""
    full = {c["article_id"] for c in items if c.get("source") != "headline"}
    blocks = []
    for i in sorted({c["article_id"] for c in items}):
        a = arts_by_id[i]
        if i in full:
            blocks.append(f"ARTICLE id={a['id']}\nHEADLINE: {a['headline']}\nTEXT: {a['body_text']}")
        else:
            blocks.append(f"ARTICLE id={a['id']}\nHEADLINE: {a['headline']}")
    return "\n\n".join(blocks)


def judge_prompt(items, arts_by_id):
    lines = "\n".join(f"ITEM i={i} article_id={c['article_id']} CLUE: {c['clue']} ANSWER: {c['answer']} "
                      f"TOPIC: {c['topic']} SOURCE: {c.get('source', 'article')}"
                      for i, c in enumerate(items))
    return f"{JUDGE_RULES}\n\n{lines}\n\n{evidence_block(items, arts_by_id)}"


def solve_prompt(items, arts_by_id, headlines=None):
    """The solver gets the clues and the letter counts only, never the news: a clue that a
    solver can answer without the news does not use the news fact, so it fails. headlines is
    ignored (kept for the callers)."""
    lines = "\n".join(f"ITEM i={i} CLUE: {c['clue']} LETTERS: {len(c['answer'])}"
                      for i, c in enumerate(items))
    return f"{SOLVE_RULES}\n\n{lines}"


def rewrite_prompt(items, arts_by_id):
    lines = "\n".join(f"ITEM i={i} article_id={c['article_id']} CLUE: {c['clue']} ANSWER: {c['answer']} "
                      f"PROBLEM: {c['problem']} SOURCE: {c.get('source', 'article')}"
                      for i, c in enumerate(items))
    return f"{REWRITE_RULES}\n\n{lines}\n\n{evidence_block(items, arts_by_id)}"


# ---------- code checks ----------

def letters_only(text):
    return re.sub(r"[^a-z]", "", text.lower())


MAX_CLUE_WORDS = 15         # a clue is plain and short: 15 words at most
SENSITIVE = re.compile(
    r"\b(illness|ill|injur\w*|hamstring|hospital|surgery|chemotherapy|cancer|sick|medical|"
    r"divorc\w*|pregnan\w*|girlfriend|boyfriend|wife|husband)\b", re.IGNORECASE)
DEATH_VIOLENCE = re.compile(
    r"\b(died|dies|dead|death|deaths|killed|kills|murder|murdered|fatal|tragic|tragically|"
    r"passed away|funeral|suicide|stabbing|shooting|rape|abuse)\b", re.IGNORECASE)
BLANK = re.compile(r"_{2,}")    # a blank such as ____ in a clue
META_WORDS = re.compile(r"\b(headlines?|articles?|reviews?|reviewed|reviewing|news reports?)\b",
                        re.IGNORECASE)


def clue_check(answer, clue):
    """Return (kind, reason). kind is 'ok' or 'clue' (the clue can be rewritten)."""
    if not clue.strip():
        return "clue", "the clue is empty"
    if clue.rstrip().endswith("?"):
        return "clue", "the clue is a question, not a straight clue"
    if answer.lower() in letters_only(clue):
        return "clue", "the answer appears in its own clue"
    if META_WORDS.search(clue):
        return "clue", "the clue mentions the headline, article, review or news report"
    if SENSITIVE.search(clue):
        return "clue", "the clue is about illness, injury or someone's private life"
    if BLANK.search(clue):
        return "clue", "the clue has a blank in place of the answer"
    if len(clue.split()) > MAX_CLUE_WORDS:
        return "clue", f"the clue has more than {MAX_CLUE_WORDS} words"
    return "ok", None


def opening_text(body):
    """The first OPENING_PARAGRAPHS paragraphs. Paragraphs are split on blank lines if the
    text has them; otherwise about SENTENCES_PER_PARAGRAPH sentences count as a paragraph."""
    if "\n\n" in body:
        paragraphs = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
        return " ".join(paragraphs[:OPENING_PARAGRAPHS])
    sentences = re.split(r"(?<=[.!?])\s+", body.strip())
    return " ".join(sentences[:OPENING_PARAGRAPHS * SENTENCES_PER_PARAGRAPH])


def fold(text):
    """Accents removed, so Martínez becomes Martinez and Geneviève becomes Genevieve. Used on both
    sides of the whole-word and name checks."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


MONTHS_AND_DAYS = {"january", "february", "march", "april", "may", "june", "july", "august",
                   "september", "october", "november", "december", "monday", "tuesday", "wednesday",
                   "thursday", "friday", "saturday", "sunday"}


def important_word(answer, art):
    """True if the answer is in the headline, in the opening paragraphs, or appears at least
    twice in the article. A word that appears once, later on, in passing is not important."""
    pattern = re.compile(rf"\b{answer}\b", re.IGNORECASE)
    if pattern.search(fold(art["headline"])) or pattern.search(fold(opening_text(art["body_text"]))):
        return True
    return len(pattern.findall(fold(art["body_text"]))) >= 2


MAX_QUOTES = 2
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NAME_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")


def clue_numbers(clue):
    return set(NUMBER.findall(clue))


def clue_names(clue):
    """Capitalised words in the clue, except its first word (which is always capitalised).
    Possessive 's is removed, so 'Timberlake's' gives 'Timberlake'. Accents are removed first, and
    month and weekday names are not names."""
    words = NAME_WORD.findall(fold(clue))[1:]
    names = []
    for w in words:
        name = re.sub(r"['\u2019]s$", "", w)
        if name[:1].isupper() and name != "I" and name.lower() not in MONTHS_AND_DAYS:
            names.append(name)
    return names


def copies_headline(clue, headline):
    """True if the clue repeats COPY_WORDS words of the headline in a row."""
    return copies_text(clue, headline)


def copies_text(clue, text):
    """True if the clue repeats COPY_WORDS words of the text in a row."""
    clue_words = re.findall(r"[a-z0-9]+", norm(clue))
    head = " " + " ".join(re.findall(r"[a-z0-9]+", norm(text))) + " "
    for i in range(len(clue_words) - COPY_WORDS + 1):
        run = " " + " ".join(clue_words[i:i + COPY_WORDS]) + " "
        if run in head:
            return True
    return False


def death_or_violence(text):
    """True if the text names a real death or serious violence (whole words, any case)."""
    return bool(DEATH_VIOLENCE.search(text or ""))


def clue_problem(word, art):
    """Reason the clue fails (it can be rewritten once), or None if it passes.
    A clue or headline about a death or serious violence fails (the word is never used).

    Article clues: 1 or 2 fact quotes, each a real line of the article.
    Headline clues: the fact quote is the headline itself, the clue does not copy it, and
    every name and number in the clue is in the headline.
    Both: every number or year in the clue is in a quote; every name is in the source text.
    The other words of the clue do not have to match the quotes."""
    if death_or_violence(word["clue"]) or death_or_violence(art["headline"]):
        return "the clue or its headline is about a death or serious violence"
    kind, reason = clue_check(word["answer"], word["clue"])
    if kind == "clue":
        return reason
    quotes = word.get("fact_quotes") or []
    if not quotes:
        return "no fact quote given"
    if word.get("source") == "headline":
        if any(norm(q) != norm(art["headline"]) for q in quotes):
            return "fact quote for a headline clue must be the headline itself"
        if copies_headline(word["clue"], art["headline"]):
            return f"headline clue copies {COPY_WORDS} words of the headline"
        source_text = art["headline"]
    else:
        source_text = article_text(art)
        article = norm(source_text)
        for q in quotes:
            if norm(q) not in article:
                return "fact quote is not a line in the article"
    if copies_text(word["clue"], article_text(art)):
        return f"clue copies {COPY_WORDS} words in a row from the article"
    quoted = " ".join(norm(q) for q in quotes)
    for num in sorted(clue_numbers(word["clue"])):
        if not re.search(rf"(?<![\d]){re.escape(num)}(?![\d])", quoted):
            return f"number {num} in the clue is not in a fact quote"
    for name in clue_names(word["clue"]):
        if not re.search(rf"\b{re.escape(fold(name))}\b", fold(source_text), re.IGNORECASE):
            where = "headline" if word.get("source") == "headline" else "article"
            return f'name "{name}" in the clue is not in the {where}'
    return None


SENTENCE_END = {".", "!", "?"}


def _is_name_word(tok):
    """A capitalised word that is not a month or weekday name."""
    return tok[:1].isupper() and tok.lower() not in MONTHS_AND_DAYS


def _in_longer_name(tokens, i):
    """True if the word at tokens[i] sits next to another capitalised word, as in 'Apple Daily'.
    A capitalised word that starts a sentence does not count, and neither does a month or weekday."""
    before = tokens[i - 1] if i > 0 else None
    after = tokens[i + 1] if i + 1 < len(tokens) else None
    if after and _is_name_word(after) and after not in SENTENCE_END:
        return True
    if before and _is_name_word(before) and before not in SENTENCE_END:
        start = tokens[i - 2] if i > 1 else None
        return start is not None and start not in SENTENCE_END
    return False


def part_of_longer_name(answer, text):
    """True only if the answer appears in the text and EVERY whole-word occurrence is part of a
    longer name. If it appears on its own at least once, this is False. Accents are removed."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'\u2019-]*|[.!?]", fold(text))
    found = in_name = 0
    for i, tok in enumerate(tokens):
        if tok.upper() == answer:
            found += 1
            if _in_longer_name(tokens, i):
                in_name += 1
    return found > 0 and in_name == found


def code_check(word, arts_by_id, taken):
    """Return (kind, reason). kind is 'ok', 'answer' (drop the word) or 'clue' (rewrite once)."""
    answer = word["answer"]
    if not re.fullmatch(r"[A-Z]{4,9}", answer):
        return "answer", "answer must be 4 to 9 letters, A to Z only"
    art = arts_by_id.get(word["article_id"])
    if art is None:
        return "answer", "article id is not in this topic"
    if not re.search(rf"\b{answer}\b", fold(article_text(art)), re.IGNORECASE):
        return "answer", "answer is not a whole word in its article"
    if word.get("kind") in BANNED_KINDS:
        return "answer", f"a {word['kind'].replace('_', ' ')} is never used as an answer"
    if word.get("kind") not in KINDS:
        return "answer", "answer kind is missing or not one of the allowed kinds"
    if death_or_violence(word["clue"]) or death_or_violence(art["headline"]):
        return "answer", "the clue or its headline is about a death or serious violence"
    if word.get("source") == "headline" and not re.search(rf"\b{answer}\b", fold(art["headline"]), re.IGNORECASE):
        return "answer", "headline clue but the answer is not in the headline"
    if word["kind"] != PUBLIC_PERSON and part_of_longer_name(answer, art["headline"] + ". " + art["body_text"]):
        return "answer", "answer is only part of a longer name in its article"
    if not important_word(answer, art):
        return "answer", "answer only appears in passing (once, and not in the headline or opening)"
    if answer in taken:
        return "answer", "answer is repeated"
    reason = clue_problem(word, art)
    return ("clue", reason) if reason else ("ok", None)


def norm(text):
    """Lower-case, single spaces, plain quotes, so quotes can be found in articles."""
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
            .replace("\u201c", '"').replace("\u201d", '"'))
    return " ".join(text.split()).lower()


def _by_index(data):
    out = {}
    for r in data.get("results", []) if isinstance(data, dict) else []:
        if isinstance(r, dict):
            try:
                out[int(r.get("i"))] = r
            except (TypeError, ValueError):
                pass
    return out


def judge_reasons(items, arts_by_id, ask):
    """Return {index: reason} for clues the judge rejects with a real quote.

    A complaint counts only if its quote is really in the article.
    """
    results = _by_index(ask(judge_prompt(items, arts_by_id), "judge"))
    reasons = {}
    for i, c in enumerate(items):
        r = results.get(i)
        if r is None:
            reasons[i] = "judge gave no answer for this clue"
            continue
        verdict = str(r.get("verdict", "")).lower()
        if str(r.get("answer_is_kind", "yes")).strip().lower() == "no":
            reasons[i] = "judge says the answer is not exactly the kind of thing the clue asks for"
            continue
        if verdict == "ok":
            continue
        if verdict == "no_pointer":
            reasons[i] = "judge says the clue is just a news sentence and does not point to the answer"
            continue
        if verdict == "dictionary":
            reasons[i] = "judge says the clue is only a dictionary definition, with no fact from the article"
            continue
        if verdict == "unimportant":
            reasons[i] = "judge says the answer is not important to its story or topic"
            continue
        if verdict == "unsuitable":
            reasons[i] = ("judge says the clue is about war, attacks, deaths, crime, illness, "
                          "injury or someone's private life")
            continue
        if verdict == "wrong_answer":
            reasons[i] = "judge says the answer is not exactly what the clue asks for"
            continue
        if verdict == "wordplay":
            reasons[i] = "judge says the clue is cryptic or uses wordplay"
            continue
        if verdict == "vague":
            reasons[i] = ("judge says the clue is too vague: it does not point to one story in the "
                          "article, or several answers fit it")
            continue
        if verdict == "awkward":
            reasons[i] = "judge says the clue is awkward, vague or hard to understand"
            continue
        quote = str(r.get("quote", "")).strip()
        if quote and norm(quote) in norm(article_text(arts_by_id[c["article_id"]])):
            reasons[i] = f'judge says the clue is not true; the article says: "{quote}"'
    return reasons


def solve_reasons(items, arts_by_id, ask, headlines=None):
    """Return {index: reason} for clues the news-free solver can answer: if the answer is in
    the solver's list, the clue does not need the news."""
    stage = "solve" if headlines is None else "solve-headline"
    results = _by_index(ask(solve_prompt(items, arts_by_id, headlines), stage))
    reasons = {}
    for i, c in enumerate(items):
        n = len(c["answer"])
        r = results.get(i)
        if r is None:
            reasons[i] = "solver gave no answer for this clue"
            continue
        fits = set()
        for a in r.get("answers", []) or []:
            word = str(a).strip().upper()
            if re.fullmatch(r"[A-Z]+", word) and len(word) == n:
                fits.add(word)
        if c["answer"] in fits:
            reasons[i] = "the clue can be answered without the news (the solver found the answer)"
    return reasons


def openbook_prompt(items, arts_by_id, headlines=None):
    """The open-book solver: the clue, the letter count and the NEWS (the headlines of the day
    for a headline clue; the clue's own article for an article clue). Never the answer."""
    lines = "\n".join(f"ITEM i={i} CLUE: {c['clue']} LETTERS: {len(c['answer'])} "
                      f"SOURCE: {c.get('source', 'article')}"
                      for i, c in enumerate(items))
    if headlines is not None:
        news = "HEADLINES OF THE DAY:\n" + "\n".join(f"- {h}" for h in headlines)
    else:
        news = article_block([arts_by_id[i] for i in sorted({c["article_id"] for c in items})])
    return f"{OPENBOOK_RULES}\n\n{lines}\n\nNEWS:\n{news}"


def openbook_reasons(items, arts_by_id, ask, headlines=None):
    """Return {index: reason} for clues the open-book solver cannot answer from the news. The
    answer must be exactly the word the clue asks for (letters only, the same spelling)."""
    stage = "openbook" if headlines is None else "openbook-headline"
    results = _by_index(ask(openbook_prompt(items, arts_by_id, headlines), stage))
    reasons = {}
    for i, c in enumerate(items):
        r = results.get(i)
        got = str((r or {}).get("answer", "")).strip().upper()
        c["openbook_reply"] = got                  # logged for every clue, pass or fail
        if got != c["answer"]:
            reasons[i] = "the clue does not lead to the answer from the news (open-book solve)"
    return reasons


# ---------- choosing words for one topic ----------

def topic_articles(articles, topic):
    """News, match reports and reviews. Features etc. only if the topic is short."""
    arts = [a for a in articles if a["topic"] == topic]
    primary = [a for a in arts if a.get("tone") in TONE_NEWS | TONE_REVIEWS]
    return primary if len(primary) >= MIN_PRIMARY_ARTICLES else arts


def generate_answers(topic, arts, ask, avoid=(), tips=(), follow_up=False, short=False):
    """One word-writing request for a topic. follow_up: a later round (stage answers-more)."""
    stage = "answers-more" if follow_up else "answers"
    data = ask(answers_prompt(topic, arts, avoid, tips, short), stage)
    raw = data.get("words")
    if not isinstance(raw, list):
        raise CreatorError(f"Gemini's reply for {topic} had no word list")
    words = []
    for w in raw:
        if isinstance(w, dict):
            words.append({
                "answer": str(w.get("answer", "")).strip().upper(),
                "clue": str(w.get("clue", "")).strip(),
                "article_id": str(w.get("article_id", "")).strip(),
                "source": str(w.get("source", "article")).strip().lower()
                if str(w.get("source", "")).strip().lower() in SOURCES else "article",
                "kind": str(w.get("kind", "")).strip().lower(),
                "fact_quotes": quotes_from(w),
                "topic": topic,
            })
    return words


def quotes_from(w):
    """The fact quotes from one reply item: a list (1 or 2 used) or a single string."""
    raw = w.get("fact_quotes")
    if raw is None:
        raw = [w.get("fact_quote")] if w.get("fact_quote") is not None else []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    quotes = [str(q).strip() for q in raw if str(q).strip()]
    return quotes[:MAX_QUOTES]


def chunks(items, size=CHECK_BATCH):
    """The items in groups of size. No group is empty, so no request is sent with nothing in it."""
    return [items[i:i + size] for i in range(0, len(items), size)]


def review(items, arts_by_id, ask, headlines=()):
    """Judge, then blind solve, the items that have no problem yet, in batches of CHECK_BATCH.
    The judge batches may mix topics. The solve is split into headline clues and article clues.
    Sets item['problem'] on failures, and item['judged'] / item['solved'] once a batch finished.
    Headline clues are solved from the day's headlines only; article clues from the articles."""
    todo = [c for c in items if not c.get("problem")]
    for part in chunks(todo):
        for i, reason in judge_reasons(part, arts_by_id, ask).items():
            part[i]["problem"] = reason
            part[i]["problem_stage"] = "judge"
        for c in part:
            c["judged"] = True
    todo = [c for c in todo if not c.get("problem")]
    groups = [([c for c in todo if c.get("source") != "headline"], None),
              ([c for c in todo if c.get("source") == "headline"], list(headlines))]
    for group, heads in groups:
        for part in chunks(group):
            for i, reason in solve_reasons(part, arts_by_id, ask, heads).items():
                part[i]["problem"] = reason
                part[i]["problem_stage"] = "solve"
            for c in part:
                c["solved"] = True
    # open-book: with the news and the letter count (never the answer), the solver must get it
    passed = [c for c in todo if not c.get("problem")]
    groups = [([c for c in passed if c.get("source") != "headline"], None),
              ([c for c in passed if c.get("source") == "headline"], list(headlines))]
    for group, heads in groups:
        for part in chunks(group):
            for i, reason in openbook_reasons(part, arts_by_id, ask, heads).items():
                part[i]["problem"] = reason
                part[i]["problem_stage"] = "openbook"
            for c in part:
                c["opened"] = True


def rewrite_clues(items, arts_by_id, ask):
    """One rewrite per failed clue, in batches of CHECK_BATCH. Keeps the same answer."""
    for part in chunks(items):
        results = _by_index(ask(rewrite_prompt(part, arts_by_id), "rewrite"))
        for i, c in enumerate(part):
            c["first_problem"] = c["problem"]
            c["first_stage"] = c.get("problem_stage")
            c["problem"] = None
            c["rewritten"] = True
            r = results.get(i)
            if r and str(r.get("clue", "")).strip():
                c["clue"] = str(r["clue"]).strip()
            if r:
                quotes = quotes_from(r)
                if quotes:
                    c["fact_quotes"] = quotes


def drop_record(c, reason, stage):
    """A rejected word, with the stage that rejected it and the reason."""
    record = {"topic": c["topic"], "answer": c["answer"], "clue": c["clue"],
              "article_id": c["article_id"], "stage": stage, "reason": reason,
              "openbook_reply": c.get("openbook_reply")}
    if c.get("first_problem"):
        record["first_problem"] = c["first_problem"]
        record["first_stage"] = c.get("first_stage")
    return record


def keep_record(c, arts_by_id):
    art = arts_by_id[c["article_id"]]
    return {"answer": c["answer"], "clue": c["clue"], "fact_quotes": c.get("fact_quotes", []),
            "source": c.get("source", "article"), "kind": c["kind"],
            "article_id": c["article_id"], "topic": c["topic"],
            "rewritten": bool(c.get("rewritten")), "first_problem": c.get("first_problem"),
            "openbook_reply": c.get("openbook_reply"),
            "checks": {"code": True, "judge": bool(c.get("judged")), "blind_solve": bool(c.get("solved")),
                       "open_book": bool(c.get("opened"))},
            "source_title": art["headline"], "source_url": art["url"],
            "source_date": art["published_date"]}


def generate_candidates(topic, arts, taken, ask, avoid=(), tips=(), follow_up=False, short=False):
    """One word-writing request for a topic, with the code checks on each entry. Returns
    (candidates, dropped). Candidates still need the judge and the solve."""
    arts_by_id = {a["id"]: a for a in arts}
    cands, dropped = [], []
    for w in generate_answers(topic, arts, ask, avoid, tips, follow_up, short):
        kind, reason = code_check(w, arts_by_id, taken | {c["answer"] for c in cands})
        if kind == "answer":
            dropped.append(drop_record(w, reason, "code"))
            continue
        w["problem"] = reason if kind == "clue" else None
        w["problem_stage"] = "code"
        cands.append(w)
    return cands, dropped


def repair(cands, arts_by_id, ask, headlines=()):
    """Each failed clue gets one rewrite (in batches), then the code check, then the judge and
    the solve again. The rewrite request does not list answers: it keeps each word's own answer."""
    failed = [c for c in cands if c.get("problem")]
    if not failed:
        return
    rewrite_clues(failed, arts_by_id, ask)
    for c in failed:
        c["problem"] = clue_problem(c, arts_by_id[c["article_id"]])
        c["problem_stage"] = "code"
        c["judged"] = c["solved"] = c["opened"] = False
    recheck = lambda prompt, stage: ask(prompt, "recheck-" + stage)  # noqa: E731
    review(failed, arts_by_id, recheck, headlines)


def finalize(cands, arts_by_id):
    """(accepted, dropped) for candidates. A candidate is accepted only if it passed the judge
    and the solve (and its rewrite, if it had one, was checked again)."""
    accepted, dropped = [], []
    for c in cands:
        if c.get("problem"):
            reason = c["problem"] + (" (after rewrite)" if c.get("rewritten") else "")
            dropped.append(drop_record(c, reason, c.get("problem_stage")))
        elif c.get("judged") and c.get("solved") and c.get("opened"):
            accepted.append(keep_record(c, arts_by_id))
        else:
            dropped.append(drop_record(c, "not checked: the request limit was reached", "limit"))
    return accepted, dropped


def limit_people(accepted):
    """At most half of a topic's answers are public people. Extra ones are dropped, last first."""
    kept, extra = list(accepted), []
    while True:
        people = [c for c in kept if c["kind"] == PUBLIC_PERSON]
        if len(people) <= len(kept) // 2:
            return kept, extra
        last = people[-1]
        kept.remove(last)
        extra.append(drop_record(last, "more than half of this topic's answers are public people",
                                 "mix"))


def named_child(answer, text):
    """True if the text gives this person an age under 18: 'Ana Lee, 11,' or '11-year-old Ana Lee'."""
    name, age = re.escape(answer), r"(?:[1-9]|1[0-7])"
    return bool(re.search(rf"\b{name}\b(?:\s+[A-Z][\w'-]+){{0,2}},\s+(?:aged\s+)?{age}\s*[,.)]", text, re.IGNORECASE) or
                re.search(rf"\b{age}[- ]year[- ]old\s+(?:[\w'-]+\s+){{0,3}}{name}\b", text, re.IGNORECASE))


def drop_children(accepted, arts_by_id):
    """Code check behind the 'no children' rule: a person whose article gives an age under 18."""
    kept, dropped = [], []
    for c in accepted:
        art = arts_by_id.get(c["article_id"])
        if art and c["kind"] == PUBLIC_PERSON and named_child(c["answer"], fold(article_text(art))):
            dropped.append(drop_record(c, "the person is a child", "code"))
        else:
            kept.append(c)
    return kept, dropped


# ---------- word types ----------

def clue_type(answer, headlines):
    """'headline' if the answer is in any headline of the day, otherwise 'article_only'.
    Code decides this from the answer alone."""
    pattern = re.compile(rf"\b{re.escape(answer)}\b", re.IGNORECASE)
    return "headline" if any(pattern.search(h) for h in headlines) else "article_only"


# ---------- grids ----------

def entry_cells(e):
    dr, dc = (0, 1) if e["direction"] == "across" else (1, 0)
    return [(e["row"] - 1 + dr * i, e["col"] - 1 + dc * i) for i in range(len(e["answer"]))]


def count_crossings(entries):
    """Number of cells that belong to both an across and a down word."""
    counts = collections.Counter(cell for e in entries for cell in entry_cells(e))
    return sum(1 for n in counts.values() if n > 1)


def _words_in(text):
    """The words of a text, lower case, accents removed."""
    return set(re.findall(r"[a-z]+", fold(text).lower()))


def clue_leak(entries):
    """True if an answer in entries appears in another entry's clue (ignoring case and accents)."""
    return any(a is not b and a["answer"].lower() in _words_in(b["clue"])
               for a in entries for b in entries)


def choose_grids(grids):
    """Keep grids with no clue leak. Prefer grids with at most one answer per news article; if
    there are none, keep grids that have two answers from one article (still no leak). Returns
    (grids, rule). With no grid without a leak, returns ([], rule) and the caller stops."""
    clean = [g for g in grids if not clue_leak(g["words"])]
    one_per_article = [g for g in clean
                       if len({w["article_id"] for w in g["words"]}) == len(g["words"])]
    if one_per_article:
        return one_per_article, "at most one answer per article"
    if clean:
        return clean, "two answers per article allowed (no grid with one per article)"
    return [], "no grid without a clue leak"


def build_all_grids(words, seeds, target=None):
    """Build one grid per seed, in the order of seeds. Skips seeds with no grid, and grids already
    seen. With target, stops as soon as choose_grids keeps at least that many usable grids.
    Returns (grids, stats): stats has the seeds tried, the usable grids and the duplicates."""
    pool = [w["answer"] for w in words]
    by_answer = {w["answer"]: w for w in words}
    grids, seen = [], set()
    failures = repeats = tried = 0

    def as_grid(res, seed):
        placed = [dict(by_answer[e["answer"]], id=e["id"], direction=e["direction"],
                       row=e["row"], col=e["col"]) for e in res["words"]]
        return {"seed": seed, "grid": res["grid"], "words": placed,
                "crossings": count_crossings(res["words"])}

    usable = 0
    for seed in seeds:
        tried += 1
        try:
            res = build_grid(pool, seed=seed, max_attempts=GRID_ATTEMPTS)
        except GridError:
            failures += 1
            continue
        key = tuple(res["grid"])
        if key in seen:
            repeats += 1
            continue
        seen.add(key)
        grids.append(as_grid(res, seed))
        if target is not None:
            usable = len(choose_grids(grids)[0])
            if usable >= target:
                break
    usable = len(choose_grids(grids)[0])
    second = 0
    if target is not None and usable < MIN_USABLE_GRIDS:
        # one answer per article first; if that gives nothing, only clue leaks are ruled out
        for same_article in (True, False):
            conflicts = word_conflicts(words, same_article)
            for seed in range(min(SECOND_SEARCH_SEEDS, 5 * tried)):
                second += 1
                res = build_clean_grid(pool, conflicts, seed)
                if res is None or tuple(res["grid"]) in seen:
                    continue
                seen.add(tuple(res["grid"]))
                grids.append(as_grid(res, MAX_SEEDS + second))
                usable = len(choose_grids(grids)[0])
                if usable >= target:
                    break
            if usable:
                break
    stats = {"seeds_tried": tried, "grid_failures": failures, "repeats_skipped": repeats,
             "unique_grids": len(grids), "usable_grids": usable, "target_usable": target,
             "max_seeds": MAX_SEEDS, "second_search_tries": second}
    return grids, stats


def word_conflicts(words, same_article):
    """{answer: answers that may not share a grid with it}: one is in the other's clue, or (with
    same_article) both come from one news article."""
    out = {w["answer"]: set() for w in words}
    for a in words:
        for b in words:
            if a is not b and (clue_leak([a, b]) or
                               (same_article and a["article_id"] == b["article_id"])):
                out[a["answer"]].add(b["answer"])
                out[b["answer"]].add(a["answer"])
    return out


# ---------- memory and scoring ----------

def load_chances(path=MEMORY_PATH):
    """Return (chances, status). A missing file gives ({}, 'missing')."""
    if not os.path.exists(path):
        return {}, "missing"
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except ValueError:
            raise CreatorError("memory.json is not valid JSON")
    chances = data.get("chances", {}) if isinstance(data, dict) else {}
    return (chances if isinstance(chances, dict) else {}), "loaded"


def load_tips(path=MEMORY_PATH):
    """{topic: [tip text, ...]} from memory.json. Missing file or no tips gives {}."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("tips", {}) if isinstance(data, dict) else {}
    out = {}
    for topic, items in (raw.items() if isinstance(raw, dict) else []):
        out[topic] = [t["text"] for t in items if isinstance(t, dict) and t.get("text")]
    return out


def fixed_rules_hash():
    """A hash of everything that must stay fixed: the prompts and rule texts, the checks, the
    word limits, the grid search settings and the goal. Timing and retry settings (LONG_WAITS,
    TIMEOUT_SECONDS and so on) are not included: they change speed, not the puzzles."""
    constants = {k: globals()[k] for k in (
        "TOPICS", "FANS", "ANSWERS_PER_TOPIC", "ASK_PER_TYPE", "MIN_PER_TYPE", "MAX_WORD_ROUNDS",
        "CHECK_BATCH", "REQUEST_LIMIT", "FAILURE_LIMIT", "COPY_WORDS", "WORDS_IN_GRID", "TARGET_SCORE",
        "DEFAULT_CHANCE", "MAX_QUOTES", "MAX_CLUE_WORDS", "OPENING_PARAGRAPHS",
        "SENTENCES_PER_PARAGRAPH", "SOURCES", "MIN_PRIMARY_ARTICLES", "PUBLIC_PERSON",
        "GRID_ATTEMPTS", "MAX_EXTRA_ROUNDS", "READY_TRIES", "READY_GRIDS", "MAX_SEEDS", "MIN_USABLE_GRIDS", "SECOND_SEARCH_SEEDS", "GRID_TARGET")}
    constants["KINDS"] = list(KINDS)
    constants["BANNED_KINDS"] = sorted(BANNED_KINDS)
    constants["MONTHS_AND_DAYS"] = sorted(MONTHS_AND_DAYS)
    constants["SENTENCE_END"] = sorted(SENTENCE_END)
    text = json.dumps([ANSWER_RULES, JUDGE_RULES, SHORT_NOTE, SOLVE_RULES, OPENBOOK_RULES, REWRITE_RULES, constants,
                       SENSITIVE.pattern, DEATH_VIOLENCE.pattern, META_WORDS.pattern, BLANK.pattern,
                       NUMBER.pattern, NAME_WORD.pattern],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def box_topic(topic, article_topic):
    """The topic a word's memory box uses: the word's own topic, or, if that is not one of
    TOPICS (for example 'other'), the topic of its article."""
    if topic in TOPICS:
        return topic
    if article_topic in TOPICS:
        return article_topic
    raise CreatorError(f"no topic for a word: {topic!r} (article {article_topic!r})")


def chance(chances, fan, topic, word_type):
    """A fan's chance for one memory box: fan x topic x type. Missing gives DEFAULT_CHANCE."""
    try:
        value = chances[fan][topic][word_type]
    except (KeyError, TypeError):
        value = None
    return value if isinstance(value, (int, float)) else DEFAULT_CHANCE


def fan_scores(words, chances):
    """Expected number of words each fan solves: the sum of their chances over the grid's words.
    words: dicts with topic and type."""
    return {fan: round(sum(chance(chances, fan, w["topic"], w["type"]) for w in words), 4)
            for fan in FANS}


def distance(scores):
    return sum((s - TARGET_SCORE) ** 2 for s in scores.values())


def pick_best(grids, prefer_box=None):
    """Closest scores to 5.5. Ties: more crossings, then lowest seed. In training rounds
    (prefer_box given, as (topic, type)) grids with at least one word of that box are preferred."""
    pool = grids
    if prefer_box:
        topic, word_type = prefer_box
        with_box = [g for g in grids
                    if any(w["topic"] == topic and w["type"] == word_type for w in g["words"])]
        pool = with_box or grids
    return min(pool, key=lambda g: (round(distance(g["scores"]), 9), -g["crossings"], g["seed"]))


# ---------- the whole run ----------


def type_counts(accepted, headlines):
    counts = {"headline": 0, "article_only": 0}
    for w in accepted:
        counts[clue_type(w["answer"], headlines)] += 1
    return counts


def load_day(date_str, news_dir=NEWS_DIR):
    path = os.path.join(news_dir, f"{date_str}.json")
    if not os.path.exists(path):
        raise CreatorError(f"{path} not found. Run news.py for that date first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ready_for_grid(accepted):
    """True if the accepted words make at least READY_GRIDS different clean grids in READY_TRIES
    quick tries (one answer per article, no clue leak). No Gemini call."""
    words = [w for t in TOPICS for w in limit_people(accepted[t])[0]]
    conflicts = word_conflicts(words, same_article=True)
    pool, found = [w["answer"] for w in words], set()
    for seed in range(READY_TRIES):
        res = build_clean_grid(pool, conflicts, seed)
        if res:
            found.add(tuple(res["grid"]))
            if len(found) >= READY_GRIDS:
                return True
    return False


def build_words(articles, headlines, ask, tips_by_topic):
    """Word rounds for all three topics. Round 1 writes words for every topic. Later rounds (at
    most MAX_WORD_ROUNDS in all) write again only for topics that are still short: fewer than
    MIN_PER_TYPE headline or article_only words. Then, if the words cannot make READY_GRIDS clean
    grids, up to MAX_EXTRA_ROUNDS more rounds ask all topics for shorter words. Each round's clues are checked together, in
    batches. At REQUEST_LIMIT, the words not fully checked are dropped and the rest is kept.
    Returns (accepted_by_topic, dropped, rounds_by_topic, limit_hit)."""
    all_by_id = {a["id"]: a for a in articles}
    topic_arts = {t: topic_articles(articles, t) for t in TOPICS}
    accepted = {t: [] for t in TOPICS}
    dropped, rounds, used = [], {t: 0 for t in TOPICS}, []
    round_cands, limit_hit = [], False

    def is_short(topic):
        counts = type_counts(accepted[topic], headlines)
        return any(counts[t] < MIN_PER_TYPE[t] for t in MIN_PER_TYPE)

    try:
        extra_rounds = 0
        for round_no in range(1, MAX_WORD_ROUNDS + MAX_EXTRA_ROUNDS + 1):
            todo = [t for t in TOPICS if round_no == 1 or is_short(t)]
            short = not todo or round_no > MAX_WORD_ROUNDS
            if short:
                # the normal rounds are over: go on only if the words cannot make enough grids
                if extra_rounds == MAX_EXTRA_ROUNDS or ready_for_grid(accepted):
                    break
                extra_rounds += 1
                todo = list(TOPICS)
                print(f"  too few grids from these words: extra word round {extra_rounds}", flush=True)
            round_cands = []
            for topic in todo:
                rounds[topic] += 1
                taken = {w["answer"] for t in TOPICS for w in accepted[t]}
                taken |= {c["answer"] for c in round_cands}
                cands, drp = generate_candidates(topic, topic_arts[topic], taken, ask, avoid=list(used),
                                                 tips=tips_by_topic.get(topic, ()),
                                                 follow_up=round_no > 1, short=short)
                used += [c["answer"] for c in cands] + [d["answer"] for d in drp]
                dropped += drp
                round_cands += cands
            review(round_cands, all_by_id, ask, headlines)
            repair(round_cands, all_by_id, ask, headlines)
            ok, drp = finalize(round_cands, all_by_id)
            dropped += drp
            for rec in ok:
                accepted[rec["topic"]].append(rec)
            round_cands = []
    except RequestLimitReached as e:
        limit_hit = True
        print(f"  {e}: stopping, keeping the words that passed every check", flush=True)
        ok, drp = finalize(round_cands, all_by_id)
        dropped += drp
        for rec in ok:
            accepted[rec["topic"]].append(rec)
    return accepted, dropped, rounds, limit_hit


def steps_summary():
    """Requests, replies used and cache hits for each step (stage) of this puzzle."""
    names = sorted(set(REQUESTS) | set(CALLS) | set(CACHED))
    return {n: {"requests": REQUESTS[n], "replies_used": CALLS[n], "cached": CACHED[n]} for n in names}


def run(date_str, ask, news_dir=NEWS_DIR, out_dir=PUZZLE_DIR, memory_path=MEMORY_PATH,
        seeds=SEEDS, prefer_box=None, name=None):
    """Build the puzzle. Returns (puzzle, details). Saves only when everything succeeded.
    prefer_box: training rounds only, (topic, type): grids with a word in that box are preferred.
    name: the file name and puzzle_id (for example final-1); default is the date."""
    started = time.monotonic()
    for counter in (TIMINGS, CALLS, REQUESTS, CACHED, TOKENS):
        counter.clear()
    FAILURES.clear()
    topic_tips = load_tips(memory_path)
    day = load_day(date_str, news_dir)
    articles = day["articles"]
    headlines = [a["headline"] for a in articles]

    BUDGET["active"] = True
    try:
        by_topic, dropped, rounds, limit_hit = build_words(articles, headlines, ask, topic_tips)
    finally:
        BUDGET["active"] = False

    shortages, accepted = {}, []
    for topic in TOPICS:
        acc, children = drop_children(by_topic[topic], {a["id"]: a for a in articles})
        acc, too_many = limit_people(acc)
        dropped += children + too_many
        counts = type_counts(acc, headlines)
        shortages[topic] = {t: MIN_PER_TYPE[t] - n for t, n in counts.items() if n < MIN_PER_TYPE[t]}
        if shortages[topic]:
            print(f"  SHORT {topic}: {shortages[topic]} (continuing with what we have)", flush=True)
        accepted += acc
    if len(accepted) < WORDS_IN_GRID:
        why = " The Gemini request limit was reached." if limit_hit else ""
        raise CreatorError(f"only {len(accepted)} usable words; a grid needs {WORDS_IN_GRID}.{why}")

    for w in accepted:
        # the type the memory learns: a word counts as "headline" only if it is in the headline of
        # its OWN story. In another story's headline, the clue does not lead a fan to it.
        w["type"] = clue_type(w["answer"], [w["source_title"]])

    grid_started = time.monotonic()
    grids, grid_stats = build_all_grids(accepted, seeds, target=GRID_TARGET)
    TIMINGS["grid"] = time.monotonic() - grid_started
    print(f"  grid: {len(grids)} unique grids from {grid_stats['seeds_tried']} seeds "
          f"in {TIMINGS['grid']:.1f}s", flush=True)
    grids, grid_rule = choose_grids(grids)
    print(f"  grid rule: {grid_rule}; {len(grids)} grids left", flush=True)
    if not grids:
        raise CreatorError("no grid could be built from these words without a clue leak")
    chances, memory_status = load_chances(memory_path)
    for g in grids:
        g["scores"] = fan_scores(g["words"], chances)
    best = pick_best(grids, prefer_box)

    puzzle = {
        "puzzle_id": name or f"creator-{date_str}",
        "news_date": date_str,
        "grid": best["grid"],
        "words": [{
            "id": w["id"], "direction": w["direction"], "row": w["row"], "col": w["col"],
            "answer": w["answer"], "clue": w["clue"], "topic": w["topic"],
            "source": {"title": w["source_title"], "url": w["source_url"],
                       "published_date": w["source_date"]},
        } for w in best["words"]],
        "plays": [],
    }
    details = {
        "date": date_str,
        "seed": best["seed"],
        "crossings": best["crossings"],
        "word_types": {w["id"]: w["type"] for w in best["words"]},
        "predicted_scores": best["scores"],
        "distance_from_target": round(distance(best["scores"]), 4),
        "fact_quotes": {w["id"]: w["fact_quotes"] for w in best["words"]},
        "memory": memory_status,
        "grid_stats": grid_stats,
        "grid_rule": grid_rule,
        "pool": [{"answer": w["answer"], "clue": w["clue"], "topic": w["topic"],
                  "type": w["type"], "kind": w["kind"], "fact_quotes": w["fact_quotes"],
                  "article_id": w["article_id"], "source_title": w["source_title"],
                  "source_url": w["source_url"], "source_date": w["source_date"],
                  "rewritten": w["rewritten"]} for w in accepted],
        "pool_sizes": {
            "total": len(accepted),
            "per_topic": dict(collections.Counter(w["topic"] for w in accepted)),
            "per_type": dict(collections.Counter(w["type"] for w in accepted)),
            "per_topic_type": {t: type_counts([w for w in accepted if w["topic"] == t], headlines)
                               for t in TOPICS},
            "per_kind": dict(collections.Counter(w["kind"] for w in accepted)),
        },
        "shortages": shortages,
        "rounds_by_topic": rounds,
        "request_limit": REQUEST_LIMIT, "failure_limit": FAILURE_LIMIT,
        "request_limit_reached": limit_hit,
        "requests_by_step": steps_summary(),
        "failed_requests": list(FAILURES),
        "rejected": dropped,
        "rewritten_and_kept": [w["answer"] for w in accepted if w["rewritten"]],
        "seconds": round(time.monotonic() - started, 1),
        "stage_seconds": {k: round(v, 1) for k, v in TIMINGS.items()},
        "stage_calls": dict(CALLS),
        "gemini": usage_summary(),
    }
    save_outputs(out_dir, name or date_str, puzzle, details)
    return puzzle, details


def save_outputs(out_dir, date_str, puzzle, details):
    """Write both files in one step, only after everything succeeded."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, date_str)
    files = [(base + ".json", puzzle), (base + ".details.json", details)]
    for path, data in files:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    for path, _ in files:
        os.replace(path + ".tmp", path)


def test_call():
    """One tiny Gemini call to check the key and model work."""
    key, model = read_settings()
    data = gemini_json('Reply with JSON only: {"ok": true}', key, model, stage="test")
    print(f"Gemini model {model} replied: {data}")
    return 0


def usage_summary():
    """Gemini requests, replies, cache hits and tokens for this run."""
    return {
        "requests": sum(REQUESTS.values()),
        "requests_per_stage": dict(REQUESTS),
        "replies_used": sum(CALLS.values()),
        "cached_replies": sum(CACHED.values()),
        "tokens": {name: TOKENS.get(name, 0) for name in ("prompt", "output", "total")},
    }


def print_usage(usage):
    t = usage["tokens"]
    print(f"\nGEMINI USAGE: {usage['requests']} requests "
          f"({usage['replies_used']} used, {usage['cached_replies']} from cache), "
          f"tokens: {t['total']} total ({t['prompt']} prompt, {t['output']} output)")
    if usage["requests_per_stage"]:
        per = ", ".join(f"{s} {n}" for s, n in usage["requests_per_stage"].items())
        print(f"  requests per stage: {per}")


def main(argv):
    parser = argparse.ArgumentParser(description="Build one crossword from one day's news.")
    parser.add_argument("date", nargs="?", help="YYYY-MM-DD")
    parser.add_argument("--test", action="store_true", help="one tiny Gemini call")
    args = parser.parse_args(argv)
    try:
        if args.test:
            return test_call()
        if not args.date:
            print("give a date (YYYY-MM-DD) or --test")
            return 2
        dt.date.fromisoformat(args.date)
        key, model = read_settings()
        print(f"model: {model}")
        started = time.monotonic()
        try:
            puzzle, details = run(args.date, make_ask(key, model))
        except CreatorError as e:
            print(f"STOPPED: {e}")
            print_usage(usage_summary())
            return 1
    except CreatorError as e:
        print(f"STOPPED: {e}")
        return 1
    except ValueError as e:
        print(f"bad date: {e}")
        return 2
    print_summary(puzzle, details, time.monotonic() - started)
    print_usage(details["gemini"])
    return 0


def print_summary(puzzle, details, seconds):
    print("\nGRID")
    for row in puzzle["grid"]:
        print("  " + " ".join(ch if ch != "#" else "." for ch in row))
    print("\nWORDS")
    for w in puzzle["words"]:
        print(f"  {w['id']:>3} {w['answer']:<10} {details['word_types'][w['id']]:<28} {w['clue']}")
    print("\nPREDICTED SCORES (memory: %s)" % details["memory"])
    for fan, s in details["predicted_scores"].items():
        print(f"  {fan:<22} {s}")
    print(f"  distance from {TARGET_SCORE}: {details['distance_from_target']}")
    print("\nFACT QUOTES")
    for w in puzzle["words"]:
        print(f"  {w['answer']:<10} " + "  |  ".join(details["fact_quotes"][w["id"]]))
    print("\nPOOL SIZES:", details["pool_sizes"])
    print("TOPIC x TYPE:", details["pool_sizes"]["per_topic_type"])
    print("ROUNDS BY TOPIC:", details["rounds_by_topic"], " SHORTAGES:", details["shortages"] or "none")
    print("REQUESTS:", details["gemini"]["requests"], "of", details["request_limit"],
          "(limit reached)" if details["request_limit_reached"] else "")
    print("\nREJECTED (%d)" % len(details["rejected"]))
    for d in details["rejected"]:
        print(f"  {d['topic']:<16} {d['answer']:<10} [{d['stage']}] {d['reason']}")
    print("\nGRID BUILDS:", details["grid_stats"])
    print("\nTIME PER STAGE (seconds, Gemini calls)")
    for stage, secs in details["stage_seconds"].items():
        calls = details["stage_calls"].get(stage, "-")
        print(f"  {stage:<16} {secs:>8}  calls: {calls}")
    print(f"seed {details['seed']}, crossings {details['crossings']}, total time {seconds:.1f}s")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
