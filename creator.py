"""Build one 9x9 crossword from one day's news (first half of the creator agent).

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
import random
import re
import sys
import time
import urllib.error
import urllib.request

from grid import build_grid, GridError
from news import TONE_NEWS, TONE_REVIEWS

ROOT = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(ROOT, ".env")
NEWS_DIR = os.path.join(ROOT, "news")
CACHE_DIR = os.path.join(ROOT, "cache")
PUZZLE_DIR = os.path.join(ROOT, "puzzles")
MEMORY_PATH = os.path.join(ROOT, "memory.json")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
CACHE_VERSION = "facts-v3"               # bump when prompts or rules change
MAX_RETRIES = 8                          # retries after the first try
LONG_WAITS = [10, 20, 40, 80, 120]       # seconds for 503, 429, timeouts (last one repeats)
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

TOPICS = ["sports", "entertainment", "current_affairs"]
FANS = ["sports_fan", "entertainment_fan", "current_affairs_fan"]
ANSWERS_PER_TOPIC = 16     # ask Gemini for about this many entries per topic
MIN_PER_TOPIC = 10         # a topic with fewer good words gets another answers round
SOURCES = ("headline", "article")   # where a clue's facts come from (this is the word's type)
COPY_WORDS = 5             # a headline clue may not repeat this many headline words in a row
MIN_PER_TYPE = 4            # each topic's final pool needs this many headline and article_only words
MAX_TYPE_ROUNDS = 3         # up to 3 extra rounds, each asking only for the short type
MAX_ROUNDS = 3             # up to 3 answer rounds per topic (the first, then up to two more)
GRID_ATTEMPTS = 15         # build_grid restarts per seed (saves time)
OPENING_PARAGRAPHS = 3     # an answer in the opening counts as important
SENTENCES_PER_PARAGRAPH = 3  # news.py keeps no paragraph breaks, so this approximates one
KINDS = ("public_person", "private_person", "child", "team", "place", "title", "event", "word")
BANNED_KINDS = {"child", "private_person"}   # never used as answers
PUBLIC_PERSON = "public_person"              # at most half of a topic's answers
MIN_PRIMARY_ARTICLES = 3   # below this, a topic also gets feature articles
WORDS_IN_GRID = 8
SEEDS = range(200)
TARGET_SCORE = 5.5
DEFAULT_CHANCE = 0.5


class CreatorError(Exception):
    """A clear stop. Nothing is saved when this is raised."""


class DailyLimitError(CreatorError):
    """Gemini's daily free limit is used up. Stop at once; --resume continues later."""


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
    if not isinstance(data, dict):
        raise _Retriable("reply was not a JSON object", slow=False)
    return data


def _wait_for(attempt, slow):
    """Seconds to wait before retry number attempt+1. Slow waits grow, with +/-10% jitter."""
    if not slow:
        return SHORT_WAIT
    base = LONG_WAITS[min(attempt, len(LONG_WAITS) - 1)]
    return base * random.uniform(0.9, 1.1)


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
    "word in its article. The answer must be important to its story and fit the topic. Never a "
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
    "Clue rules: state ONE specific fact from the article (who, what, where, a result or a "
    "number), so that someone who read the story has a clear advantage. Pure dictionary "
    "definitions are not allowed. The clue must be short, true, and must not contain the answer.\n"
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
    f"Give about {ANSWERS_PER_TOPIC // 2} entries with source headline and about "
    f"{ANSWERS_PER_TOPIC // 2} with source article, per topic.\n"
    'Reply with JSON only: {"words": [{"answer": "...", "clue": "...", "article_id": "...", '
    '"source": "headline" or "article", "kind": "...", "fact_quotes": ["..."]}]}'
)
JUDGE_RULES = (
    "For each ITEM, decide whether the clue is true and clear for the article, uses a specific "
    "fact from the article, and the answer is important to the story and fits its topic. Reply "
    'with verdict "ok" if all of that is true. Otherwise use one verdict: "not_true" (the clue '
    "is false; quote the exact sentence from the article that shows it), \"dictionary\" (the "
    "clue is only a dictionary definition with no fact from the article), \"unimportant\" "
    "(the answer is a passing word, not important to its story, or does not fit the topic), "
    "\"unsuitable\" (the clue is about war, attacks, deaths, crime, illness, injury details or "
    "someone's private life), or \"awkward\" (the clue is "
    "clumsy, vague, or hard to understand as a crossword clue).\n"
    'Reply with JSON only: {"results": [{"i": 0, "verdict": "ok" or "not_true" or "dictionary" '
    'or "unimportant" or "unsuitable" or "awkward", "quote": "..."}]}'
)
SOLVE_RULES = (
    "For each ITEM you get a clue and a number of letters. The answer is not given. List "
    "every answer you can think of that fits the clue and has exactly that many letters.\n"
    'Reply with JSON only: {"results": [{"i": 0, "answers": ["..."]}]}'
)
REWRITE_RULES = (
    "Rewrite the clue for each ITEM. Keep the same answer and the same SOURCE. The new clue must be "
    "true, short, state ONE specific fact (not a dictionary definition), and must not contain the "
    "answer. If SOURCE is headline, use only facts in that headline, and fact_quotes is the "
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


def answers_prompt(topic, arts, avoid=(), want=None, head_words=(), tips=()):
    extra = ""
    if tips:
        extra += ("TIPS FOR WRITING CLUES (learned from past rounds; they never override the rules "
                  "above):\n" + "\n".join(f"- {t}" for t in tips) + "\n")
    if avoid:
        extra = ("Do not use these answers, they were already tried: " + ", ".join(avoid) +
                 ". Give more teams, places, titles, events or ordinary words, not people.\n")
    if want == "article_only":
        extra += ("THIS ROUND: give only answers that do NOT appear in any of today's headlines. Do not "
                  "use these words, which are in today's headlines: " + ", ".join(head_words) +
                  ". Each clue must use a fact from the ARTICLE TEXT: the source is article and the "
                  "fact_quotes are sentences from the article text.\n")
    elif want == "headline":
        extra += ("THIS ROUND: give only answers that appear word for word in one of today's HEADLINES. "
                  "Each clue uses only facts in that headline: the source is headline.\n")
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
    """headlines=None: the clues use article text, so the solver gets the articles.
    Otherwise these are headline clues: the solver gets only the day's headlines."""
    lines = "\n".join(f"ITEM i={i} article_id={c['article_id']} CLUE: {c['clue']} LETTERS: {len(c['answer'])}"
                      for i, c in enumerate(items))
    if headlines is None:
        block = _articles_used(items, arts_by_id)
    else:
        block = "HEADLINES OF THE DAY:\n" + "\n".join(headlines)
    return f"{SOLVE_RULES}\n\n{lines}\n\n{block}"


def _articles_used(items, arts_by_id):
    ids = sorted({c["article_id"] for c in items})
    return article_block([arts_by_id[i] for i in ids])


def rewrite_prompt(items, arts_by_id):
    lines = "\n".join(f"ITEM i={i} article_id={c['article_id']} CLUE: {c['clue']} ANSWER: {c['answer']} "
                      f"PROBLEM: {c['problem']} SOURCE: {c.get('source', 'article')}"
                      for i, c in enumerate(items))
    return f"{REWRITE_RULES}\n\n{lines}\n\n{evidence_block(items, arts_by_id)}"


# ---------- code checks ----------

def letters_only(text):
    return re.sub(r"[^a-z]", "", text.lower())


SENSITIVE = re.compile(
    r"\b(illness|ill|injur\w*|hamstring|hospital|surgery|chemotherapy|cancer|sick|medical|"
    r"divorc\w*|pregnan\w*|girlfriend|boyfriend|wife|husband)\b", re.IGNORECASE)
BLANK = re.compile(r"_{2,}")    # a blank such as ____ in a clue
META_WORDS = re.compile(r"\b(headlines?|articles?|reviews?|reviewed|reviewing|news reports?)\b",
                        re.IGNORECASE)


def clue_check(answer, clue):
    """Return (kind, reason). kind is 'ok' or 'clue' (the clue can be rewritten)."""
    if not clue.strip():
        return "clue", "the clue is empty"
    if answer.lower() in letters_only(clue):
        return "clue", "the answer appears in its own clue"
    if META_WORDS.search(clue):
        return "clue", "the clue mentions the headline, article, review or news report"
    if SENSITIVE.search(clue):
        return "clue", "the clue is about illness, injury or someone's private life"
    if BLANK.search(clue):
        return "clue", "the clue has a blank in place of the answer"
    return "ok", None


def opening_text(body):
    """The first OPENING_PARAGRAPHS paragraphs. Paragraphs are split on blank lines if the
    text has them; otherwise about SENTENCES_PER_PARAGRAPH sentences count as a paragraph."""
    if "\n\n" in body:
        paragraphs = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
        return " ".join(paragraphs[:OPENING_PARAGRAPHS])
    sentences = re.split(r"(?<=[.!?])\s+", body.strip())
    return " ".join(sentences[:OPENING_PARAGRAPHS * SENTENCES_PER_PARAGRAPH])


def important_word(answer, art):
    """True if the answer is in the headline, in the opening paragraphs, or appears at least
    twice in the article. A word that appears once, later on, in passing is not important."""
    pattern = re.compile(rf"\b{answer}\b", re.IGNORECASE)
    if pattern.search(art["headline"]) or pattern.search(opening_text(art["body_text"])):
        return True
    return len(pattern.findall(art["body_text"])) >= 2


MAX_QUOTES = 2
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NAME_WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")


def clue_numbers(clue):
    return set(NUMBER.findall(clue))


def clue_names(clue):
    """Capitalised words in the clue, except its first word (which is always capitalised).
    Possessive 's is removed, so 'Timberlake's' gives 'Timberlake'."""
    words = NAME_WORD.findall(clue)[1:]
    names = []
    for w in words:
        name = re.sub(r"['\u2019]s$", "", w)
        if name[:1].isupper() and name != "I":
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


def clue_problem(word, art):
    """Reason the clue fails (it can be rewritten once), or None if it passes.

    Article clues: 1 or 2 fact quotes, each a real line of the article.
    Headline clues: the fact quote is the headline itself, the clue does not copy it, and
    every name and number in the clue is in the headline.
    Both: every number or year in the clue is in a quote; every name is in the source text.
    The other words of the clue do not have to match the quotes."""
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
        if not re.search(rf"\b{re.escape(name)}\b", source_text, re.IGNORECASE):
            where = "headline" if word.get("source") == "headline" else "article"
            return f'name "{name}" in the clue is not in the {where}'
    return None


SENTENCE_END = {".", "!", "?"}


def _in_longer_name(tokens, i):
    """True if the word at tokens[i] sits next to another capitalised word, as in 'Apple Daily'.
    A capitalised word that starts a sentence does not count."""
    before = tokens[i - 1] if i > 0 else None
    after = tokens[i + 1] if i + 1 < len(tokens) else None
    if after and after[:1].isupper() and after not in SENTENCE_END:
        return True
    if before and before[:1].isupper() and before not in SENTENCE_END:
        start = tokens[i - 2] if i > 1 else None
        return start is not None and start not in SENTENCE_END
    return False


def part_of_longer_name(answer, text):
    """True only if the answer appears in the text and EVERY whole-word occurrence is part of a
    longer name. If it appears on its own at least once, this is False."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'\u2019-]*|[.!?]", text)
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
    if not re.search(rf"\b{answer}\b", article_text(art), re.IGNORECASE):
        return "answer", "answer is not a whole word in its article"
    if word.get("kind") in BANNED_KINDS:
        return "answer", f"a {word['kind'].replace('_', ' ')} is never used as an answer"
    if word.get("kind") not in KINDS:
        return "answer", "answer kind is missing or not one of the allowed kinds"
    if word.get("source") == "headline" and not re.search(rf"\b{answer}\b", art["headline"], re.IGNORECASE):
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
        if verdict == "ok":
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
        if verdict == "awkward":
            reasons[i] = "judge says the clue is awkward, vague or hard to understand"
            continue
        quote = str(r.get("quote", "")).strip()
        if quote and norm(quote) in norm(article_text(arts_by_id[c["article_id"]])):
            reasons[i] = f'judge says the clue is not true; the article says: "{quote}"'
    return reasons


def solve_reasons(items, arts_by_id, ask, headlines=None):
    """Return {index: reason} for clues where the answer is not the only one that fits.
    headlines=None for article clues; a list of the day's headlines for headline clues."""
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
        if fits != {c["answer"]}:
            found = ", ".join(sorted(fits)) or "nothing"
            reasons[i] = f"solver found {found} instead of only {c['answer']}"
    return reasons


# ---------- choosing words for one topic ----------

def topic_articles(articles, topic):
    """News, match reports and reviews. Features etc. only if the topic is short."""
    arts = [a for a in articles if a["topic"] == topic]
    primary = [a for a in arts if a.get("tone") in TONE_NEWS | TONE_REVIEWS]
    return primary if len(primary) >= MIN_PRIMARY_ARTICLES else arts


def generate_answers(topic, arts, ask, avoid=(), want=None, head_words=(), tips=()):
    if want:
        stage = f"answers-{want}"
    else:
        stage = "answers-more" if avoid else "answers"
    data = ask(answers_prompt(topic, arts, avoid, want, head_words, tips), stage)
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


def review(items, arts_by_id, ask, headlines=()):
    """Judge, then solve, the items that have no problem yet. Sets item['problem'] on failures.
    Headline clues are solved from the day's headlines only; article clues from the articles."""
    todo = [c for c in items if not c.get("problem")]
    for i, reason in judge_reasons(todo, arts_by_id, ask).items():
        todo[i]["problem"] = reason
        todo[i]["problem_stage"] = "judge"
    todo = [c for c in todo if not c.get("problem")]
    groups = [([c for c in todo if c.get("source") != "headline"], None),
              ([c for c in todo if c.get("source") == "headline"], list(headlines))]
    for group, heads in groups:
        if not group:
            continue
        for i, reason in solve_reasons(group, arts_by_id, ask, heads).items():
            group[i]["problem"] = reason
            group[i]["problem_stage"] = "solve"


def rewrite_clues(items, arts_by_id, ask):
    """One rewrite per failed clue. Tells Gemini the problem. Keeps the same answer."""
    results = _by_index(ask(rewrite_prompt(items, arts_by_id), "rewrite"))
    for i, c in enumerate(items):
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
              "article_id": c["article_id"], "stage": stage, "reason": reason}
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
            "source_title": art["headline"], "source_url": art["url"],
            "source_date": art["published_date"]}


def process_topic(topic, arts, taken_before, ask, avoid=(), headlines=(), want=None,
                  head_words=(), tips=()):
    """Return (accepted, dropped) for one topic. Each word is checked, and a failed clue
    gets one rewrite and a second check. Anything still failing is dropped. In a round that
    asks for one word type (want), a word of the other type is dropped."""
    arts_by_id = {a["id"]: a for a in arts}

    def stage_ask(prompt, stage):
        return ask(prompt, stage, topic)

    def recheck(prompt, stage):
        return ask(prompt, "recheck-" + stage, topic)

    cands, dropped = [], []
    for w in generate_answers(topic, arts, stage_ask, avoid, want, head_words, tips):
        taken = taken_before | {c["answer"] for c in cands}
        if want and clue_type(w["answer"], headlines) != want:
            dropped.append(drop_record(w, f"this round needs an answer of type {want}", "type"))
            continue
        kind, reason = code_check(w, arts_by_id, taken)
        if kind == "answer":
            dropped.append(drop_record(w, reason, "code"))
            continue
        w["problem"] = reason if kind == "clue" else None
        w["problem_stage"] = "code"
        cands.append(w)

    review(cands, arts_by_id, stage_ask, headlines)
    failed = [c for c in cands if c.get("problem")]
    if failed:
        rewrite_clues(failed, arts_by_id, stage_ask)
        for c in failed:
            c["problem"] = clue_problem(c, arts_by_id[c["article_id"]])
            c["problem_stage"] = "code"
        review(failed, arts_by_id, recheck, headlines)

    accepted = []
    for c in cands:
        if c.get("problem"):
            dropped.append(drop_record(c, c["problem"] + " (after rewrite)", c.get("problem_stage")))
        else:
            accepted.append(keep_record(c, arts_by_id))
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


def build_all_grids(words, seeds):
    """Build one grid per seed. Skips seeds with no grid, and grids already seen."""
    pool = [w["answer"] for w in words]
    by_answer = {w["answer"]: w for w in words}
    grids, seen = [], set()
    failures = repeats = 0
    for seed in seeds:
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
        placed = [dict(by_answer[e["answer"]], id=e["id"], direction=e["direction"],
                       row=e["row"], col=e["col"]) for e in res["words"]]
        grids.append({"seed": seed, "grid": res["grid"], "words": placed,
                      "crossings": count_crossings(res["words"])})
    stats = {"seeds_tried": len(list(seeds)), "grid_failures": failures,
             "repeats_skipped": repeats, "unique_grids": len(grids)}
    return grids, stats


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
    """A hash of everything that must stay fixed: the prompts, the checks and the goal."""
    constants = {k: globals()[k] for k in (
        "TOPICS", "FANS", "ANSWERS_PER_TOPIC", "MIN_PER_TOPIC", "MIN_PER_TYPE", "MAX_ROUNDS",
        "MAX_TYPE_ROUNDS", "COPY_WORDS", "WORDS_IN_GRID", "TARGET_SCORE", "MAX_QUOTES",
        "OPENING_PARAGRAPHS", "SENTENCES_PER_PARAGRAPH", "SOURCES")}
    constants["KINDS"] = list(KINDS)
    constants["BANNED_KINDS"] = sorted(BANNED_KINDS)
    text = json.dumps([ANSWER_RULES, JUDGE_RULES, SOLVE_RULES, REWRITE_RULES, constants,
                       SENSITIVE.pattern, META_WORDS.pattern, BLANK.pattern],
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chance(chances, fan, word_type):
    value = chances.get(fan, {}).get(word_type) if isinstance(chances.get(fan), dict) else None
    return value if isinstance(value, (int, float)) else DEFAULT_CHANCE


def fan_scores(types, chances):
    """Expected number of words each fan solves: sum of their chances over the grid's words."""
    return {fan: round(sum(chance(chances, fan, t) for t in types), 4) for fan in FANS}


def distance(scores):
    return sum((s - TARGET_SCORE) ** 2 for s in scores.values())


def pick_best(grids, prefer_type=None):
    """Closest scores to 5.5. Ties: more crossings, then lowest seed. In training rounds
    (prefer_type given) grids with at least one word of that type are preferred."""
    pool = grids
    if prefer_type:
        with_type = [g for g in grids if any(w["type"] == prefer_type for w in g["words"])]
        pool = with_type or grids
    return min(pool, key=lambda g: (round(distance(g["scores"]), 9), -g["crossings"], g["seed"]))


# ---------- the whole run ----------

def headline_words(headlines):
    """Every capitalised-free word of 4 to 9 letters in the day's headlines, as capitals."""
    words = set()
    for h in headlines:
        words |= {w.upper() for w in re.findall(r"[A-Za-z]{4,9}", h)}
    return sorted(words)


def type_counts(accepted, headlines):
    counts = {"headline": 0, "article_only": 0}
    for w in accepted:
        counts[clue_type(w["answer"], headlines)] += 1
    return counts


def short_types(accepted, headlines):
    """Types with fewer than MIN_PER_TYPE words, article_only first (it is the harder one)."""
    counts = type_counts(accepted, headlines)
    return [t for t in ("article_only", "headline") if counts[t] < MIN_PER_TYPE]


def load_day(date_str, news_dir=NEWS_DIR):
    path = os.path.join(news_dir, f"{date_str}.json")
    if not os.path.exists(path):
        raise CreatorError(f"{path} not found. Run news.py for that date first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run(date_str, ask, news_dir=NEWS_DIR, out_dir=PUZZLE_DIR, memory_path=MEMORY_PATH,
        seeds=SEEDS, prefer_type=None, name=None):
    """Build the puzzle. Returns (puzzle, details). Saves only when everything succeeded.
    prefer_type: training rounds only (grids with a word of that type are preferred).
    name: the file name and puzzle_id (for example final-1); default is the date."""
    started = time.monotonic()
    for counter in (TIMINGS, CALLS, REQUESTS, CACHED, TOKENS):
        counter.clear()
    topic_tips = load_tips(memory_path)
    day = load_day(date_str, news_dir)
    articles = day["articles"]

    headlines = [a["headline"] for a in articles]
    head_words = headline_words(headlines)
    accepted, dropped, taken = [], [], set()
    shortages, type_rounds = {}, {}
    for topic in TOPICS:
        arts = topic_articles(articles, topic)
        acc, drp = process_topic(topic, arts, taken, ask, headlines=headlines,
                                 tips=topic_tips.get(topic, ()))
        for _ in range(MAX_ROUNDS - 1):
            if len(acc) >= MIN_PER_TOPIC:
                break
            # too few good words: another round, avoiding the answers already tried
            tried = [w["answer"] for w in acc] + [d["answer"] for d in drp]
            more, more_drp = process_topic(topic, arts, taken | {w["answer"] for w in acc}, ask,
                                           avoid=tried, headlines=headlines,
                                           tips=topic_tips.get(topic, ()))
            acc, drp = acc + more, drp + more_drp
        acc, too_many = limit_people(acc)
        acc_drop = drp + too_many
        # each topic needs MIN_PER_TYPE of each word type: extra rounds ask for the short type
        type_rounds[topic] = 0
        for _ in range(MAX_TYPE_ROUNDS):
            short = short_types(acc, headlines)
            if not short:
                break
            want = short[0]
            tried = [w["answer"] for w in acc] + [d["answer"] for d in acc_drop]
            more, more_drp = process_topic(topic, arts, taken | {w["answer"] for w in acc}, ask,
                                           avoid=tried, headlines=headlines, want=want,
                                           head_words=head_words,
                                           tips=topic_tips.get(topic, ()))
            type_rounds[topic] += 1
            acc, too_many = limit_people(acc + more)
            acc_drop = acc_drop + more_drp + too_many
        counts = type_counts(acc, headlines)
        shortages[topic] = {t: MIN_PER_TYPE - n for t, n in counts.items() if n < MIN_PER_TYPE}
        if shortages[topic]:
            print(f"  SHORT {topic}: {shortages[topic]} (continuing with what we have)", flush=True)
        accepted += acc
        dropped += acc_drop
        taken |= {w["answer"] for w in acc}
    if len(accepted) < WORDS_IN_GRID:
        raise CreatorError(f"only {len(accepted)} usable words; a grid needs {WORDS_IN_GRID}")

    for w in accepted:
        w["type"] = clue_type(w["answer"], headlines)

    grid_started = time.monotonic()
    grids, grid_stats = build_all_grids(accepted, seeds)
    TIMINGS["grid"] = time.monotonic() - grid_started
    print(f"  grid: {len(grids)} unique grids from {grid_stats['seeds_tried']} seeds "
          f"in {TIMINGS['grid']:.1f}s", flush=True)
    if not grids:
        raise CreatorError("no grid could be built from these words")
    chances, memory_status = load_chances(memory_path)
    for g in grids:
        g["scores"] = fan_scores([w["type"] for w in g["words"]], chances)
    best = pick_best(grids, prefer_type)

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
        "type_rounds": type_rounds,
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
    print("TYPE ROUNDS:", details["type_rounds"], " SHORTAGES:", details["shortages"] or "none")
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
