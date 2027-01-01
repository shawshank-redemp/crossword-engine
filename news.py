"""Download Guardian articles for given days into news/YYYY-MM-DD.json.

Usage:
    python3 news.py 2026-12-20                  # one day
    python3 news.py 2026-12-20 2026-12-30       # inclusive range
    python3 news.py 2026-12-31 --final          # Dec 31, 2026 or later needs --final
    python3 news.py --report 2026-12-20 2026-12-30
    python3 news.py --report 2026-12-23 2026-12-24 --list entertainment

Reads GUARDIAN_API_KEY from .env. The key is never printed. Standard library only.
"""
import argparse
import datetime as dt
import difflib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(ROOT, ".env")
NEWS_DIR = os.path.join(ROOT, "news")
API_URL = "https://content.guardianapis.com/search"

FINAL_FROM = dt.date(2026, 12, 31)   # this date and later need --final
TARGET = 15            # articles wanted per topic
WARN_BELOW = 8         # warn if a topic has fewer than this
MIN_WORDS = 150        # shorter articles are skipped
SIMILAR = 0.85         # headline similarity at or above this counts as a duplicate
PAGE_SIZE = 50
RETRIES = 2            # retries after the first try
WAIT = 1.0             # seconds between API calls

TOPICS = ["sports", "entertainment", "current_affairs"]
TOPIC_SECTIONS = {
    "sports": ["sport", "football"],
    "entertainment": ["film", "music", "tv-and-radio"],
    "current_affairs": ["politics", "business", "technology", "world"],
}
ENTERTAINMENT_FALLBACK = ["culture"]   # used only if entertainment is short
MAIN_SECTIONS = [s for secs in TOPIC_SECTIONS.values() for s in secs]

# Guardian "tone" tags, in the order they are used.
TONE_NEWS = {"news", "matchreports"}      # first choice
TONE_REVIEWS = {"reviews"}                # second choice
TONE_FILL = {"features", "interview", "best-ofs"}  # only to reach WARN_BELOW
USABLE_TONES = TONE_NEWS | TONE_REVIEWS | TONE_FILL
# Everything else is skipped, e.g. comment (opinion), analysis, explainers,
# obituaries, letters, minutebyminute (live), callout, quizzes, newsletter-tone.

_last_call = [0.0]


class FetchError(Exception):
    """An API call failed after all retries. Never includes the key or URL."""


# ---------- date rule ----------

def day_rule_error(day, final=False):
    """Return an error message if this day may not be downloaded, else None."""
    if day >= FINAL_FROM and not final:
        return f"{day} is Dec 31, 2026 or later. Pass --final to allow it."
    return None


# ---------- topic mapping ----------

def topic_for_section(section):
    """Topic for a main section, or None if the section is not used."""
    for topic, secs in TOPIC_SECTIONS.items():
        if section in secs:
            return topic
    return None


# ---------- tone ----------

def tone_of(item):
    """The Guardian tone of an item (e.g. 'news'), or None if it has no tone tag."""
    for tag in item.get("tags", []) or []:
        tag_id = tag.get("id", "")
        if tag_id.startswith("tone/"):
            return tag_id[len("tone/"):]
    return None


# ---------- filters ----------

CROSSWORD_QUIZ_URL = re.compile(r"/crosswords?/|/quiz|crossword", re.IGNORECASE)
CROSSWORD_QUIZ_TITLE = re.compile(r"^\s*(quiz|crossword)\b", re.IGNORECASE)


def skip_reason(item, day):
    """Return why a raw API item must be skipped, or None if it is kept."""
    if item.get("type") != "article":
        return f"not an article ({item.get('type')})"
    tone = tone_of(item)
    if tone not in USABLE_TONES:
        return f"tone not used ({tone or 'none'})"
    url = item.get("webUrl", "")
    if "/live/" in url:
        return "live blog"
    if CROSSWORD_QUIZ_URL.search(url) or CROSSWORD_QUIZ_URL.search(item.get("id", "")):
        return "crossword or quiz"
    fields = item.get("fields", {}) or {}
    headline = fields.get("headline") or item.get("webTitle", "")
    if CROSSWORD_QUIZ_TITLE.search(headline):
        return "crossword or quiz"
    if item.get("webPublicationDate", "")[:10] != day.isoformat():
        return "published on another date"
    if len((fields.get("bodyText") or "").split()) < MIN_WORDS:
        return f"shorter than {MIN_WORDS} words"
    return None


def to_article(item, topic, section, day):
    fields = item.get("fields", {}) or {}
    body = fields.get("bodyText") or ""
    return {
        "id": item["id"],
        "headline": fields.get("headline") or item.get("webTitle", ""),
        "body_text": body,
        "topic": topic,
        "section": section,
        "tone": tone_of(item),
        "url": item.get("webUrl", ""),
        "published_date": day.isoformat(),
        "word_count": len(body.split()),
    }


# ---------- near-duplicate headlines ----------

def _norm(headline):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", headline.lower()).split())


def is_near_dup(headline, kept_headlines):
    h = _norm(headline)
    return any(difflib.SequenceMatcher(None, h, _norm(k)).ratio() >= SIMILAR
               for k in kept_headlines)


# ---------- choosing articles ----------

def pick_topic(topic, sections, get, day, used_ids, used_heads, tones, limit):
    """Pick up to `limit` articles whose tone is in `tones`, taking turns between sections.

    Sections are read in the fixed order given, so the result is always the same.
    Returns the picks only; the caller keeps track of what has been used.
    """
    queues = {}
    for sec in sections:
        queue = []
        for raw in get(sec):
            if skip_reason(raw, day) is None and tone_of(raw) in tones:
                queue.append(to_article(raw, topic, sec, day))
        queues[sec] = queue

    picks, picked_ids, picked_heads = [], set(), []
    pos = {sec: 0 for sec in sections}
    progressed = True
    while len(picks) < limit and progressed:
        progressed = False
        for sec in sections:
            if len(picks) >= limit:
                break
            queue = queues[sec]
            while pos[sec] < len(queue):
                art = queue[pos[sec]]
                pos[sec] += 1
                if art["id"] in used_ids or art["id"] in picked_ids:
                    continue
                if is_near_dup(art["headline"], used_heads + picked_heads):
                    continue
                picks.append(art)
                picked_ids.add(art["id"])
                picked_heads.append(art["headline"])
                progressed = True
                break
    return picks


def fill_topic(topic, get, day, used_ids, used_heads):
    """Choose one topic's articles in priority order:
    news and match reports, then reviews, then features/interviews/lists (only up to 8).
    Culture is added to entertainment only when it is short.
    """
    sections = TOPIC_SECTIONS[topic]
    fallback = ENTERTAINMENT_FALLBACK if topic == "entertainment" else []
    everything = sections + fallback
    picks = []

    def take(secs, tones, limit):
        if limit <= 0:
            return
        taken_ids = used_ids | {a["id"] for a in picks}
        taken_heads = used_heads + [a["headline"] for a in picks]
        picks.extend(pick_topic(topic, secs, get, day, taken_ids, taken_heads, tones, limit))

    take(sections, TONE_NEWS, TARGET)
    take(everything, TONE_NEWS, TARGET - len(picks))
    take(everything, TONE_REVIEWS, TARGET - len(picks))
    take(everything, TONE_FILL, WARN_BELOW - len(picks))
    return picks


def build_day(day, fetch):
    """Choose the day's articles. fetch(section, day) returns raw API items.

    Returns (data, warnings). Raises FetchError if any call fails.
    Nothing is saved here.
    """
    cache = {}

    def get(section):
        if section not in cache:
            cache[section] = fetch(section, day)
        return cache[section]

    used_ids, used_heads = set(), []
    chosen = {}
    for topic in TOPICS:
        picks = fill_topic(topic, get, day, used_ids, used_heads)
        chosen[topic] = picks
        for art in picks:
            used_ids.add(art["id"])
            used_heads.append(art["headline"])

    counts = {t: len(chosen[t]) for t in TOPICS}
    tone_counts = {t: {} for t in TOPICS}
    for t in TOPICS:
        for a in chosen[t]:
            tone_counts[t][a["tone"]] = tone_counts[t].get(a["tone"], 0) + 1
    warnings = [f"{day} {t}: only {n} articles (fewer than {WARN_BELOW})"
                for t, n in counts.items() if n < WARN_BELOW]
    articles = [a for t in TOPICS for a in chosen[t]]
    data = {"date": day.isoformat(), "counts": counts,
            "tone_counts": tone_counts, "articles": articles}
    return data, warnings


# ---------- API ----------

def read_key():
    """Read GUARDIAN_API_KEY from .env. Never prints it."""
    if os.path.exists(ENV_PATH):
        with open(ENV_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GUARDIAN_API_KEY="):
                    value = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if value:
                        return value
    raise SystemExit("GUARDIAN_API_KEY is missing from .env")


def _pace():
    wait = WAIT - (time.monotonic() - _last_call[0])
    if _last_call[0] and wait > 0:
        time.sleep(wait)
    _last_call[0] = time.monotonic()


def _get_json(params):
    """GET with retries. Errors never include the URL, so the key stays hidden."""
    url = API_URL + "?" + urllib.parse.urlencode(params)
    problem = "unknown"
    for _ in range(RETRIES + 1):
        _pace()
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            problem = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            problem = type(e).__name__
        except json.JSONDecodeError:
            problem = "bad JSON"
    raise FetchError(f"request failed after {RETRIES + 1} tries ({problem})")


def make_fetch(key):
    """Build the fetch(section, day) function that calls the Guardian API."""
    def fetch(section, day):
        items, page = [], 1
        while True:
            body = _get_json({
                "api-key": key,
                "section": section,
                "from-date": day.isoformat(),
                "to-date": day.isoformat(),
                "order-by": "oldest",
                "page-size": PAGE_SIZE,
                "page": page,
                "show-fields": "headline,bodyText",
                "show-tags": "tone",
            })
            try:
                resp = body["response"]
                if resp.get("status") != "ok":
                    raise FetchError(f"API status {resp.get('status')} for section {section}")
                items.extend(resp["results"])
                pages = resp["pages"]
            except (KeyError, TypeError):
                raise FetchError(f"unexpected response shape for section {section}")
            if page >= pages:
                return items
            page += 1
    return fetch


# ---------- saving and reporting ----------

def day_path(day):
    return os.path.join(NEWS_DIR, f"{day.isoformat()}.json")


def save_day(day, data):
    """Write the day's file in one step, only after all calls succeeded."""
    os.makedirs(NEWS_DIR, exist_ok=True)
    path = day_path(day)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _days(start, end):
    day = start
    while day <= end:
        yield day
        day += dt.timedelta(days=1)


def report(start, end, list_topic=None):
    """Print counts per day (all, and 'news' tone only) and samples.
    With list_topic, print every headline for that topic instead.
    """
    if list_topic:
        for day in _days(start, end):
            if not os.path.exists(day_path(day)):
                print(f"{day}: (not downloaded)")
                continue
            with open(day_path(day), encoding="utf-8") as f:
                data = json.load(f)
            for a in data["articles"]:
                if a["topic"] == list_topic:
                    print(f"{day}  [{a['tone']}]  {a['headline']}")
        return

    header = f"{'date':<12}"
    for t in TOPICS:
        header += f"{t + ' all':>22}{t + ' news':>20}"
    print(header + f"{'total':>8}")
    samples = {t: [] for t in TOPICS}
    for day in _days(start, end):
        if not os.path.exists(day_path(day)):
            print(f"{day.isoformat():<12}  (not downloaded)")
            continue
        with open(day_path(day), encoding="utf-8") as f:
            data = json.load(f)
        row = f"{day.isoformat():<12}"
        total = 0
        for t in TOPICS:
            n_all = data["counts"].get(t, 0)
            n_news = data.get("tone_counts", {}).get(t, {}).get("news", 0)
            row += f"{n_all:>22}{n_news:>20}"
            total += n_all
        print(row + f"{total:>8}")
        for a in data["articles"]:
            if len(samples[a["topic"]]) < 3:
                samples[a["topic"]].append(a["headline"])
    print()
    for t in TOPICS:
        print(f"{t}:")
        for h in samples[t]:
            print(f"  - {h}")


def main(argv):
    p = argparse.ArgumentParser(description="Download Guardian articles for a date range.")
    p.add_argument("dates", nargs="*", help="one date or start and end (YYYY-MM-DD)")
    p.add_argument("--final", action="store_true", help="allow Dec 31, 2026 or later")
    p.add_argument("--report", action="store_true", help="show saved counts and samples")
    p.add_argument("--list", metavar="TOPIC", help="with --report: list all headlines for TOPIC")
    args = p.parse_args(argv)

    if not args.dates:
        print("give one date, or a start and end date (YYYY-MM-DD)")
        return 2
    try:
        dates = [dt.date.fromisoformat(d) for d in args.dates]
    except ValueError as e:
        print(f"bad date: {e}")
        return 2
    start, end = dates[0], dates[-1]
    if end < start:
        print("the end date is before the start date")
        return 2

    if args.report:
        if args.list and args.list not in TOPICS:
            print(f"unknown topic: {args.list} (use one of {', '.join(TOPICS)})")
            return 2
        report(start, end, args.list)
        return 0

    days = list(_days(start, end))
    errors = [e for e in (day_rule_error(d, args.final) for d in days) if e]
    if errors:
        for e in errors:
            print(f"refused: {e}")
        return 2

    key = read_key()
    fetch = make_fetch(key)
    for day in days:
        if os.path.exists(day_path(day)):
            print(f"{day}: already saved, skipping")
            continue
        try:
            data, warnings = build_day(day, fetch)
        except FetchError as e:
            print(f"ERROR {day}: {e}. Stopping. Nothing was saved for {day}.")
            return 1
        save_day(day, data)
        print(f"{day}: saved {data['counts']}")
        for w in warnings:
            print(f"WARNING {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
