"""learn.py: after each training round, learns from the plays. Uses only the plays (and the
puzzle and details of that round). It can write only memory.json, memory_round_N.json and the
log (log.json, log.md). The rules, goal and clue checks are fixed in creator.py and are never
changed here.

Guardrails:
  1. Only memory.json, its round copies and the log are written (write_file checks names).
  2. Every tip is checked together against the fixed rules (code checks, then Gemini), and a
     rejected tip is logged with its reason.
  3. memory_round_N.json is saved after each round. Every log entry carries the hashes of the
     fixed rules and of player.py. If either changes, learning stops (GuardError).
"""
import datetime as dt
import hashlib
import json
import os
import re

import creator
import player

MEMORY_NAME = "memory.json"
LOG_JSON = "log.json"
LOG_MD = "log.md"
ALLOWED_OUTPUT = re.compile(r"memory\.json|memory_round_\d+\.json|log\.json|log\.md")
TYPES = ("headline", "article_only")
CLUE_PROBLEM_CHANCE = 0.65               # article_only miss: at or above this is a clue problem
MAX_TIP_CALLS = 4                        # clue-problem misses sent to Gemini in one round
TIPS_PER_ROUND = 2                       # at most this many new tips per round
MAX_TIPS_PER_TOPIC = 5                   # keep at most this many tips per topic
MIN_MISSES_FOR_TIP = 2                   # a tip is asked only when this many fans missed the word
DICTIONARY_WORDS = re.compile(r"\b(dictionary|definitions?|meanings?|synonyms?)\b", re.IGNORECASE)
FAN_WORDS = re.compile(r"\b(fans?|personas?|readers?|audiences?|viewers?)\b", re.IGNORECASE)
# what someone has read: "has read", "who reads", "what they read", "anything someone reads"
READ_WORDS = re.compile(r"\b(has|have|had)\s+(already\s+)?read\b|\bwho\s+reads?\b|"
                        r"\b(what|whatever|anything|something|everything)\b(\s+\w+){0,3}\s+reads?\b",
                        re.IGNORECASE)
# capitalised words that are not names (they start sentences, titles or tips)
NOT_NAMES = {
    "The", "A", "An", "And", "Or", "Of", "In", "On", "At", "For", "To", "With", "From", "By",
    "After", "Before", "Why", "How", "What", "Who", "When", "Where", "This", "That", "These",
    "Those", "It", "Its", "Is", "Are", "Was", "Were", "Be", "Has", "Have", "Had", "New", "First",
    "Says", "Say", "Clue", "Clues", "Answer", "Give", "Write", "Make", "Use", "Keep", "Add",
    "Ensure", "Never", "Always", "Avoid", "Each", "Every", "Not", "No", "Yes", "If", "But", "So",
    "As", "Into", "Over", "Under", "Their", "His", "Her", "Our", "Your", "My", "Up", "Down", "Out",
    "Off", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Also",
    "Plus", "Just", "Only", "Word", "Words", "Tip", "Tips", "Short", "Plain", "Simple", "Good",
    "Fact", "Facts", "Date", "Number", "Event", "Sentence", "Headline", "Article", "News",
}
WORDPLAY_WORDS = re.compile(r"\b(wordplay|cryptic|anagrams?|hidden words?|homophones?|charades?|"
                            r"spoonerisms?|rebus|reversals?|double definitions?)\b", re.IGNORECASE)


class GuardError(Exception):
    """The fixed rules or player.py changed. Learning stops and nothing is saved."""


# ---------- files (only the allowed names can be written) ----------

def write_file(out_dir, name, data):
    if not ALLOWED_OUTPUT.fullmatch(name):
        raise ValueError(f"learn.py may not write {name}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        if isinstance(data, str):
            f.write(data)
        else:
            json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def read_memory(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_memory(out_dir, memory, round_no=None):
    """Write memory.json, and memory_round_N.json when round_no is given."""
    write_file(out_dir, MEMORY_NAME, memory)
    if round_no is not None:
        write_file(out_dir, f"memory_round_{round_no}.json", memory)


# ---------- the guard: fixed rules and player ----------

def guard_now():
    with open(os.path.join(creator.ROOT, "player.py"), "rb") as f:
        player_hash = hashlib.sha256(f.read()).hexdigest()
    return {"fixed_rules_sha256": creator.fixed_rules_hash(), "player_sha256": player_hash}


def check_guard(memory):
    """Stop if the fixed rules or player.py differ from the values saved at round 0."""
    now = guard_now()
    saved = memory.get("guard")
    if saved != now:
        changed = [k for k in now if not saved or saved.get(k) != now[k]]
        raise GuardError(f"guard changed ({', '.join(changed)}): stopping, nothing saved")


# ---------- memory ----------

PRETEND_TRIES = 2                        # a box starts with 2 pretend tries at its fan's average


def chances_of(counts):
    """fan -> topic -> type -> chance. Only real plays are counted in memory. A box's chance is
    (right + 2 * avg) / (tried + 2), where avg is that fan's own rate for the same kind of word
    (all topics together): (right + 1) / (tried + 2). With no plays every chance is 0.5."""
    chances = {}
    for fan in creator.FANS:
        avg = {}
        for t in TYPES:
            right = sum(counts[fan][topic][t]["right"] for topic in creator.TOPICS)
            tried = sum(counts[fan][topic][t]["tried"] for topic in creator.TOPICS)
            avg[t] = (right + 1) / (tried + 2)
        chances[fan] = {}
        for topic in creator.TOPICS:
            chances[fan][topic] = {}
            for t in TYPES:
                box = counts[fan][topic][t]
                value = (box["right"] + PRETEND_TRIES * avg[t]) / (box["tried"] + PRETEND_TRIES)
                chances[fan][topic][t] = round(value, 4)
    return chances


def new_memory():
    """An empty memory: every box has 0 right of 0 tried (only real plays are counted)."""
    counts = {fan: {topic: {t: {"right": 0, "tried": 0} for t in TYPES}
                    for topic in creator.TOPICS}
              for fan in creator.FANS}
    return {"rounds_done": 0, "counts": counts, "chances": chances_of(counts),
            "tips": {t: [] for t in creator.TOPICS}, "guard": guard_now()}


def least_tried_box(memory):
    """The (topic, type) box tried fewest times by all fans together (training rounds prefer
    it). Ties: TOPICS order, then TYPES order."""
    totals = {(topic, t): sum(memory["counts"][f][topic][t]["tried"] for f in creator.FANS)
              for topic in creator.TOPICS for t in TYPES}
    return min(totals, key=lambda box: (totals[box],
                                        creator.TOPICS.index(box[0]), TYPES.index(box[1])))


# ---------- what a round's plays say ----------

def article_topics(date, news_dir=None):
    """article id -> topic for the day's news file ({} if it is not there)."""
    path = os.path.join(news_dir or creator.NEWS_DIR, f"{date}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {a["id"]: a["topic"] for a in json.load(f).get("articles", [])}


def outcomes(puzzle, details, plays, news_topics=None):
    """One entry per (fan, word the fan tried). A word counts once: right if solved in the end.
    Words a fan never tried are not in the list. Each entry has its memory box's topic: the
    word's topic, or the topic of its article when the word's own topic is not one of TOPICS."""
    news_topics = news_topics or {}
    words = {w["id"]: w for w in puzzle["words"]}
    article_of = {e["answer"]: e.get("article_id") for e in details.get("pool", [])}
    out = []
    for play in plays:
        tried = {}
        for a in play["attempts"]:
            tried.setdefault(a["word"], []).append(a["guess"])
        for wid, guesses in tried.items():
            w = words[wid]
            topic = creator.box_topic(w["topic"], news_topics.get(article_of.get(w["answer"])))
            out.append({"fan": play["persona"], "word": wid, "answer": w["answer"],
                        "clue": w["clue"], "topic": topic,
                        "type": details["word_types"][wid],
                        "news_line": w["source"]["title"],
                        "right": any(g == w["answer"] for g in guesses),
                        "guess": guesses[-1]})
    return out


def reason_for_miss(outcome, chance_before):
    """An empty last guess is 'no valid guess' (the model gave no word that fits). article_only:
    if the fan's chance for the type was 0.65 or more before the round, the word is a clue
    problem; otherwise the fan probably did not read it. headline: clue problem."""
    if outcome.get("guess") == "":
        return "no valid guess"
    if outcome["type"] == "article_only" and chance_before < CLUE_PROBLEM_CHANCE:
        return "probably not read"
    return "clue problem"


def count_outcomes(counts, outs):
    for o in outs:
        c = counts[o["fan"]][o["topic"]][o["type"]]
        c["tried"] += 1
        c["right"] += 1 if o["right"] else 0


# ---------- tips ----------

TIP_PROMPT = (
    "A crossword clue was solved wrongly by at least two solvers. Look at the clue, the answer, "
    "the wrong guesses and the news line.\n"
    "CLUE: {clue}\nANSWER: {answer}\nWRONG GUESSES: {guesses}\nNEWS LINE: {news}\n"
    "A miss can happen by chance. If the clue is clear, say the clue was fine. "
    'Reply with JSON only: {{"verdict": "clue was fine"}}. Otherwise give ONE general tip about '
    "writing clues, not about this one answer: the tip says one specific thing to do or avoid when "
    "writing a clue. Never use the answer or a name from the puzzle. "
    'Reply with JSON only: {{"verdict": "tip", "tip": "..."}}'
)

TIP_RETRY_PROMPT = (
    "A crossword clue was solved wrongly by at least two solvers. A tip was written for it, but the "
    "tip was rejected.\n"
    "CLUE: {clue}\nANSWER: {answer}\nWRONG GUESSES: {guesses}\nNEWS LINE: {news}\n"
    "REJECTED TIP: {bad}\nREASON FOR REJECTION: {reason}\n"
    "Write ONE better general tip about writing clues that fixes that reason. The tip says one "
    "specific thing to do or avoid when writing a clue. It is not about this one answer. Never use "
    "the answer or a name from the puzzle. "
    'Reply with JSON only: {{"verdict": "tip", "tip": "..."}}'
)


def ask_tip_again(group, bad, reason, ask):
    """One better tip after a rejection, with the rejected tip and the reason. None if no tip."""
    first = group[0]
    reply = ask(TIP_RETRY_PROMPT.format(clue=first["clue"], answer=first["answer"],
                                        guesses=", ".join(m["guess"] for m in group),
                                        news=first["news_line"], bad=bad, reason=reason),
                "learn-tip-retry", first["topic"])
    if not isinstance(reply, dict) or str(reply.get("verdict", "")).lower() != "tip":
        return None
    tip = str(reply.get("tip", "")).strip()
    return tip or None


def ask_tip(group, ask):
    """The tip for a word that 2 or more fans missed as a clue problem, or None if the clue
    was fine. group: the misses of that word."""
    first = group[0]
    reply = ask(TIP_PROMPT.format(clue=first["clue"], answer=first["answer"],
                                  guesses=", ".join(m["guess"] for m in group),
                                  news=first["news_line"]), "learn-tip", first["topic"])
    if not isinstance(reply, dict) or str(reply.get("verdict", "")).lower() != "tip":
        return None
    tip = str(reply.get("tip", "")).strip()
    return tip or None


REVIEW_PROMPT = (
    "Check each TIP below against the RULES. Keep a tip only if it breaks no rule, is about "
    "writing clues, does not push towards dictionary clues (plain definitions), and does not use "
    "a puzzle answer or a name from the news. Reject any other tip and give the reason.\n"
    "RULES:\n{rules}\n\nTIPS:\n{tips}\n\n"
    'Reply with JSON only: {{"results": [{{"i": 0, "verdict": "keep" or "reject", "reason": "..."}}]}}'
)


def puzzle_terms(puzzle):
    """The answers of the day's puzzle and its person, team and place names: the capitalised
    words in its clues and source headlines (not the common capitalised words)."""
    answers = sorted({w["answer"] for w in puzzle["words"]})
    text = " ".join(w["clue"] + " " + w["source"]["title"] for w in puzzle["words"])
    names = {w for w in re.findall(r"\b[A-Z][A-Za-z'-]+\b", text) if w not in NOT_NAMES}
    return answers, sorted(names)


def code_problem(text, answers=(), names=()):
    """The code checks on one tip. Whole words and phrases only, so "surface reading" is fine.
    Rejects a tip that: pushes towards dictionary clues or mentions wordplay; mentions a fan, a
    persona or what someone has read; contains one of the day's answers; contains a person,
    team or place name from the day's puzzle. Returns a reason, or None."""
    if DICTIONARY_WORDS.search(text):
        return "tip pushes towards dictionary clues"
    if WORDPLAY_WORDS.search(text):
        return "tip mentions wordplay"
    if FAN_WORDS.search(text) or READ_WORDS.search(text):
        return "tip mentions a fan, a persona or what someone has read"
    for a in answers:
        if re.search(rf"\b{re.escape(a)}\b", text, re.IGNORECASE):
            return f"tip contains the answer {a}"
    for n in names:
        if re.search(rf"\b{re.escape(n)}\b", text, re.IGNORECASE):
            return f"tip contains the name {n} from the puzzle"
    return None


def vet(items, puzzle, ask):
    """Check ALL tips together against the fixed rules (not the last version).
    items: dicts with text, topic, origin. Returns (kept, rejected, gemini_calls), where
    rejected has a reason for each tip."""
    answers, names = puzzle_terms(puzzle)
    kept, rejected, to_review = [], [], []
    for it in items:
        reason = code_problem(it["text"], answers, names)
        if reason:
            rejected.append(dict(it, reason=reason))
        else:
            to_review.append(it)
    if not to_review:
        return kept, rejected, 0
    rules = "\n".join([creator.ANSWER_RULES, creator.JUDGE_RULES])
    listed = "\n".join(f"{i}. [{it['topic']}] {it['text']}" for i, it in enumerate(to_review))
    reply = ask(REVIEW_PROMPT.format(rules=rules, tips=listed), "learn-review", "")
    verdicts = {}
    for r in (reply.get("results", []) if isinstance(reply, dict) else []):
        if isinstance(r, dict):
            try:
                verdicts[int(r.get("i"))] = r
            except (TypeError, ValueError):
                pass
    for i, it in enumerate(to_review):
        r = verdicts.get(i)
        if r and str(r.get("verdict", "")).lower() == "keep":
            kept.append(it)
        else:
            reason = (r or {}).get("reason") or "no verdict from the rule check"
            rejected.append(dict(it, reason=f"rule check: {reason}"))
    return kept, rejected, 1


def cap_per_topic(kept):
    """At most MAX_TIPS_PER_TOPIC per topic. The tip backed by the fewest misses goes first
    (ties: the oldest). Returns (kept, removed)."""
    final, removed = [], []
    for topic in creator.TOPICS:
        items = [t for t in kept if t["topic"] == topic]
        items.sort(key=lambda t: (-t["backed_by"], -t["round"]))  # most backed, then newest
        final += items[:MAX_TIPS_PER_TOPIC]
        removed += [dict(t, reason=f"cap of {MAX_TIPS_PER_TOPIC} per topic: fewest misses")
                    for t in items[MAX_TIPS_PER_TOPIC:]]
    return final, removed


# ---------- one round ----------

def learn_round(out_dir, round_no, date, ask, memory_path=None):
    """Learn from the round's plays. Writes memory.json, memory_round_N.json and the log."""
    memory_path = memory_path or os.path.join(out_dir, MEMORY_NAME)
    with open(os.path.join(out_dir, f"{date}.json"), encoding="utf-8") as f:
        puzzle = json.load(f)
    with open(os.path.join(out_dir, f"{date}.details.json"), encoding="utf-8") as f:
        details = json.load(f)
    memory = read_memory(memory_path)
    check_guard(memory)
    if memory["rounds_done"] != round_no - 1:
        raise GuardError(f"memory has {memory['rounds_done']} rounds done; expected {round_no - 1}")
    before = json.loads(json.dumps(memory["chances"]))

    outs = outcomes(puzzle, details, puzzle["plays"], article_topics(date))
    misses = []
    for o in outs:
        if not o["right"]:
            chance_before = before[o["fan"]][o["topic"]][o["type"]]
            reason = reason_for_miss(o, chance_before)
            misses.append(dict(o, reason=reason, chance_before=chance_before))

    # clue problems: a tip is asked only when 2 or more fans missed the same word as a clue
    # problem, at most MAX_TIP_CALLS words a round. Every other miss is logged with no tip.
    groups = {}
    for m in misses:
        if m["reason"] == "clue problem":
            groups.setdefault(m["word"], []).append(m)
    calls, notes, new_items = 0, [], []
    for m in misses:
        if m["reason"] == "no valid guess":
            notes.append({"word": m["word"], "fan": m["fan"], "note": "no valid guess, no tip"})
        elif m["reason"] == "clue problem" and len(groups[m["word"]]) < MIN_MISSES_FOR_TIP:
            notes.append({"word": m["word"], "fan": m["fan"], "note": "single miss, no tip"})
    for word, group in groups.items():
        if len(group) < MIN_MISSES_FOR_TIP:
            continue
        if calls >= MAX_TIP_CALLS:
            notes += [{"word": word, "fan": m["fan"], "note": "no tip: call limit reached"}
                      for m in group]
            continue
        calls += 1
        tip = ask_tip(group, ask)
        if tip:
            new_items.append({"text": tip, "topic": group[0]["topic"], "origin": "new",
                              "round": round_no, "backed_by": len(group), "from_word": word})
        else:
            notes += [{"word": word, "fan": m["fan"], "note": "clue was fine"} for m in group]
    over = new_items[TIPS_PER_ROUND:]
    new_items = new_items[:TIPS_PER_ROUND]

    existing = [{"text": t["text"], "topic": topic, "origin": "existing", "round": t["round"],
                 "backed_by": t["backed_by"]}
                for topic, items in memory["tips"].items() for t in items]
    kept, rejected, review_calls = vet(existing + new_items, puzzle, ask)
    calls += review_calls

    # one retry for each NEW tip that was rejected (by the code checks or the rule check): ask for
    # one better tip, giving the reason. The retried tips are checked again; a tip rejected twice
    # is not saved. Every step is logged in tip_retries.
    retries, retry_log = [], []
    for bad in [r for r in rejected if r["origin"] == "new"]:
        if calls >= MAX_TIP_CALLS:
            retry_log.append({"from_word": bad["from_word"], "first_tip": bad["text"],
                              "first_reason": bad["reason"], "second_tip": None,
                              "second_reason": None, "result": "no retry: call limit reached"})
            continue
        group = groups[bad["from_word"]]
        calls += 1
        second = ask_tip_again(group, bad["text"], bad["reason"], ask)
        if second is None:
            retry_log.append({"from_word": bad["from_word"], "first_tip": bad["text"],
                              "first_reason": bad["reason"], "second_tip": None,
                              "second_reason": None, "result": "no tip saved"})
            continue
        retries.append({"text": second, "topic": bad["topic"], "origin": "retry", "round": round_no,
                        "backed_by": len(group), "from_word": bad["from_word"], "first_tip": bad["text"]})
    if retries:
        kept2, rejected2, rc = vet(retries, puzzle, ask)
        calls += rc
        for t in kept2:
            retry_log.append({"from_word": t["from_word"], "first_tip": t["first_tip"],
                              "first_reason": next(r["reason"] for r in rejected
                                                   if r["text"] == t["first_tip"]),
                              "second_tip": t["text"], "second_reason": None, "result": "saved"})
        for t in rejected2:
            retry_log.append({"from_word": t["from_word"], "first_tip": t["first_tip"],
                              "first_reason": next(r["reason"] for r in rejected
                                                   if r["text"] == t["first_tip"]),
                              "second_tip": t["text"], "second_reason": t["reason"],
                              "result": "no tip saved"})
        kept += kept2
        rejected += [dict(t, origin="retry") for t in rejected2]
    for entry in retry_log:
        print(f"  tip retry for {entry['from_word']}: {entry['result']}", flush=True)
    for it in over:
        rejected.append(dict(it, reason=f"more than {TIPS_PER_ROUND} new tips in one round",
                             origin="new"))
    kept, removed = cap_per_topic(kept)

    # update the counts, the chances and the tips
    count_outcomes(memory["counts"], outs)
    memory["chances"] = chances_of(memory["counts"])
    memory["tips"] = {topic: [{"text": t["text"], "round": t["round"], "backed_by": t["backed_by"]}
                              for t in kept if t["topic"] == topic] for topic in creator.TOPICS}
    memory["rounds_done"] = round_no
    check_guard(memory)                                # the guard again, just before saving

    tips_added = [{"text": t["text"], "topic": t["topic"], "from_word": t["from_word"]}
                  for t in new_items + retries if t in kept]
    entry = {
        "round": round_no, "news_date": date,
        "predicted_scores": details["predicted_scores"],
        "real_scores": {p["persona"]: p["words_solved"] for p in puzzle["plays"]},
        "misses": [{"fan": m["fan"], "word": m["word"], "answer": m["answer"], "type": m["type"],
                    "topic": m["topic"],
                    "reason": m["reason"], "chance_before": m["chance_before"], "guess": m["guess"]}
                   for m in misses],
        "clue_notes": notes,
        "tip_retries": retry_log,
        "chances_before": before, "chances_after": memory["chances"],
        "creator_changes": creator_changes(before, memory["chances"], puzzle, details, tips_added,
                                           memory),
        "tips_added": tips_added,
        "tips_rejected": [{"text": t["text"], "topic": t["topic"], "origin": t["origin"],
                           "reason": t["reason"]} for t in rejected],
        "tips_removed": [{"text": t["text"], "topic": t["topic"], "reason": t["reason"]}
                         for t in removed],
        "gemini_calls_learn": calls,
        "gemini_requests_creator": details.get("gemini", {}).get("requests"),
        "hashes": guard_now(),
        "time": dt.datetime.now().isoformat(timespec="seconds"),
    }
    save_memory(out_dir, memory, round_no)
    append_log(out_dir, entry)
    return entry


def biggest_changes(before, after, count=3):
    """The boxes whose chance changed most in the round, largest change first. Ties keep the
    order fan, topic, type. Only boxes that changed are listed."""
    rows = []
    for fan in creator.FANS:
        for topic in creator.TOPICS:
            for t in TYPES:
                b, a = before[fan][topic][t], after[fan][topic][t]
                if a != b:
                    rows.append({"fan": fan, "topic": topic, "type": t, "before": b, "after": a,
                                 "change": round(a - b, 4)})
    rows.sort(key=lambda r: -abs(r["change"]))
    return rows[:count]


def creator_changes(before, after, puzzle, details, tips_added, memory):
    """What the creator changed this round, for the log: the 3 boxes that changed most, the tips
    added, the box the next round will prefer, and the headline/article mix of this puzzle per
    topic. Only reads the round's files and memory; no Gemini call."""
    mix = {topic: {t: 0 for t in TYPES} for topic in creator.TOPICS}
    for w in puzzle["words"]:
        mix.setdefault(w["topic"], {t: 0 for t in TYPES})[details["word_types"][w["id"]]] += 1
    prefer = least_tried_box(memory)
    return {"biggest_changes": biggest_changes(before, after),
            "tips_added": [t["text"] for t in tips_added],
            "prefer_next": {"topic": prefer[0], "type": prefer[1]},
            "mix": mix}


def append_log(out_dir, entry):
    path = os.path.join(out_dir, LOG_JSON)
    entries = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
    entries = [e for e in entries if e["round"] != entry["round"]] + [entry]
    write_file(out_dir, LOG_JSON, entries)
    write_file(out_dir, LOG_MD, markdown(entries))


def markdown(entries):
    lines = ["# Training log", ""]
    for e in sorted(entries, key=lambda x: x["round"]):
        lines += [f"## Round {e['round']}: news {e['news_date']}", ""]
        lines.append("Predicted vs real (words solved): " + ", ".join(
            f"{f}: {e['predicted_scores'].get(f)} predicted, {e['real_scores'].get(f)} real"
            for f in creator.FANS))
        lines.append("")
        lines.append("Misses:")
        for m in e["misses"]:
            lines.append(f"- {m['fan']} {m['word']} ({m['topic']} {m['type']}): {m['reason']}, "
                         f"chance before {m['chance_before']}, guess {m['guess'] or '(empty)'}")
        lines.append("")
        lines.append("Chances before -> after (18 boxes: fan, topic, type):")
        for f in creator.FANS:
            for topic in creator.TOPICS:
                for t in TYPES:
                    lines.append(f"- {f} {topic} {t}: {e['chances_before'][f][topic][t]} -> "
                                 f"{e['chances_after'][f][topic][t]}")
        lines.append("")
        cc = e.get("creator_changes")
        if cc:
            lines.append("What the creator changed:")
            for c in cc["biggest_changes"]:
                lines.append(f"- {c['fan']} {c['topic']} {c['type']}: {c['before']} -> {c['after']} "
                             f"(change {c['change']:+})")
            if not cc["biggest_changes"]:
                lines.append("- no box changed")
            lines.append("- Tips added: " + ("; ".join(cc["tips_added"]) if cc["tips_added"] else "none"))
            lines.append(f"- Box preferred next round: {cc['prefer_next']['topic']} "
                         f"{cc['prefer_next']['type']}")
            mix = "; ".join(f"{topic}: {cc['mix'][topic].get('headline', 0)} headline, "
                            f"{cc['mix'][topic].get('article_only', 0)} article_only"
                            for topic in cc["mix"])
            lines.append(f"- Headline/article mix in this puzzle: {mix}")
            lines.append("")
        for key, title in (("tips_added", "Tips added"), ("tips_rejected", "Tips rejected"),
                           ("tips_removed", "Tips removed")):
            lines.append(f"{title}:")
            for t in e[key]:
                reason = t.get("reason", "")
                lines.append(f"- [{t['topic']}] {t['text']}" + (f" ({reason})" if reason else ""))
            lines.append("")
        lines.append(f"Gemini calls: learning {e['gemini_calls_learn']}, creator requests "
                     f"{e['gemini_requests_creator']}")
        lines.append(f"Hashes: fixed rules {e['hashes']['fixed_rules_sha256']}, "
                     f"player {e['hashes']['player_sha256']}")
        lines.append("")
    return "\n".join(lines) + "\n"
