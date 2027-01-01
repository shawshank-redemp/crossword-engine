"""Tests for news.py using made-up articles (no network). Run: python3 -m unittest discover -s tests -v"""
import datetime as dt
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import news  # noqa: E402

DAY = dt.date(2026, 12, 24)
LONG = " ".join(["word"] * 200)   # 200 words: passes the length rule
SHORT = " ".join(["word"] * 50)   # 50 words: too short


def item(i, section, headline, body=LONG, day=DAY, kind="article", url=None, tone="news"):
    """A made-up API result in the shape the Guardian returns."""
    tags = [{"id": f"tone/{tone}", "type": "tone"}] if tone else []
    return {
        "id": i,
        "type": kind,
        "sectionId": section,
        "webTitle": headline,
        "webUrl": url or f"https://www.theguardian.com/{section}/2026/dec/24/{i}",
        "webPublicationDate": f"{day.isoformat()}T09:00:00Z",
        "fields": {"headline": headline, "bodyText": body},
        "tags": tags,
    }


def table_with(section, count, prefix, tone="news"):
    """Made-up items. Each headline has its own random word, so none are near-duplicates."""
    out = []
    for n in range(count):
        rng = random.Random(f"{section}-{tone}-{prefix}-{n}")
        word = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(9))
        out.append(item(f"{section}-{tone}-{n}", section, f"{prefix} {word} today", tone=tone))
    return out


def fake_fetch(table, calls=None):
    """fetch(section, day) that reads from a made-up table."""
    def fetch(section, day):
        if calls is not None:
            calls.append(section)
        return list(table.get(section, []))
    return fetch


class DateRule(unittest.TestCase):
    def test_any_past_date_is_allowed(self):
        d = dt.date
        self.assertIsNone(news.day_rule_error(d(2026, 1, 1)))
        self.assertIsNone(news.day_rule_error(d(2026, 12, 19)))
        self.assertIsNone(news.day_rule_error(d(2026, 12, 30)))

    def test_dec_31_and_later_need_final(self):
        d = dt.date
        self.assertIsNotNone(news.day_rule_error(d(2026, 12, 31)))
        self.assertIsNone(news.day_rule_error(d(2026, 12, 31), final=True))
        self.assertIsNotNone(news.day_rule_error(d(2027, 1, 2)))
        self.assertIsNone(news.day_rule_error(d(2027, 1, 2), final=True))


class TopicMapping(unittest.TestCase):
    def test_sections_map_to_topics(self):
        self.assertEqual(news.topic_for_section("sport"), "sports")
        self.assertEqual(news.topic_for_section("football"), "sports")
        self.assertEqual(news.topic_for_section("film"), "entertainment")
        self.assertEqual(news.topic_for_section("music"), "entertainment")
        self.assertEqual(news.topic_for_section("tv-and-radio"), "entertainment")
        self.assertEqual(news.topic_for_section("politics"), "current_affairs")
        self.assertEqual(news.topic_for_section("business"), "current_affairs")
        self.assertEqual(news.topic_for_section("technology"), "current_affairs")
        self.assertEqual(news.topic_for_section("world"), "current_affairs")

    def test_culture_is_fallback_only(self):
        self.assertIsNone(news.topic_for_section("culture"))
        self.assertEqual(news.ENTERTAINMENT_FALLBACK, ["culture"])

    def test_unknown_section_has_no_topic(self):
        self.assertIsNone(news.topic_for_section("lifeandstyle"))


class Tone(unittest.TestCase):
    def test_tone_is_read_from_tags(self):
        self.assertEqual(news.tone_of(item("t1", "sport", "Story", tone="matchreports")),
                         "matchreports")

    def test_no_tone_tag_gives_none(self):
        self.assertIsNone(news.tone_of(item("t2", "sport", "Story", tone=None)))

    def test_news_matchreports_reviews_features_are_used(self):
        for tone in ["news", "matchreports", "reviews", "features", "interview", "best-ofs"]:
            self.assertIsNone(news.skip_reason(item("u", "sport", "Kept", tone=tone), DAY), tone)

    def test_opinion_and_other_tones_are_skipped(self):
        for tone in ["comment", "analysis", "explainers", "obituaries", "letters",
                     "minutebyminute", "callout", "quizzes", "newsletter-tone", None]:
            self.assertIsNotNone(news.skip_reason(item("v", "sport", "Skipped", tone=tone), DAY),
                                 tone)


class Filters(unittest.TestCase):
    def test_good_article_is_kept(self):
        self.assertIsNone(news.skip_reason(item("a", "sport", "Team wins cup"), DAY))

    def test_live_blog_skipped(self):
        self.assertIsNotNone(news.skip_reason(item("b", "sport", "Live", kind="liveblog"), DAY))

    def test_live_path_skipped(self):
        url = "https://www.theguardian.com/sport/live/2026/dec/24/x"
        self.assertIsNotNone(news.skip_reason(item("c", "sport", "Score", url=url), DAY))

    def test_crossword_skipped(self):
        url = "https://www.theguardian.com/crosswords/quick/1234"
        self.assertIsNotNone(news.skip_reason(item("d", "crosswords", "Quick 1", url=url), DAY))

    def test_quiz_skipped_by_title(self):
        self.assertIsNotNone(news.skip_reason(item("e", "film", "Quiz: which film is this?"), DAY))

    def test_wrong_date_skipped(self):
        other = dt.date(2026, 12, 23)
        self.assertIsNotNone(news.skip_reason(item("f", "sport", "Old news", day=other), DAY))

    def test_length_boundary(self):
        exactly = " ".join(["word"] * news.MIN_WORDS)
        below = " ".join(["word"] * (news.MIN_WORDS - 1))
        self.assertIsNone(news.skip_reason(item("g", "sport", "Long enough", body=exactly), DAY))
        self.assertIsNotNone(news.skip_reason(item("h", "sport", "Too short", body=below), DAY))
        self.assertIsNotNone(news.skip_reason(item("i", "sport", "Short", body=SHORT), DAY))

    def test_saved_article_has_tone(self):
        art = news.to_article(item("j", "film", "Film review", tone="reviews"), "entertainment",
                              "film", DAY)
        self.assertEqual(art["tone"], "reviews")
        self.assertEqual(art["section"], "film")


class NearDuplicates(unittest.TestCase):
    def test_almost_same_headline_is_duplicate(self):
        self.assertTrue(news.is_near_dup("Team wins the cup final!",
                                         ["Team wins the cup final"]))

    def test_different_headline_is_kept(self):
        self.assertFalse(news.is_near_dup("Rain hits the coast",
                                          ["Team wins the cup final"]))


class BuildDay(unittest.TestCase):
    def test_round_robin_across_sections(self):
        table = {
            "sport": table_with("sport", 3, "Sport alpha"),
            "football": table_with("football", 3, "Football beta"),
        }
        data, _ = news.build_day(DAY, fake_fetch(table))
        sports = [a["section"] for a in data["articles"] if a["topic"] == "sports"]
        self.assertEqual(sports, ["sport", "football", "sport", "football", "sport", "football"])

    def test_cap_at_target(self):
        table = {"sport": table_with("sport", 20, "Sport gamma")}
        data, _ = news.build_day(DAY, fake_fetch(table))
        self.assertEqual(data["counts"]["sports"], news.TARGET)

    def test_news_comes_before_reviews_and_features_are_not_used(self):
        table = {"film": (table_with("film", 5, "Film news", tone="news")
                          + table_with("film", 5, "Film review", tone="reviews")
                          + table_with("film", 10, "Film feature", tone="features"))}
        calls = []
        data, _ = news.build_day(DAY, fake_fetch(table, calls))
        ent = [a["tone"] for a in data["articles"] if a["topic"] == "entertainment"]
        self.assertEqual(ent, ["news"] * 5 + ["reviews"] * 5)
        self.assertIn("culture", calls)  # only 10 news/reviews, under 15, so culture is checked

    def test_features_used_only_to_reach_eight(self):
        table = {"sport": (table_with("sport", 3, "Sport news")
                           + table_with("sport", 10, "Sport feature", tone="features"))}
        data, warnings = news.build_day(DAY, fake_fetch(table))
        sports = [a["tone"] for a in data["articles"] if a["topic"] == "sports"]
        self.assertEqual(sports, ["news"] * 3 + ["features"] * 5)
        self.assertFalse(any("sports" in w for w in warnings))

    def test_features_not_used_when_news_is_enough(self):
        table = {"sport": (table_with("sport", 9, "Sport news")
                           + table_with("sport", 10, "Sport feature", tone="features"))}
        data, _ = news.build_day(DAY, fake_fetch(table))
        sports = [a["tone"] for a in data["articles"] if a["topic"] == "sports"]
        self.assertEqual(sports, ["news"] * 9)

    def test_opinion_pieces_never_used(self):
        table = {"sport": (table_with("sport", 2, "Sport news")
                           + table_with("sport", 6, "Sport opinion", tone="comment"))}
        data, warnings = news.build_day(DAY, fake_fetch(table))
        self.assertEqual(data["counts"]["sports"], 2)
        self.assertTrue(any("sports" in w for w in warnings))

    def test_culture_only_fetched_when_entertainment_short(self):
        table = {"film": table_with("film", 20, "Film delta")}
        calls = []
        news.build_day(DAY, fake_fetch(table, calls))
        self.assertNotIn("culture", calls)

        calls = []
        news.build_day(DAY, fake_fetch({}, calls))
        self.assertIn("culture", calls)

    def test_culture_fills_short_entertainment(self):
        table = {
            "film": table_with("film", 2, "Film epsilon"),
            "culture": table_with("culture", 5, "Culture zeta"),
        }
        data, _ = news.build_day(DAY, fake_fetch(table))
        ent = [a for a in data["articles"] if a["topic"] == "entertainment"]
        self.assertEqual(len(ent), 7)
        self.assertIn("culture", {a["section"] for a in ent})

    def test_warning_when_topic_below_eight(self):
        table = {"sport": table_with("sport", 3, "Sport eta")}
        _, warnings = news.build_day(DAY, fake_fetch(table))
        self.assertTrue(any("sports" in w for w in warnings))
        self.assertTrue(any("entertainment" in w for w in warnings))

    def test_tone_counts_saved(self):
        table = {"sport": (table_with("sport", 2, "Sport news")
                           + table_with("sport", 1, "Sport match", tone="matchreports"))}
        data, _ = news.build_day(DAY, fake_fetch(table))
        self.assertEqual(data["tone_counts"]["sports"], {"news": 2, "matchreports": 1})

    def test_no_article_used_twice_across_topics(self):
        table = {
            "sport": [item("dup-1", "sport", "Shared story one")],
            "politics": [item("dup-2", "politics", "Shared story one")],
        }
        data, _ = news.build_day(DAY, fake_fetch(table))
        self.assertEqual(len(data["articles"]), 1)

    def test_same_input_same_output(self):
        table = {
            "sport": table_with("sport", 5, "Sport theta"),
            "politics": table_with("politics", 5, "Politics iota"),
        }
        a, _ = news.build_day(DAY, fake_fetch(table))
        b, _ = news.build_day(DAY, fake_fetch(table))
        self.assertEqual(a, b)

    def test_fetch_failure_propagates_so_nothing_is_saved(self):
        def broken(section, day):
            raise news.FetchError("request failed after 3 tries (HTTP 500)")
        with self.assertRaises(news.FetchError):
            news.build_day(DAY, broken)


if __name__ == "__main__":
    unittest.main()
