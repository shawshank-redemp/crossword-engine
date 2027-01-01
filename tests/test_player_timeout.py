"""ollama_ask: a reply limit (num_predict), a timeout that is tried again, and '' when every try
times out, so one stuck question never stops a run. A model that is not running still stops it.
No Ollama needed: urlopen is replaced. Run: python3 -m unittest discover -s tests -v"""
import io
import json
import os
import sys
import unittest
import urllib.error
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import player  # noqa: E402


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def reply(text):
    return FakeResponse(json.dumps({"response": text}).encode("utf-8"))


class OllamaCalls(unittest.TestCase):
    def test_every_call_asks_for_at_most_60_tokens_and_has_a_60_second_timeout(self):
        self.assertEqual(player.MAX_REPLY_TOKENS, 60)
        self.assertEqual(player.TIMEOUT_SECONDS, 60)
        with mock.patch("player.urllib.request.urlopen", return_value=reply("DOGS")) as up:
            self.assertEqual(player.ollama_ask("Clue: x"), "DOGS")
        req = up.call_args[0][0]
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["options"]["num_predict"], 60)
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertEqual(body["options"]["seed"], player.SEED)
        self.assertEqual(up.call_args[1]["timeout"], 60)

    def test_a_timeout_is_tried_again_and_the_second_reply_is_used(self):
        answers = [TimeoutError("timed out"), reply("CATS")]

        def fake(req, timeout):
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a
        with mock.patch("player.urllib.request.urlopen", side_effect=fake) as up:
            self.assertEqual(player.ollama_ask("Clue: x"), "CATS")
        self.assertEqual(up.call_count, 2)

    def test_two_timeouts_give_an_empty_reply_and_the_run_goes_on(self):
        with mock.patch("player.urllib.request.urlopen",
                        side_effect=TimeoutError("timed out")) as up:
            self.assertEqual(player.ollama_ask("Clue: x"), "")
        self.assertEqual(up.call_count, player.TIMEOUT_TRIES)

    def test_a_timeout_wrapped_in_a_url_error_is_tried_again_too(self):
        err = urllib.error.URLError(TimeoutError("timed out"))
        with mock.patch("player.urllib.request.urlopen", side_effect=[err, reply("OWL")]):
            self.assertEqual(player.ollama_ask("Clue: x"), "OWL")

    def test_ollama_not_running_still_stops_the_run(self):
        err = urllib.error.URLError(ConnectionRefusedError("refused"))
        with mock.patch("player.urllib.request.urlopen", side_effect=err):
            with self.assertRaises(player.PlayerError):
                player.ollama_ask("Clue: x")

    def test_one_stuck_question_gives_empty_and_the_next_question_still_runs(self):
        words = [{"id": "1A", "clue": "Bird", "direction": "across", "row": 1, "col": 1, "length": 3},
                 {"id": "1D", "clue": "Wise", "direction": "down", "row": 1, "col": 1, "length": 4}]
        seen = []

        def fake(req, timeout):
            prompt = json.loads(req.data.decode("utf-8"))["prompt"]
            seen.append(prompt)
            if "Bird" in prompt:
                raise TimeoutError("timed out")
            return reply("OWLS")
        with mock.patch("player.urllib.request.urlopen", side_effect=fake):
            attempts, gave_up, solved = player.play_persona(
                words, lambda wid: [], ["1A", "1D"], player.ollama_ask,
                lambda wid, guess: guess == "OWLS" and wid == "1D", None)
        self.assertEqual(attempts[0]["guess"], "")
        self.assertEqual(attempts[-1]["guess"], "")
        self.assertTrue(any("Wise" in p for p in seen))


if __name__ == "__main__":
    unittest.main()
