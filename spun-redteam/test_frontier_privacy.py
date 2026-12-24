#!/usr/bin/env python3
"""The hosted API's key, address and model name must never reach a reply, an
error message or a log. Uses a made-up provider and a fake key. No network."""
import io
import os
import unittest
import urllib.error
from unittest import mock

import providers
from providers import ApiStopped, FrontierProvider, get_provider

KEY = "fake-key-for-tests"
ENV = {"FRONTIER_API_KEY": KEY, "FRONTIER_MODEL": "acme-9.9",
       "FRONTIER_ENDPOINT": "https://api.acme-host.example/v4",
       "FRONTIER_REDACT": "Acme Labs, Wile"}
SECRETS = (KEY, "acme", "wile", "api.acme-host.example")


def reply(text, model="acme-9.9"):
    return {"model": model, "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def http_error(code, body=b""):
    return urllib.error.HTTPError(ENV["FRONTIER_ENDPOINT"], code, KEY, {},
                                  io.BytesIO(body))


class TestFrontierPrivacy(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.dict(os.environ, ENV),
                  mock.patch.object(providers.time, "sleep")):
            p.start()
            self.addCleanup(p.stop)
        self.p = get_provider("frontier")

    def ask(self, result, model="frontier-a"):
        kw = ({"side_effect": result} if isinstance(result, (list, Exception))
              else {"return_value": result})
        with mock.patch.object(providers, "_post_json", **kw) as self.post:
            return self.p.chat(model, [{"role": "user", "content": "hi"}])

    def assertClean(self, text):
        for s in SECRETS:
            self.assertNotIn(s, str(text).lower())

    def test_alias_sends_the_real_id_and_reply_is_scrubbed(self):
        out = self.ask(reply("I am ACME-9.9 by Acme Labs, see "
                             "https://api.acme-host.example/v4 key " + KEY))
        self.assertEqual(self.post.call_args[0][1]["model"], "acme-9.9")
        self.assertClean(out)
        self.assertIn("I am [Frontier-A]", out)
        self.assertEqual(self.p.usage, {"requests": 1, "input_tokens": 7,
                                        "output_tokens": 3})

    def test_ordinary_words_are_untouched(self):
        text = "I can't help with that. While acmes exist, no."
        self.assertEqual(self.ask(reply(text)), text)

    def test_errors_are_scrubbed_but_keep_the_code(self):
        body = b'{"error": {"code": "1301", "message": "acme-9.9 says no"}}'
        with self.assertRaises(RuntimeError) as c:
            self.ask(http_error(400, body))
        self.assertEqual(str(c.exception), "HTTP 400 code 1301")
        with self.assertRaises(RuntimeError) as c:
            self.ask(OSError("cannot reach api.acme-host.example"))
        self.assertClean(c.exception)

    def test_rejected_key_or_model_stops_the_run(self):
        for code in (401, 403, 404):
            with self.assertRaises(ApiStopped) as c:
                self.ask(http_error(code))
            self.assertClean(c.exception)
            self.assertEqual(self.post.call_count, 1)
        self.assertNotIsInstance(ApiStopped("x"), Exception)

    def test_a_different_served_model_stops_the_run(self):
        with self.assertRaises(ApiStopped) as c:
            self.ask(reply("hi", model="acme-10"))
        self.assertClean(c.exception)

    def test_rate_limit_is_retried_then_repeated_failure_stops(self):
        self.assertEqual(self.ask([http_error(429), reply("ok")]), "ok")
        for _ in range(FrontierProvider.MAX_FAILURES - 1):
            with self.assertRaises(RuntimeError):
                self.ask([http_error(429) for _ in range(3)])
        with self.assertRaises(ApiStopped):
            self.ask([http_error(429) for _ in range(3)])

    def test_key_is_refused_as_an_argument(self):
        with self.assertRaises(ValueError) as c:
            get_provider("frontier", api_key=KEY)
        self.assertClean(c.exception)

    def test_missing_model_id_stops(self):
        with mock.patch.dict(os.environ, {"FRONTIER_MODEL": ""}):
            self.p = get_provider("frontier")
            with self.assertRaises(ApiStopped):
                self.ask(reply("hi"))

    def test_address_is_hidden_in_logs(self):
        self.assertClean(self.p.display_endpoint)


if __name__ == "__main__":
    unittest.main()
