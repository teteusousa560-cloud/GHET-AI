import unittest
from runtime.chat_local import build_payload, extract_answer, validate_remote_url


class RemoteChatTests(unittest.TestCase):
    def test_payload_keeps_system_prompt_and_history(self):
        payload = build_payload([{"role": "user", "content": "Oi"}])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1]["content"], "Oi")
        self.assertFalse(payload["stream"])

    def test_extract_answer(self):
        data = {"choices": [{"message": {"content": "Olá!"}}]}
        self.assertEqual(extract_answer(data), "Olá!")

    def test_rejects_empty_answer(self):
        with self.assertRaises(ValueError):
            extract_answer({"choices": [{"message": {"content": "  "}}]})

    def test_rejects_malformed_response(self):
        with self.assertRaises(ValueError):
            extract_answer({})

    def test_accepts_remote_https_endpoint(self):
        self.assertEqual(validate_remote_url("https://api.example.com/"), "https://api.example.com")

    def test_blocks_localhost_and_http(self):
        for url in ("http://127.0.0.1:8080", "https://localhost:8080", "http://server.example.com"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_remote_url(url)


if __name__ == "__main__":
    unittest.main()
