import unittest
from runtime.chat_local import build_payload, extract_answer


class LocalChatTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
