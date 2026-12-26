import unittest
import sys
import os
from unittest.mock import MagicMock, patch

# 모듈을 가져올 수 있도록 경로 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import translation_engines
from translation_engines import (
    is_code_or_id,
    is_remote_paid_custom_api,
    normalize_reference_text,
    apply_builtin_quest_style_translation,
    translate_local_ai,
)

class TestTranslationEngines(unittest.TestCase):
    def test_is_code_or_id(self):
        # 빈 문자열 처리
        self.assertTrue(is_code_or_id(""))
        self.assertTrue(is_code_or_id("   "))
        self.assertTrue(is_code_or_id(None))
        
        # 콜론 포함이고 띄어쓰기가 없는 경우 (예: 마인크래프트 아이템 ID)
        self.assertTrue(is_code_or_id("minecraft:stone"))
        self.assertTrue(is_code_or_id("botania:mana_pool"))
        self.assertFalse(is_code_or_id("minecraft: stone")) # 띄어쓰기 포함 시 False
        
        # 숫자만 있는 경우
        self.assertTrue(is_code_or_id("123"))
        self.assertTrue(is_code_or_id("0"))
        
        # 16진수 해시/ID
        self.assertTrue(is_code_or_id("0123456789ABCDEF"))
        self.assertTrue(is_code_or_id("3ea9d530e0")) # 길이 10
        self.assertFalse(is_code_or_id("abc")) # 짧은 영문자는 일반 텍스트로 취급해야 함
        
        # 일반 텍스트
        self.assertFalse(is_code_or_id("Hello world"))
        self.assertFalse(is_code_or_id("퀘스트 완료"))

        # FTB Quests 언어 참조 키 및 태그
        self.assertTrue(is_code_or_id("{interactions.154955d3.6819f008.title}"))
        self.assertTrue(is_code_or_id("{interactions.154955d3.6819f008.text.0}"))
        self.assertTrue(is_code_or_id("&a{ftbquests.chapter.1.title}&r"))
        self.assertTrue(is_code_or_id("{@pagebreak}"))
        self.assertTrue(is_code_or_id("{image:ftbquests:textures/item/book.png width:100 height:100 align:1}"))
        self.assertTrue(is_code_or_id("interactions.154955d3.6819f008.title"))
        self.assertFalse(is_code_or_id("Hello {player}, welcome!"))
        self.assertFalse(is_code_or_id("{Hello world}"))
        self.assertFalse(is_code_or_id("Dr.Smith"))
        self.assertFalse(is_code_or_id("Wait..."))

    def test_normalize_reference_text(self):
        self.assertEqual(normalize_reference_text(""), "")
        self.assertEqual(normalize_reference_text(None), "")
        self.assertEqual(normalize_reference_text("Hello\nWorld"), "Hello World")
        self.assertEqual(normalize_reference_text("  a   b  c "), "a b c")

    def test_apply_builtin_quest_style_translation(self):
        self.assertEqual(apply_builtin_quest_style_translation("Quest"), "퀘스트")
        self.assertEqual(apply_builtin_quest_style_translation(" Quests "), " 퀘스트 ")
        self.assertEqual(apply_builtin_quest_style_translation("Tasks"), "과제")
        self.assertEqual(apply_builtin_quest_style_translation("Not found"), "Not found")

    def test_is_remote_paid_custom_api_detection(self):
        self.assertFalse(is_remote_paid_custom_api("http://localhost:11434/v1", "gemma3:4b", ""))
        self.assertFalse(is_remote_paid_custom_api("http://127.0.0.1:1234/v1", "qwen2.5:7b", "sk-dummy"))
        self.assertFalse(is_remote_paid_custom_api("http://192.168.0.10:11434/v1", "llama3", "sk-dummy"))
        self.assertFalse(is_remote_paid_custom_api("https://openrouter.ai/api/v1", "anthropic/claude-haiku-5.5", ""))
        self.assertFalse(is_remote_paid_custom_api("https://openrouter.ai/api/v1", "google/gemini-2.0-flash-exp:free", "sk-or-test"))
        self.assertFalse(is_remote_paid_custom_api("https://openrouter.ai/api/v1", "openrouter/free", "sk-or-test"))

        self.assertTrue(is_remote_paid_custom_api("https://openrouter.ai/api/v1", "anthropic/claude-haiku-5.5", "sk-or-test"))
        self.assertTrue(is_remote_paid_custom_api("https://api.openai.com/v1", "gpt-6-luna", "sk-test"))

    def test_translate_local_ai_openrouter_headers_max_tokens_and_429_retry(self):
        captured = []
        logs = []
        calls = [0]
        fake_session = MagicMock()

        def fake_post(url, headers=None, json=None, timeout=None):
            calls[0] += 1
            captured.append({"url": url, "headers": dict(headers or {}), "json": json, "timeout": timeout})
            resp = MagicMock()
            if calls[0] == 1:
                resp.status_code = 429
                resp.text = "rate limit"
                resp.headers = {"Retry-After": "1"}
                return resp
            resp.status_code = 200
            resp.text = '["안녕", "세계"]'
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"choices": [{"message": {"content": '["안녕", "세계"]'}}]}
            return resp

        fake_session.post.side_effect = fake_post
        orig_cache = dict(translation_engines._gemini_cache)
        try:
            translation_engines._gemini_cache.clear()
            with patch.object(translation_engines.translation_memory, 'get_cached_translation', return_value=None), \
                 patch.object(translation_engines, '_get_http_session', return_value=fake_session), \
                 patch.object(translation_engines, '_sleep_with_cancel'):
                out = translate_local_ai(
                    ["Hello", "World"],
                    "https://openrouter.ai/api/v1",
                    "anthropic/claude-haiku-5.5",
                    api_key="sk-or-test",
                    log_callback=logs.append,
                )

            self.assertEqual(out, ["안녕", "세계"])
            self.assertEqual(calls[0], 2)
            self.assertEqual(captured[0]["headers"].get("HTTP-Referer"), "https://github.com/TEiBA38/QuestTranslator")
            self.assertEqual(captured[0]["headers"].get("X-Title"), "Quest Translator Pro")
            self.assertEqual(captured[0]["json"].get("max_tokens"), 8192)
            self.assertEqual(captured[0]["timeout"], 90)
            self.assertTrue(any("429" in msg and "재시도" in msg for msg in logs))
        finally:
            translation_engines._gemini_cache.clear()
            translation_engines._gemini_cache.update(orig_cache)

    def test_translate_local_ai_handles_none_base_url_without_crash(self):
        logs = []
        orig_cache = dict(translation_engines._gemini_cache)
        try:
            translation_engines._gemini_cache.clear()
            with patch.object(translation_engines.translation_memory, 'get_cached_translation', return_value=None):
                out = translate_local_ai(["Hello"], None, "qwen2.5:7b", log_callback=logs.append)
            self.assertEqual(out, ["Hello"])
            self.assertTrue(any("Base URL" in msg for msg in logs))
        finally:
            translation_engines._gemini_cache.clear()
            translation_engines._gemini_cache.update(orig_cache)

if __name__ == '__main__':
    unittest.main()
