import unittest
import sys
import os

# 모듈을 가져올 수 있도록 경로 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from file_processors import extract_snbt_targets

class TestFileProcessors(unittest.TestCase):
    def test_extract_snbt_targets(self):
        sample_snbt = """{
            id: "12345678"
            title: "Hello Quest"
            subtitle: "A short subtitle"
            description: [
                "This is line 1."
                "This is line 2."
                "Ignore me because minecraft:stone"
            ]
            dependencies: ["11112222"]
            icon: "minecraft:grass_block"
            tasks: [{
                id: "22223333"
                type: "item"
                item: "minecraft:dirt"
            }]
        }"""
        
        lines, targets = extract_snbt_targets(sample_snbt)
        # expected targets:
        # 1. title: "Hello Quest"
        # 2. subtitle: "A short subtitle"
        # 3. description: ["This is line 1."]
        # 4. description: ["This is line 2."]
        # (The "minecraft:stone" line is filtered out because it's considered code/ID if it matches `is_code_or_id`. Wait, it has spaces, so it might not be filtered unless the exact logic in is_code_or_id filters it.)
        
        extracted_texts = [t[2] for t in targets]
        self.assertIn("Hello Quest", extracted_texts)
        self.assertIn("A short subtitle", extracted_texts)
        self.assertIn("This is line 1.", extracted_texts)
        self.assertIn("This is line 2.", extracted_texts)
        
        # Check that ignored keys aren't captured as targets
        self.assertNotIn("minecraft:grass_block", extracted_texts) # icon
        self.assertNotIn("minecraft:dirt", extracted_texts) # item

    def test_extract_snbt_lang_single_line_arrays(self):
        sample = '''{
            quest.070CAEAD.quest_desc: ["Single line quest desc"]
            "quest.070CAEAD.quest_desc": ["Quoted key quest desc"]
            "ftbquests.chapter.1.description": ["FTB quoted array desc"]
            title: ["Array title value"]
        }'''
        _, targets = extract_snbt_targets(sample)
        extracted = [t[2] for t in targets]
        self.assertIn("Single line quest desc", extracted)
        self.assertIn("Quoted key quest desc", extracted)
        self.assertIn("FTB quoted array desc", extracted)
        self.assertIn("Array title value", extracted)

    def test_extract_snbt_targets_skips_ftbquests_keys_and_image_tags(self):
        content = "\n".join([
            'title: "{interactions.154955d3.6819f008.title}"',
            'subtitle: "&e{interactions.154955d3.6819f008.desc}"',
            'description: [',
            '  "{interactions.154955d3.6819f008.text.0}"',
            '  "{image:ftbquests:textures/item/book.png width:100 height:100 align:1}"',
            '  "Actual English sentence"',
            ']',
        ])
        _, targets = extract_snbt_targets(content)
        self.assertEqual([t[2] for t in targets], ["Actual English sentence"])

    def test_translate_jobs_parallel_routes_local_ai_mega_batch(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import file_processors
        import translation_runner

        lines_a, targets_a = file_processors.extract_snbt_targets('title: "First Quest"')
        lines_b, targets_b = file_processors.extract_snbt_targets('title: "Second Quest"\nsubtitle: "Third Line"')

        jobs = [
            {
                "kind": "snbt",
                "target_path": "a.snbt",
                "rel_path": "a.snbt",
                "lines": lines_a,
                "targets": targets_a,
                "translated_map": {},
            },
            {
                "kind": "snbt",
                "target_path": "b.snbt",
                "rel_path": "b.snbt",
                "lines": lines_b,
                "targets": targets_b,
                "translated_map": {},
            },
        ]

        statuses = []
        runner = translation_runner.TranslationMixin()
        runner.app_state = SimpleNamespace(glossaries_by_lang={}, glossary={})
        runner.is_cancelled = lambda: False
        runner.route_log = lambda msg: None
        runner.set_status = statuses.append
        runner.update_progress = lambda p: None

        captured_calls = []
        completed_jobs = []

        def fake_run_batch(items, text_extractor, engine_key, api_key, is_paid, **kwargs):
            kwargs["progress_callback"](1, len(items))
            captured_calls.append({
                "texts": [text_extractor(it) for it in items],
                "engine_key": engine_key,
                "custom_url": kwargs.get("custom_url"),
            })
            return [f"KO:{text_extractor(it)}" for it in items]

        with patch.object(file_processors, "_run_batch_jobs", side_effect=fake_run_batch):
            runner._translate_jobs_parallel(
                jobs,
                api_key="",
                is_paid=False,
                ai_model="gemma3:4b",
                target_lang="한국어 (Korean)",
                on_job_completed=lambda job: completed_jobs.append(job["rel_path"]),
                engine_key="local_ai",
                custom_url="http://localhost:11434/v1",
            )

        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["engine_key"], "local_ai")
        self.assertEqual(captured_calls[0]["custom_url"], "http://localhost:11434/v1")
        self.assertEqual(captured_calls[0]["texts"], ["First Quest", "Second Quest", "Third Line"])
        self.assertTrue(any("Local AI" in s for s in statuses))
        self.assertEqual(completed_jobs, ["a.snbt", "b.snbt"])

    def test_app_state_records_and_formats_translation_models(self):
        from state_manager import AppState, format_model_display

        self.assertEqual(format_model_display("gemini_batch", "gemini-3.5-flash-lite (가성비 추천)"), "gemini-3.5-flash-lite")
        self.assertEqual(format_model_display("gemini_batch", ""), "gemini-3.5-flash-lite")
        self.assertEqual(format_model_display("local_ai", "anthropic/claude-haiku-5.5"), "anthropic/claude-haiku-5.5")

        state = AppState()
        mp = "C:/modpacks/FTB Interactions"
        self.assertEqual(state.get_modpack_model_summary(mp), "")

        state.record_translation_model(mp, "quest", "hf.co/bartowski/google_gemma-3-12b-it-GGUF:IQ3_M", timestamp="2026-11-21 01:00:00")
        self.assertEqual(state.get_modpack_model_summary(mp, compact=False), "🤖 퀘스트 모델: google_gemma-3-12b-it-GGUF:IQ3_M")

        state.record_translation_model(mp, "pack", "anthropic/claude-haiku-5.5", timestamp="2026-11-21 01:30:00")
        self.assertEqual(
            state.get_modpack_model_summary(mp, compact=False),
            "🤖 퀘스트: google_gemma-3-12b-it-GGUF:IQ3_M · 리소스팩: anthropic/claude-haiku-5.5",
        )
        self.assertEqual(state.get_modpack_model_summary(mp, compact=True), "🤖 최근: anthropic/claude-haiku-5.5")

    def test_create_combined_resource_pack_includes_model_in_pack_mcmeta(self):
        import json
        import tempfile
        import zipfile
        import mod_jar_extractor

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_with_model = os.path.join(tmpdir, "with_model.zip")
            zip_without_model = os.path.join(tmpdir, "without_model.zip")

            langs = {"testmod.jar": {"assets/testmod/lang/en_us.lang": "item.test=테스트"}}
            mod_jar_extractor.create_combined_resource_pack(
                langs, {}, zip_with_model, modpack_dir=None, custom_map={}, append_english=False, model_name="anthropic/claude-haiku-5.5"
            )
            mod_jar_extractor.create_combined_resource_pack(
                langs, {}, zip_without_model, modpack_dir=None, custom_map={}, append_english=False, model_name=None
            )

            with zipfile.ZipFile(zip_with_model, "r") as zf:
                meta = json.loads(zf.read("pack.mcmeta").decode("utf-8"))
                self.assertIn("Model: anthropic/claude-haiku-5.5", meta["pack"]["description"])

            with zipfile.ZipFile(zip_without_model, "r") as zf:
                meta = json.loads(zf.read("pack.mcmeta").decode("utf-8"))
                self.assertEqual(meta["pack"]["description"], "QuestTranslatorPro Korean Translation")

if __name__ == '__main__':
    unittest.main()
