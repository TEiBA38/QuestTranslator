import time
from constants import DEFAULT_GLOSSARY, normalize_model_name


def format_model_display(engine_key, ai_model=None, custom_url=None):
    clean = normalize_model_name(ai_model)
    if clean:
        return clean
    fallbacks = {
        "gemini_batch": "gemini-3.5-flash-lite",
        "openai": "gpt-6-luna",
        "claude": "claude-haiku-5-5",
        "deepseek": "deepseek-flash",
        "mock": "Mock",
    }
    return fallbacks.get(engine_key, engine_key or "AI")


class AppState:
    def __init__(self):
        self.cancel_requested = False
        self.scan_thread_active = False
        self.is_translating = False
        self.translated_history = {}
        self.translated_models = {}
        self.glossaries_by_lang = {}
        self.glossary = DEFAULT_GLOSSARY.copy()

    def record_translation_model(self, modpack_path, kind, model_name, timestamp=None):
        if not modpack_path or not model_name:
            return
        ts = timestamp or time.strftime("%Y-%m-%d %H:%M:%S")
        clean_model = str(model_name).strip()
        if not clean_model:
            return
        entry = self.translated_models.get(modpack_path)
        if not isinstance(entry, dict):
            entry = {}
        entry[kind] = {"model": clean_model, "at": ts}
        entry["last"] = {"model": clean_model, "kind": kind, "at": ts}
        self.translated_models[modpack_path] = entry

    def get_modpack_model_summary(self, modpack_path, compact=False):
        entry = self.translated_models.get(modpack_path)
        if not isinstance(entry, dict) or not entry:
            return ""

        def _short(m, max_len):
            s = str(m).strip()
            if s.startswith("hf.co/"):
                s = s.split("/")[-1]
            if compact and len(s) > max_len:
                return s[: max_len - 3] + "..."
            return s

        q_model = (entry.get("quest") or {}).get("model")
        p_model = (entry.get("pack") or {}).get("model")
        last_model = (entry.get("last") or {}).get("model")

        if compact:
            if q_model and p_model and q_model != p_model:
                return f"🤖 최근: {_short(last_model or p_model, 30)}"
            m = q_model or p_model or last_model
            return f"🤖 {_short(m, 32)}" if m else ""

        if q_model and p_model and q_model != p_model:
            return f"🤖 퀘스트: {_short(q_model, 40)} · 리소스팩: {_short(p_model, 40)}"
        if q_model and p_model:
            return f"🤖 최근 모델: {_short(q_model, 48)}"
        if q_model:
            return f"🤖 퀘스트 모델: {_short(q_model, 48)}"
        if p_model:
            return f"🤖 리소스팩 모델: {_short(p_model, 48)}"
        if last_model:
            return f"🤖 최근 모델: {_short(last_model, 48)}"
        return ""

    def sync_glossary(self, lang):
        if lang not in self.glossaries_by_lang:
            if lang == "한국어 (Korean)":
                self.glossaries_by_lang[lang] = DEFAULT_GLOSSARY.copy()
            else:
                self.glossaries_by_lang[lang] = {}
        self.glossary = self.glossaries_by_lang[lang]
