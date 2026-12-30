"""
Searchable catalogue of 128 real languages for STUDY KC AI with honest provider capability flags.
Never claims unsupported TTS, STT, or AI video voiceover languages work natively.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class LanguageEntry:
    code: str
    english_name: str
    native_name: str
    rtl: bool = False
    ai_chat_supported: bool = True
    subtitle_supported: bool = True
    tts_tier: str = "device_dependent"  # verified_major | device_dependent | limited
    stt_tier: str = "device_dependent"  # verified_major | device_dependent | limited
    video_voice_tier: str = "text_overlay_only"  # provider_supported | experimental | text_overlay_only

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 128 real BCP-47 languages (25 explicitly requested + 103 global & Indic languages)
LANGUAGE_CATALOGUE: tuple[LanguageEntry, ...] = (
    # Primary & Explicitly Requested (25)
    LanguageEntry("en-IN", "English (India)", "English", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("en-US", "English (US)", "English (US)", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("hi-IN", "Hindi", "हिन्दी", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("hi-Latn", "Hinglish", "Hinglish (Roman Hindi)", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("pa-IN", "Punjabi", "ਪੰਜਾਬੀ", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("sa-IN", "Sanskrit", "संस्कृतम्", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("bn-IN", "Bengali", "বাংলা", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("mr-IN", "Marathi", "मराठी", False, True, True, "verified_major", "verified_major", "experimental"),
    LanguageEntry("gu-IN", "Gujarati", "ગુજરાતી", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("ta-IN", "Tamil", "தமிழ்", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("te-IN", "Telugu", "తెలుగు", False, True, True, "verified_major", "verified_major", "experimental"),
    LanguageEntry("kn-IN", "Kannada", "ಕನ್ನಡ", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("ml-IN", "Malayalam", "മലയാളം", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("ur-PK", "Urdu", "اردو", True, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("or-IN", "Odia", "ଓଡ଼ିଆ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("as-IN", "Assamese", "অসমীয়া", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ne-NP", "Nepali", "नेपाली", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("ar-SA", "Arabic", "العربية", True, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("fr-FR", "French", "Français", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("de-DE", "German", "Deutsch", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("es-ES", "Spanish", "Español", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("pt-BR", "Portuguese (Brazil)", "Português", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("zh-CN", "Chinese (Simplified)", "简体中文", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("ja-JP", "Japanese", "日本語", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("ko-KR", "Korean", "한국어", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("ru-RU", "Russian", "Русский", False, True, True, "verified_major", "verified_major", "provider_supported"),
    # Additional Indic & Regional Languages
    LanguageEntry("en-GB", "English (UK)", "English (UK)", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("bn-BD", "Bengali (Bangladesh)", "বাংলা (বাংলাদেশ)", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("pa-PK", "Punjabi (Shahmukhi)", "پنجابی", True, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ur-IN", "Urdu (India)", "اردو (بھارت)", True, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("mai-IN", "Maithili", "मैथिली", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("bho-IN", "Bhojpuri", "भोजपुरी", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("doi-IN", "Dogri", "डोगरी", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ks-IN", "Kashmiri", "کٲشُر", True, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("kok-IN", "Konkani", "कोंकणी", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mni-IN", "Manipuri (Meitei)", "মৈতৈলোন্", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("sat-IN", "Santali", "ᱥᱟᱱᱛᱟᱲᱤ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("sd-PK", "Sindhi", "سنڌي", True, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("brx-IN", "Bodo", "बड़ो", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("awa-IN", "Awadhi", "अवधी", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mag-IN", "Magahi", "मगही", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("raj-IN", "Rajasthani", "राजस्थानी", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("hne-IN", "Chhattisgarhi", "छत्तीसगढ़ी", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("tcy-IN", "Tulu", "ತುಳು", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("si-LK", "Sinhala", "සිංහල", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("dz-BT", "Dzongkha", "རྫོང་ཁ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("bo-CN", "Tibetan", "བོད་ཡིག", False, True, True, "limited", "limited", "text_overlay_only"),
    # European Languages
    LanguageEntry("it-IT", "Italian", "Italiano", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("nl-NL", "Dutch", "Nederlands", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("pl-PL", "Polish", "Polski", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("uk-UA", "Ukrainian", "Українська", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("pt-PT", "Portuguese (Portugal)", "Português (PT)", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("sv-SE", "Swedish", "Svenska", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("da-DK", "Danish", "Dansk", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("fi-FI", "Finnish", "Suomi", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("nb-NO", "Norwegian", "Norsk Bokmål", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("cs-CZ", "Czech", "Čeština", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("sk-SK", "Slovak", "Slovenčina", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("hu-HU", "Hungarian", "Magyar", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("ro-RO", "Romanian", "Română", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("bg-BG", "Bulgarian", "Български", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("el-GR", "Greek", "Ελληνικά", False, True, True, "verified_major", "verified_major", "experimental"),
    LanguageEntry("hr-HR", "Croatian", "Hrvatski", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("sr-RS", "Serbian", "Српски", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("sl-SI", "Slovenian", "Slovenščina", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("et-EE", "Estonian", "Eesti", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("lv-LV", "Latvian", "Latviešu", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("lt-LT", "Lithuanian", "Lietuvių", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("ca-ES", "Catalan", "Català", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("gl-ES", "Galician", "Galego", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("eu-ES", "Basque", "Euskara", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ga-IE", "Irish", "Gaeilge", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("cy-GB", "Welsh", "Cymraeg", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("gd-GB", "Scottish Gaelic", "Gàidhlig", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("is-IS", "Icelandic", "Íslenska", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("sq-AL", "Albanian", "Shqip", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mk-MK", "Macedonian", "Македонски", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("bs-BA", "Bosnian", "Bosanski", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("be-BY", "Belarusian", "Беларуская", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mt-MT", "Maltese", "Malti", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("lb-LU", "Luxembourgish", "Lëtzebuergesch", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("fy-NL", "Western Frisian", "Frysk", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("la", "Latin", "Latina", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("eo", "Esperanto", "Esperanto", False, True, True, "limited", "limited", "text_overlay_only"),
    # Middle East & Central Asia
    LanguageEntry("tr-TR", "Turkish", "Türkçe", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("fa-IR", "Persian (Farsi)", "فارسی", True, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("he-IL", "Hebrew", "עברית", True, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("ps-AF", "Pashto", "پښتو", True, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ku-TR", "Kurdish (Kurmanji)", "Kurdî", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ckb-IQ", "Kurdish (Sorani)", "سۆرانی", True, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("az-AZ", "Azerbaijani", "Azərbaycan", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ka-GE", "Georgian", "ქართული", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("hy-AM", "Armenian", "Հայերեն", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("kk-KZ", "Kazakh", "Қазақ тілі", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("uz-UZ", "Uzbek", "Oʻzbekcha", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ky-KG", "Kyrgyz", "Кыргызча", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("tg-TJ", "Tajik", "Тоҷикӣ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("tk-TM", "Turkmen", "Türkmençe", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ug-CN", "Uyghur", "ئۇيغۇرچە", True, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mn-MN", "Mongolian", "Монгол", False, True, True, "limited", "limited", "text_overlay_only"),
    # East & Southeast Asia
    LanguageEntry("zh-TW", "Chinese (Traditional)", "繁體中文", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("yue-HK", "Cantonese", "粵語", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("id-ID", "Indonesian", "Bahasa Indonesia", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("ms-MY", "Malay", "Bahasa Melayu", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("vi-VN", "Vietnamese", "Tiếng Việt", False, True, True, "verified_major", "verified_major", "provider_supported"),
    LanguageEntry("th-TH", "Thai", "ไทย", False, True, True, "verified_major", "verified_major", "experimental"),
    LanguageEntry("tl-PH", "Filipino (Tagalog)", "Tagalog", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("my-MM", "Burmese", "မြန်မာဘာသာ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("km-KH", "Khmer", "ខ្មែរ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("lo-LA", "Lao", "ລາວ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("jv-ID", "Javanese", "Basa Jawa", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("su-ID", "Sundanese", "Basa Sunda", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ceb-PH", "Cebuano", "Sinugboanon", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ilo-PH", "Ilocano", "Ilokano", False, True, True, "limited", "limited", "text_overlay_only"),
    # Africa & Americas & Oceania
    LanguageEntry("sw-KE", "Swahili", "Kiswahili", False, True, True, "device_dependent", "device_dependent", "experimental"),
    LanguageEntry("am-ET", "Amharic", "አማርኛ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ha-NG", "Hausa", "Hausa", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("yo-NG", "Yoruba", "Yorùbá", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ig-NG", "Igbo", "Asụsụ Igbo", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("zu-ZA", "Zulu", "isiZulu", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("xh-ZA", "Xhosa", "isiXhosa", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("af-ZA", "Afrikaans", "Afrikaans", False, True, True, "device_dependent", "device_dependent", "text_overlay_only"),
    LanguageEntry("st-ZA", "Sesotho", "Sesotho", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("sn-ZW", "Shona", "chiShona", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("so-SO", "Somali", "Soomaali", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("rw-RW", "Kinyarwanda", "Ikinyarwanda", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("om-ET", "Oromo", "Afaan Oromoo", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ti-ET", "Tigrinya", "ትግርኛ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mg-MG", "Malagasy", "Malagasy", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("ht-HT", "Haitian Creole", "Kreyòl Ayisyen", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("qu-PE", "Quechua", "Runasimi", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("gn-PY", "Guarani", "Avañe'ẽ", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("mi-NZ", "Māori", "Te Reo Māori", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("sm-WS", "Samoan", "Gagana Samoa", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("haw-US", "Hawaiian", "ʻŌlelo Hawaiʻi", False, True, True, "limited", "limited", "text_overlay_only"),
    LanguageEntry("es-MX", "Spanish (Mexico)", "Español (MX)", False, True, True, "verified_major", "verified_major", "provider_supported"),
)

_BY_CODE: dict[str, LanguageEntry] = {entry.code.lower(): entry for entry in LANGUAGE_CATALOGUE}
_BY_PREFIX: dict[str, LanguageEntry] = {}
for _entry in LANGUAGE_CATALOGUE:
    _prefix = _entry.code.split("-")[0].lower()
    _BY_PREFIX.setdefault(_prefix, _entry)


def get_language(code: str | None) -> LanguageEntry | None:
    clean = (code or "").strip().lower().replace("_", "-")
    if not clean:
        return None
    if clean in _BY_CODE:
        return _BY_CODE[clean]
    return _BY_PREFIX.get(clean.split("-")[0])


def search_languages(query: str = "", limit: int = 200) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    safe_limit = max(1, min(300, int(limit)))
    results: list[LanguageEntry] = []
    for entry in LANGUAGE_CATALOGUE:
        if not q or q in entry.code.lower() or q in entry.english_name.lower() or q in entry.native_name.lower():
            results.append(entry)
            if len(results) >= safe_limit:
                break
    return [item.to_dict() for item in results]
