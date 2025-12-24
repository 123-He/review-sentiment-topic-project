import re
import html

_URL_RE = re.compile(r"(http\S+|www\.\S+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")

def clean_english_text(text: str) -> str:
    """Minimal, safe cleaning for English reviews.
    - unescape HTML entities
    - remove HTML tags
    - replace URLs with token 'URL'
    - lowercase
    - normalize spaces
    Keep negations (not/no/never) by default (do NOT remove stopwords here).
    """
    if text is None:
        return ""
    s = str(text)

    s = html.unescape(s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" URL ", s)
    s = s.lower()
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s

def looks_empty(text: str) -> bool:
    if text is None:
        return True
    s = str(text).strip()
    if s == "":
        return True
    if s.lower() in {"null", "none", "nan"}:
        return True
    return False
