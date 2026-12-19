"""Light Arabic text normalization used by the keyword (BM25) baseline.

We keep this deliberately simple: the point of the project is to show what
keyword search can and cannot do, so we give it a fair, standard setup.
"""

import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_NON_WORD = re.compile(r"[^\w\s]")

STOPWORDS = {
    "في", "من", "على", "عن", "الى", "إلى", "ع", "عال", "مع", "او", "أو", "و",
    "هل", "ما", "ماذا", "كيف", "متى", "هذا", "هذه", "التي", "الذي", "ان", "أن",
    "لا", "ولا", "انا", "أنا", "اللي", "تبع", "شو", "اشي", "بدي", "عشان",
}


def normalize(text: str) -> str:
    """Remove diacritics and tatweel, unify alef/ya/ta-marbuta forms."""
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = _NON_WORD.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str) -> list[str]:
    """Normalize, split on spaces, drop stopwords and strip the definite article."""
    tokens = []
    for tok in normalize(text).split():
        if tok in STOPWORDS:
            continue
        for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
            if tok.startswith(prefix) and len(tok) - len(prefix) >= 2:
                tok = tok[len(prefix):]
                break
        tokens.append(tok)
    return tokens
