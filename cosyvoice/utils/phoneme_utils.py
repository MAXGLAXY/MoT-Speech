"""Lightweight English G2P phoneme vocabulary and batched normalization for CTC alignment."""

import re
import shutil
import subprocess

# 0 is strictly reserved for CTC <blank>, 1 for <unk>.
ESPEAK_EN_PHONES = [
    "iː", "uː", "ɑː", "ɔː", "ɜː", "eɪ", "aɪ", "ɔɪ", "aʊ", "oʊ", "əʊ",
    "ɪə", "ɛə", "ʊə", "tʃ", "dʒ", "aɪə", "aʊə",
    "p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "ð", "s", "z", "ʃ", "ʒ", "h",
    "m", "n", "ŋ", "l", "ɹ", "r", "w", "j", "ɾ", "ʔ",
    "ɪ", "ɛ", "æ", "ʌ", "ɑ", "ɒ", "ɔ", "ʊ", "ə", "ɚ", "ᵻ", "ɐ", "i", "u", "e", "o",
]

PHONEME_VOCAB = {"<blank>": 0, "<unk>": 1}
for _idx, _sym in enumerate(ESPEAK_EN_PHONES, start=2):
    PHONEME_VOCAB[_sym] = _idx

PHONEME_VOCAB_SIZE = len(PHONEME_VOCAB)
_SORTED_SYMBOLS = sorted(ESPEAK_EN_PHONES, key=lambda s: (-len(s), s))
_STRESS_TRANS = str.maketrans("", "", "ˈˌ͡\u200dːˑ")  # keep ː for long vowels first; strip only stress/tie below
_CLEAN_TRANS = str.maketrans("", "", "ˈˌ͡\u200d")

_INFLECT_ENGINE = None


def _get_inflect():
    global _INFLECT_ENGINE
    if _INFLECT_ENGINE is None:
        try:
            import inflect
            _INFLECT_ENGINE = inflect.engine()
        except Exception:
            _INFLECT_ENGINE = False
    return _INFLECT_ENGINE


def normalize_english_text(text: str) -> str:
    """Normalize punctuation, ALL-CAPS words, and simple digits before G2P."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[-—–]+", " ", text)
    engine = _get_inflect()
    if engine:
        def _num_repl(match):
            token = match.group(0)
            try:
                return engine.number_to_words(token)
            except Exception:
                return token
        text = re.sub(r"\b\d+(?:\.\d+)?\b", _num_repl, text)
    # Lowercase ALL-CAPS tokens (>1 char) so eSpeak reads them naturally instead of spelling letters.
    def _caps_repl(match):
        word = match.group(0)
        return word.lower() if len(word) >= 2 else word
    text = re.sub(r"\b[A-Z]{2,}\b", _caps_repl, text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_espeak_ipa_line(ipa_line: str) -> list[int]:
    cleaned = ipa_line.strip().translate(_CLEAN_TRANS)
    if not cleaned:
        return []
    ids: list[int] = []
    for chunk in re.split(r"[|\s,;:.!?\"'()\[\]]+", cleaned):
        pos = 0
        n = len(chunk)
        while pos < n:
            matched = None
            for sym in _SORTED_SYMBOLS:
                if chunk.startswith(sym, pos):
                    matched = sym
                    break
            if matched is not None:
                ids.append(PHONEME_VOCAB[matched])
                pos += len(matched)
            else:
                # Try stripping length mark fallback or skip unknown diacritic
                ch = chunk[pos]
                if ch in PHONEME_VOCAB:
                    ids.append(PHONEME_VOCAB[ch])
                elif ch not in ("ː", "ˑ", "̩", "̯"):
                    ids.append(PHONEME_VOCAB["<unk>"])
                pos += 1
    return ids


def text_to_phoneme_ids(text: str, espeak_bin: str | None = None) -> list[int]:
    return texts_to_phoneme_ids_batch([text], espeak_bin=espeak_bin)[0]


def texts_to_phoneme_ids_batch(
    texts: list[str],
    *,
    espeak_bin: str | None = None,
    batch_size: int = 500,
) -> list[list[int]]:
    if espeak_bin is None:
        espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak_bin is None:
        raise RuntimeError("espeak or espeak-ng binary is required for phoneme extraction.")
    normalized = [normalize_english_text(t).replace("\n", " ") or "." for t in texts]
    results: list[list[int]] = []
    for start in range(0, len(normalized), batch_size):
        chunk = normalized[start:start + batch_size]
        # Wrap each utterance on its own line; eSpeak outputs one line per input line.
        payload = "\n".join(chunk) + "\n"
        proc = subprocess.run(
            [espeak_bin, "-q", "--ipa", "--sep=|", "-v", "en-us", "--stdin"],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
        )
        lines = proc.stdout.splitlines()
        if len(lines) < len(chunk):
            # Fallback per-utterance if eSpeak merged empty lines
            lines = []
            for item in chunk:
                p = subprocess.run(
                    [espeak_bin, "-q", "--ipa", "--sep=|", "-v", "en-us", "--stdin"],
                    input=item + "\n",
                    capture_output=True,
                    text=True,
                    check=True,
                )
                lines.append(" ".join(p.stdout.splitlines()))
        for line in lines[:len(chunk)]:
            results.append(_parse_espeak_ipa_line(line))
    return results
