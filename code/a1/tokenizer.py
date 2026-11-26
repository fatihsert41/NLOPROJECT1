"""Turkish-aware tokenizer and normalizer (written from scratch, Part 3).

Design decisions (each one is explained in the report, section "Tokenizer"):

1. Turkish casing.  Python's str.lower() maps "I" -> "i" and "İ" -> "i̇"
   (i + combining dot), both wrong for Turkish.  We map "I" -> "ı" and
   "İ" -> "i" first, then lower-case the rest.
2. Apostrophes before suffixes ("Ankara'da", "[NAME]'in").  All apostrophe
   variants (’ ‘ ` ´) become "'".  By default the stem and the suffix are
   split into two tokens: "ankara" + "'da", so the stem is shared with other
   inflections and the suffix is still visible to the model.
3. Transcription marks.  [laughs], [unclear], [pause], [overlap], [image],
   [sticker], [voice message] and the anonymisation marks [NAME], [PLACE],
   [NUMBER] become single special tokens such as "<laughs>", so they never get
   split into "[", "laughs", "]".
4. Repeated letters.  A run of 3+ identical letters ("çoook", "yaaa") is
   collapsed to one letter and an "<elong>" token is emitted, because the
   lengthening itself carries emphasis.  Runs of two are kept ("saat", "işşiz"
   style doubles are legal in Turkish).
5. Emojis and emoticons are kept, each emoji as its own token; ":)" ":D"
   become "<smile>", ":(" becomes "<sad>".
6. "!" and "?" are kept (they carry sentiment / question force), repeated
   ones collapse to one.  "..." becomes "…".  Other punctuation is dropped.
7. Fillers ("ee", "ııı", "hmm", "ıhm") map to "<filler>" so the many
   spellings count as one type.
8. Numbers become "<num>", URLs "<url>".
9. Diacritics are kept by default: in Turkish they distinguish words
   ("sık" vs "sik", "ölü" vs "olu").  `fold_diacritics=True` maps
   ç ğ ı ö ş ü -> c g i o s u, useful for chat text typed without them; the
   report compares both.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MARKS = {
    "laughs": "<laughs>", "laugh": "<laughs>", "unclear": "<unclear>",
    "pause": "<pause>", "overlap": "<overlap>", "image": "<image>",
    "sticker": "<sticker>", "voice message": "<voice_message>",
    "name": "<name>", "place": "<place>", "number": "<number>",
}
FILLERS = {"e", "ee", "ı", "ıı", "ıh", "ıhm", "hm", "hmm", "eh", "ehm", "ım", "ımm", "a"}

_APOS = re.compile(r"[’‘`´ʼ′]")
_MARK = re.compile(r"\[([^\]]{1,20})\]")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMOTICON = [(re.compile(r"(?<!\w)[:;=]-?[)\]D]+"), " <smile> "),
             (re.compile(r"(?<!\w)[:;=]-?[(\[]+"), " <sad> "),
             (re.compile(r"(?<!\w)<3"), " <heart> ")]
_ELONG = re.compile(r"(\w)\1{2,}")
_NUM = re.compile(r"^\d+([.,:]\d+)*$")
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _is_emoji(ch: str) -> bool:
    cp = ord(ch)
    return (0x1F300 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF
            or 0x1F000 <= cp <= 0x1F2FF or 0x2B00 <= cp <= 0x2BFF)


def turkish_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


@dataclass(frozen=True)
class TokConfig:
    split_apostrophe: bool = True   # "ankara'da" -> "ankara" "'da"
    keep_suffix: bool = True        # keep the "'da" token (else drop it)
    elongation_token: bool = True   # emit "<elong>" for "çoook"
    fold_diacritics: bool = False   # ç->c, ı->i ... (off by default)
    fillers: bool = True            # map fillers to "<filler>"
    keep_marks: bool = True         # keep <laughs>, <name> ... tokens


DEFAULT = TokConfig()


def tokenize(text: str, cfg: TokConfig = DEFAULT) -> list[str]:
    if not text:
        return []
    text = unicodedata.normalize("NFC", text)
    text = _APOS.sub("'", text)
    text = _URL.sub(" <url> ", text)
    # Transcription / anonymisation marks -> placeholders that survive lowering.
    text = _MARK.sub(lambda m: f" \x00{MARKS.get(m.group(1).strip().lower(), '<mark>')}\x00 ", text)
    for pat, rep in _EMOTICON:
        text = pat.sub(rep, text)
    text = turkish_lower(text)
    if cfg.fold_diacritics:
        text = text.translate(_FOLD)

    # Emojis become separate tokens; skin-tone modifiers / ZWJ / VS16 are dropped.
    buf = []
    for ch in text:
        if ch in "‍️" or 0x1F3FB <= ord(ch) <= 0x1F3FF:
            continue
        buf.append(f" {ch} " if _is_emoji(ch) else ch)
    text = "".join(buf)

    text = re.sub(r"\.{2,}|…", " … ", text)
    text = re.sub(r"!+", " ! ", text)
    text = re.sub(r"\?+", " ? ", text)

    tokens: list[str] = []
    for raw in text.split():
        if raw.startswith("\x00") or (raw.startswith("<") and raw.endswith(">") and len(raw) > 2):
            tok = raw.strip("\x00")
            if cfg.keep_marks:
                tokens.append(tok)
            continue
        if "\x00" in raw:  # mark glued to a suffix, e.g. "[NAME]'in"
            for part in raw.split("\x00"):
                if part.startswith("<") and part.endswith(">"):
                    if cfg.keep_marks:
                        tokens.append(part)
                elif part:
                    tokens.extend(_word(part, cfg))
            continue
        tokens.extend(_word(raw, cfg))
    return tokens


def _word(raw: str, cfg: TokConfig) -> list[str]:
    if raw in ("!", "?", "…") or (len(raw) == 1 and _is_emoji(raw)):
        return [raw]
    raw = raw.rstrip("'")
    if raw.startswith("'"):  # suffix glued to a mark: "[NAME]'in" -> "'in"
        suffix = re.sub(r"[^\w]", "", raw)
        return ["'" + suffix] if suffix and cfg.keep_suffix else []
    if "'" in raw and cfg.split_apostrophe:
        stem, _, suffix = raw.partition("'")
        out = _word(stem, cfg) if stem else []
        suffix = re.sub(r"[^\w]", "", suffix)
        if suffix and cfg.keep_suffix:
            out.append("'" + suffix)
        return out
    core = re.sub(r"[^\w:.,]", "", raw).strip(":.,_")
    if _NUM.match(core):
        return ["<num>"]
    w = re.sub(r"[^\w]", "", raw).strip("_")
    if not w:
        return []
    out: list[str] = []
    if _ELONG.search(w):
        w = _ELONG.sub(r"\1", w)
        if cfg.elongation_token:
            out.append("<elong>")
    if cfg.fillers and w in FILLERS:
        return ["<filler>"]
    return [w] + out


if __name__ == "__main__":
    import sys
    for line in sys.argv[1:] or [
        "Kebaplar geldi sonunda! [laughs]",
        "İYİ AKŞAMLAR, ISPARTA'dan geliyoruz",
        "Çoook güzeeel olmuş yaaa 😍😍 :)",
        "Ee... bu biraz kuru olmuş sanki.",
        "Bence gayet iyi ya, [NAME]'in dediği gibi",
        "Saat 14:30'da [PLACE]'te buluşalım mı??",
    ]:
        print(f"{line!r}\n  -> {tokenize(line)}")
