"""S-WER, P-WER and T-WER for Hindi-English code-switched text.

* S-WER  strict: Unicode NFC, lowercase, whitespace split. Punctuation counts.
* P-WER  punctuation-insensitive: spelled-out symbols ("dot", "slash", ...) and written symbols are
         treated alike, then all punctuation (incl. the danda "।") is removed.
* T-WER  transliteration-insensitive: as P-WER, but a Devanagari word and a Latin word are equal when
         their phonetic keys match ("ट्यूटोरियल" == "tutorial"). Same-script words must match exactly.

The edit distance is implemented here, so empty hypotheses are allowed (they count as deletions).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")


class CodeMixWER:
    SPOKEN_SYMBOLS = {"greater": ">", "lesser": "<", "dot": ".", "comma": ",", "slash": "/"}

    def __init__(self):
        from indic_transliteration import sanscript

        self._sanscript = sanscript

    # ---------------- normalisation ----------------
    @staticmethod
    def strict_norm(t: str) -> List[str]:
        return unicodedata.normalize("NFC", t or "").lower().split()

    def punct_norm(self, t: str) -> List[str]:
        t = " ".join(self.SPOKEN_SYMBOLS.get(w, w) for w in self.strict_norm(t))
        # P* = punctuation, S* = symbols. Devanagari matras / virama are M* and are kept.
        t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)
        return t.split()

    # ---------------- phonetic key (cross-script comparison only) ----------------
    def _romanize(self, w: str) -> str:
        w = w.replace("ॉ", "ो").replace("ऑ", "ओ")   # ॉ→ो, ऑ→ओ (missing in ITRANS)
        w = w.replace("़", "")                                     # nukta: फ़→फ, ज़→ज
        r = self._sanscript.transliterate(w, self._sanscript.DEVANAGARI, self._sanscript.ITRANS)
        if len(r) > 1 and r.endswith("a") and r[-2] not in "aeiouAEIOU":
            r = r[:-1]                                                  # schwa deletion
        return r

    def phonetic_key(self, w: str) -> str:
        latin = not DEVANAGARI_RE.search(w)
        if not latin:
            w = self._romanize(w)
        w = w.lower()
        if latin:
            w = w.replace("tion", "shan")
            if len(w) > 3 and w.endswith("e"):
                w = w[:-1]                                              # silent final e: file, type
        w = re.sub(r"[^a-z]", "", w)
        for a, b in (("ph", "f"), ("sh", "s"), ("ch", "c"), ("x", "ks"), ("q", "k"), ("c", "k"),
                     ("z", "j"), ("w", "v")):
            w = w.replace(a, b)
        w = re.sub(r"([^aeiou])h", r"\1", w)                            # aspiration: kh→k, th→t
        w = re.sub(r"m(?=[^aeioupbm])", "n", w)                         # anusvara before t/d/g → n
        if not w:
            return ""
        head, body = w[0], w[1:].replace("y", "")
        tail = body[-1] if body and body[-1] in "aeiou" else ""
        key = head + re.sub(r"[aeiou]", "", body) + tail
        return re.sub(r"(.)\1+", r"\1", key)

    # ---------------- edit distance ----------------
    @staticmethod
    def edits(ref, hyp, eq=None):
        """(substitutions, deletions, insertions) for two token lists."""
        eq = eq or (lambda a, b: a == b)
        n, m = len(ref), len(hyp)
        prev = [(j, 0, 0, j) for j in range(m + 1)]             # (cost, S, D, I)
        for i in range(1, n + 1):
            cur = [(i, 0, i, 0)] + [None] * m
            for j in range(1, m + 1):
                if eq(ref[i - 1], hyp[j - 1]):
                    cur[j] = prev[j - 1]
                    continue
                s, de, ins = prev[j - 1], prev[j], cur[j - 1]
                best = min(s[0], de[0], ins[0])
                if best == s[0]:
                    cur[j] = (s[0] + 1, s[1] + 1, s[2], s[3])
                elif best == de[0]:
                    cur[j] = (de[0] + 1, de[1], de[2] + 1, de[3])
                else:
                    cur[j] = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
            prev = cur
        return prev[m][1:]

    def corpus(self, refs, hyps, kind: str = "P") -> Dict:
        norm, eq = {"S": (self.strict_norm, None), "P": (self.punct_norm, None),
                    "T": (self._t_tokens, self._t_eq)}[kind]
        S = D = I = N = 0
        for r, h in zip(refs, hyps):
            r, h = norm(r), norm(h or "")
            s, de, i = self.edits(r, h, eq)
            S, D, I, N = S + s, D + de, I + i, N + len(r)
        return dict(wer=round(100 * (S + D + I) / max(N, 1), 2), S=S, D=D, I=I, N=N)

    def _t_tokens(self, t):
        return [(w, bool(DEVANAGARI_RE.search(w)), self.phonetic_key(w)) for w in self.punct_norm(t)]

    @staticmethod
    def _t_eq(a, b):
        return a[0] == b[0] or (a[1] != b[1] and a[2] != "" and a[2] == b[2])

    def compute_all(self, refs: List[str], hyps: List[str]) -> Dict:
        if len(refs) != len(hyps):
            raise ValueError("refs and hyps differ in length")
        s, p, t = (self.corpus(refs, hyps, k) for k in "SPT")
        return {"S-WER": s["wer"], "P-WER": p["wer"], "T-WER": t["wer"], "n_utts": len(refs),
                "n_ref_words": s["N"], "S/D/I (P-WER)": [p["S"], p["D"], p["I"]],
                "empty_hyps": sum(1 for h in hyps if not (h or "").strip())}
