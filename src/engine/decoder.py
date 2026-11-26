"""Batched M5 GPU Pure-Neural Beam Search Decoder with Interactive Prefix Support.

Zero N-gram statistical model: ConstraintTrie (mmap) and UserLexicon only
enumerate valid Hanzi edges, while 100% of candidate scoring and whole-sentence
selection runs in batched GPU passes on M5 without per-candidate GPU syncs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .neural_lm import KVCache, MLXCharLM, PAD, UNK
from .pinyin import PinyinSplitter
from .trie import ConstraintTrie
from .user_dict import UserLexicon


@dataclass(frozen=True)
class DecodeCandidate:
    text: str
    score: float
    mean_logp: float
    syllables: tuple[str, ...] = ()


@dataclass(frozen=True)
class DecodeResult:
    candidates: list[DecodeCandidate]
    raw_pinyin: str
    cleaned_pinyin: str


@dataclass(frozen=True)
class InteractiveCandidate:
    text: str
    consumed: int
    syllables: tuple[str, ...]
    is_full: bool


@dataclass(frozen=True)
class InteractiveResult:
    candidates: list[InteractiveCandidate]
    raw_pinyin: str
    cleaned_pinyin: str
    display_pinyin: str


@dataclass
class _BeamState:
    pos: int
    text: str
    score: float
    logp_sum: float
    last_logp: np.ndarray  # [V] float32 on CPU unified memory
    kv: KVCache
    segments: int
    syllables: tuple[str, ...] = ()
    max_tier: int = 0


class NeuralPinyinDecoder:
    """M5 Batched Pure-Neural Pinyin Decoder (Full Pinyin, Jianpin, English-typo rescue)."""

    SINGLE_TIER_PRIOR = (0.0, -0.45, -1.25, -2.60)
    MULTI_TIER_PRIOR = (0.0, -0.55, -1.55, -2.85)

    def __init__(
        self,
        lm: MLXCharLM,
        trie: ConstraintTrie,
        splitter: PinyinSplitter | None = None,
        user_lexicon: UserLexicon | None = None,
        beam_size: int = 5,
        max_word_len: int = 6,
        segment_penalty: float = 0.42,
        jianpin_penalty: float = 0.45,
        extra_syllable_penalty: float = 2.25,
    ) -> None:
        self.lm = lm
        self.trie = trie
        self.splitter = splitter or PinyinSplitter(fuzzy=False, allow_jianpin=True)
        self.user_lexicon = user_lexicon
        self.beam_size = beam_size
        self.max_word_len = max_word_len
        self.segment_penalty = segment_penalty
        self.jianpin_penalty = jianpin_penalty
        self.extra_syllable_penalty = extra_syllable_penalty

    def _tier_prior(self, word: str, tier: int) -> float:
        if self.user_lexicon is not None and self.user_lexicon.has_positive_word(word):
            return 0.0
        idx = 3 if tier > 3 else (0 if tier < 0 else tier)
        return self.SINGLE_TIER_PRIOR[idx] if len(word) == 1 else self.MULTI_TIER_PRIOR[idx]

    def _gather_span_words(
        self,
        edges: list[list],
        start: int,
        n: int,
    ) -> list[tuple[int, str, bool, tuple[str, ...], int]]:
        """Collect (end_pos, word, is_jianpin, syllables, tier) from mmap ConstraintTrie + UserLexicon."""
        results: list[tuple[int, str, bool, tuple[str, ...], int]] = []
        seen: set[tuple[int, str]] = set()
        ul = self.user_lexicon

        def _add_words(end_pos: int, words_tiered: list[tuple[str, int]], is_jp: bool, syls: tuple[str, ...]) -> None:
            for w, tier in words_tiered:
                key = (end_pos, w)
                if key not in seen:
                    seen.add(key)
                    results.append((end_pos, w, is_jp, syls, tier))

        stack: list[tuple[int, tuple[str, ...], bool]] = [(start, (), False)]
        while stack:
            cur_pos, syls, any_jp = stack.pop()
            if syls:
                if not any_jp:
                    if ul is not None:
                        _add_words(cur_pos, [(w, 0) for w in ul.lookup_exact(syls)], False, syls)
                    _add_words(cur_pos, self.trie.lookup_exact_tiered(syls), False, syls)
                else:
                    if ul is not None:
                        _add_words(cur_pos, [(w, 0) for w in ul.lookup_jianpin(syls)], True, syls)
                    _add_words(cur_pos, self.trie.lookup_jianpin_tiered(syls), True, syls)

            if len(syls) >= self.max_word_len or cur_pos >= n:
                continue

            for edge in edges[cur_pos]:
                if not syls:
                    toks = [edge.token] if edge.is_jianpin else self.splitter.expand_fuzzy(edge.token)
                    for f_tok in toks:
                        stack.append((edge.end, (f_tok,), edge.is_jianpin))
                else:
                    if edge.is_jianpin != any_jp:
                        continue
                    toks = [edge.token] if edge.is_jianpin else self.splitter.expand_fuzzy(edge.token)
                    for f_tok in toks:
                        next_syls = syls + (f_tok,)
                        if not any_jp:
                            has_pref = self.trie.has_prefix(next_syls) or (
                                ul is not None and ul.has_prefix(next_syls)
                            )
                            if has_pref:
                                stack.append((edge.end, next_syls, False))
                        else:
                            if len(next_syls) <= 6:
                                stack.append((edge.end, next_syls, True))

        return results

    def _run_beam(
        self,
        cleaned: str,
        edges: list[list],
        left_context: str,
        top_k: int,
    ) -> tuple[list[_BeamState], list[tuple[float, int, str, tuple[str, ...], int, int]], list[int], np.ndarray]:
        """Run batched GPU beam search; also returns scored pos==0 prefix edges."""
        n = len(cleaned)
        min_syls = [10**6] * (n + 1)
        min_syls[n] = 0
        for i in range(n - 1, -1, -1):
            for e in edges[i]:
                if 1 + min_syls[e.end] < min_syls[i]:
                    min_syls[i] = 1 + min_syls[e.end]

        init_logp, init_kv = self.lm.encode_prefix(left_context)
        beams_by_pos: dict[int, list[_BeamState]] = {
            0: [
                _BeamState(
                    pos=0,
                    text="",
                    score=0.0,
                    logp_sum=0.0,
                    last_logp=init_logp,
                    kv=init_kv,
                    segments=0,
                    syllables=(),
                )
            ]
        }
        pos0_scored: list[tuple[float, int, str, tuple[str, ...], int, int]] = []
        ul = self.user_lexicon

        for pos in range(n):
            active_beams = beams_by_pos.get(pos)
            if not active_beams:
                continue
            active_beams.sort(key=lambda b: b.score, reverse=True)
            active_beams = active_beams[: self.beam_size]

            span_words = self._gather_span_words(edges, pos, n)
            if not span_words:
                continue

            groups: dict[int, list[_BeamState]] = defaultdict(list)
            for b in active_beams:
                groups[b.kv.seq_len].append(b)

            pending_next: dict[int, list[tuple]] = defaultdict(list)

            for ctx_len, group_beams in groups.items():
                batch_items: list[tuple[_BeamState, int, str, bool, tuple[str, ...], int, int, list[int], float]] = []
                for beam in group_beams:
                    exact_end = [x for x in span_words if x[0] == n and pos == 0]
                    other_multi = [x for x in span_words if len(x[1]) > 1 and not (x[0] == n and pos == 0)]
                    other_single = [x for x in span_words if len(x[1]) == 1 and not (x[0] == n and pos == 0)]

                    def rank_key(item: tuple[int, str, bool, tuple[str, ...], int]) -> float:
                        end_p, w, is_jp, w_syls, tier = item
                        c0 = self.lm.char_to_id.get(w[0], UNK)
                        lp0 = float(beam.last_logp[c0])
                        is_full = (pos == 0 and end_p == n)
                        u_adj = ul.user_score_adjustment(w, is_jianpin=is_jp, is_full_input_match=is_full) if ul is not None else 0.0
                        excess = max(0, len(w_syls) + min_syls[end_p] - min_syls[pos])
                        return (
                            lp0
                            + u_adj
                            + self._tier_prior(w, tier)
                            - self.extra_syllable_penalty * excess
                            - (self.jianpin_penalty if is_jp else 0.0)
                            + 0.15 * (end_p - pos)
                        )

                    if exact_end:
                        exact_end.sort(key=rank_key, reverse=True)
                        selected = exact_end[:28]
                        if pos == 0 and other_single:
                            other_single.sort(key=rank_key, reverse=True)
                            selected.extend(other_single[:8])
                        if len(selected) < 44 and other_multi:
                            other_multi.sort(key=rank_key, reverse=True)
                            selected.extend(other_multi[: 44 - len(selected)])
                    else:
                        other_multi.sort(key=rank_key, reverse=True)
                        other_single.sort(key=rank_key, reverse=True)
                        selected = other_multi[:10] + other_single[:6]

                    for end_pos, word, is_jp, w_syls, tier in selected:
                        cids = [self.lm.char_to_id.get(ch, UNK) for ch in word]
                        lp0 = float(beam.last_logp[cids[0]])
                        excess = max(0, len(w_syls) + min_syls[end_pos] - min_syls[pos])
                        batch_items.append((beam, end_pos, word, is_jp, w_syls, tier, excess, cids, lp0))

                if not batch_items:
                    continue

                m = len(batch_items)
                l_max = max(len(item[7]) for item in batch_items)
                tok_mat = [[PAD] * l_max for _ in range(m)]
                for idx, item in enumerate(batch_items):
                    cids = item[7]
                    tok_mat[idx][: len(cids)] = cids

                stacked_kv = KVCache.stack([item[0].kv for item in batch_items])
                arr = mx.array(tok_mat, dtype=mx.int32)
                logits, next_kvs = self.lm.forward_logits_and_cache(arr, cache=stacked_kv)
                logps = nn.log_softmax(logits.astype(mx.float32), axis=-1)
                mx.eval(logps, *[t for pair in next_kvs.layers for t in pair])
                logps_np = np.array(logps, copy=False)

                for idx, (beam, end_pos, word, is_jp, w_syls, tier, excess, cids, lp0) in enumerate(batch_items):
                    w_len = len(cids)
                    total_lp = lp0
                    for t_idx in range(1, w_len):
                        total_lp += float(logps_np[idx, t_idx - 1, cids[t_idx]])

                    is_full = (pos == 0 and end_pos == n)
                    u_adj = ul.user_score_adjustment(word, is_jianpin=is_jp, is_full_input_match=is_full) if ul is not None else 0.0
                    new_score = (
                        beam.score
                        + total_lp
                        + u_adj
                        + self._tier_prior(word, tier)
                        - self.extra_syllable_penalty * excess
                        - self.segment_penalty
                        - (self.jianpin_penalty if is_jp else 0.0)
                    )
                    if pos == 0 and end_pos < n:
                        pos0_scored.append((new_score + 0.15 * end_pos, end_pos, word, w_syls, tier, excess))

                    pending_next[end_pos].append((
                        new_score,
                        beam.logp_sum + total_lp,
                        beam.text + word,
                        beam.segments + 1,
                        beam.syllables + w_syls,
                        max(beam.max_tier, tier),
                        idx,
                        w_len,
                        ctx_len,
                        next_kvs,
                        logps_np,
                        beam,
                    ))

            for end_pos, cands in pending_next.items():
                keep_k = max(top_k, self.beam_size) if end_pos == n else self.beam_size
                cands.sort(key=lambda x: x[0], reverse=True)
                seen_texts: set[str] = set()
                for item in cands:
                    new_score, lp_sum, txt, segs, syls, m_tier, idx, w_len, ctx_len, nkvs, lnp, parent_beam = item
                    if txt in seen_texts:
                        continue
                    seen_texts.add(txt)
                    if end_pos == n:
                        sliced_kv = parent_beam.kv
                        next_lp = parent_beam.last_logp
                    else:
                        t_end = ctx_len + w_len
                        sliced_kv = KVCache(
                            layers=[
                                (k[idx : idx + 1, :, :t_end, :], v[idx : idx + 1, :, :t_end, :])
                                for k, v in nkvs.layers
                            ]
                        )
                        next_lp = lnp[idx, w_len - 1]
                    beams_by_pos.setdefault(end_pos, []).append(
                        _BeamState(
                            pos=end_pos,
                            text=txt,
                            score=new_score,
                            logp_sum=lp_sum,
                            last_logp=next_lp,
                            kv=sliced_kv,
                            segments=segs,
                            syllables=syls,
                            max_tier=m_tier,
                        )
                    )
                    if len(seen_texts) >= keep_k:
                        break

        final_beams = beams_by_pos.get(n, [])
        best_by_text: dict[str, _BeamState] = {}
        for b in final_beams:
            prev = best_by_text.get(b.text)
            if prev is None or b.score > prev.score:
                best_by_text[b.text] = b
        ranked = sorted(best_by_text.values(), key=lambda b: b.score, reverse=True)[:top_k]
        return ranked, pos0_scored, min_syls, init_logp

    def decode(self, raw_pinyin: str, left_context: str = "", top_k: int = 5) -> DecodeResult:
        cleaned, edges = self.splitter.build_lattice(raw_pinyin)
        if not cleaned:
            return DecodeResult(candidates=[], raw_pinyin=raw_pinyin, cleaned_pinyin="")

        ranked, _, _, _ = self._run_beam(cleaned, edges, left_context, top_k=top_k)
        cands = [
            DecodeCandidate(
                text=b.text,
                score=round(b.score, 4),
                mean_logp=round(b.logp_sum / max(1, len(b.text)), 4),
                syllables=b.syllables,
            )
            for b in ranked
        ]
        return DecodeResult(candidates=cands, raw_pinyin=raw_pinyin, cleaned_pinyin=cleaned)

    def decode_interactive(
        self,
        raw_pinyin: str,
        left_context: str = "",
        max_full: int = 12,
        max_prefix: int = 30,
    ) -> InteractiveResult:
        """Interactive IME decode: returns full-buffer candidates + leading prefix candidates."""
        cleaned, edges = self.splitter.build_lattice(raw_pinyin)
        n = len(cleaned)
        if n == 0:
            return InteractiveResult(
                candidates=[],
                raw_pinyin=raw_pinyin,
                cleaned_pinyin="",
                display_pinyin="",
            )

        ranked, pos0_scored, min_syls, init_logp = self._run_beam(cleaned, edges, left_context, top_k=max_full)
        display_pinyin = "'".join(ranked[0].syllables) if ranked and ranked[0].syllables else cleaned

        out: list[InteractiveCandidate] = []
        seen: set[str] = set()
        ul = self.user_lexicon

        # Case 1: Single-syllable input (e.g. "you", "shi", "yi", "de", "y") -> full multi-page list
        if min_syls[0] <= 1:
            beam_scores = {b.text: b.score for b in ranked}
            full_items = [x for x in self._gather_span_words(edges, 0, n) if x[0] == n]
            scored_single: list[tuple[float, str, tuple[str, ...]]] = []
            for end_pos, w, is_jp, w_syls, tier in full_items:
                if w in beam_scores:
                    sc = beam_scores[w]
                elif len(w) == 1:
                    c0 = self.lm.char_to_id.get(w, UNK)
                    u_adj = ul.user_score_adjustment(w, is_jianpin=is_jp, is_full_input_match=True) if ul is not None else 0.0
                    sc = (
                        float(init_logp[c0])
                        + u_adj
                        + self._tier_prior(w, tier)
                        - self.segment_penalty
                        - (self.jianpin_penalty if is_jp else 0.0)
                    )
                else:
                    continue
                scored_single.append((sc, w, w_syls))
            scored_single.sort(key=lambda x: x[0], reverse=True)
            for _, w, w_syls in scored_single:
                if w not in seen:
                    seen.add(w)
                    out.append(
                        InteractiveCandidate(
                            text=w,
                            consumed=n,
                            syllables=w_syls,
                            is_full=True,
                        )
                    )
                    if len(out) >= 45:
                        break
            return InteractiveResult(
                candidates=out,
                raw_pinyin=raw_pinyin,
                cleaned_pinyin=cleaned,
                display_pinyin=display_pinyin,
            )

        # Case 2: Multi-syllable input (min_syls[0] >= 2)
        top_score = ranked[0].score if ranked else 0.0
        for i, b in enumerate(ranked):
            if i > 0:
                is_user = ul is not None and ul.has_positive_word(b.text)
                if not is_user:
                    if b.segments == 1 and b.max_tier <= 1:
                        if b.score < top_score - 6.8:
                            continue
                    elif b.segments == 1:
                        if b.score < top_score - 2.6:
                            continue
                    else:
                        mean_lp = b.logp_sum / max(1, len(b.text))
                        if b.score < top_score - 3.6 or mean_lp < -4.8:
                            continue
            if b.text not in seen:
                seen.add(b.text)
                out.append(
                    InteractiveCandidate(
                        text=b.text,
                        consumed=n,
                        syllables=b.syllables,
                        is_full=True,
                    )
                )

        # Backfill non-oversplit multi-char prefixes + all non-oversplit leading single chars for paging
        added = 0
        if pos0_scored:
            clean_multi = [
                item
                for item in pos0_scored
                if len(item[2]) > 1
                and item[5] == 0
                and (item[4] <= 2 or (ul is not None and ul.has_positive_word(item[2])))
            ]
            clean_multi.sort(key=lambda x: x[0], reverse=True)
            for _, end_pos, w, w_syls, _, _ in clean_multi:
                if w not in seen:
                    seen.add(w)
                    out.append(
                        InteractiveCandidate(
                            text=w,
                            consumed=end_pos,
                            syllables=w_syls,
                            is_full=False,
                        )
                    )
                    added += 1
                    if added >= max_prefix:
                        break

        if added < max_prefix:
            pos0_single_scores = {
                item[2]: item[0]
                for item in pos0_scored
                if len(item[2]) == 1 and item[5] == 0
            }
            leading_singles: list[tuple[float, int, str, tuple[str, ...]]] = []
            for end_pos, w, is_jp, w_syls, tier in self._gather_span_words(edges, 0, n):
                if len(w) != 1 or end_pos >= n:
                    continue
                excess = max(0, len(w_syls) + min_syls[end_pos] - min_syls[0])
                if excess != 0:
                    continue
                if w in pos0_single_scores:
                    sc = pos0_single_scores[w]
                else:
                    c0 = self.lm.char_to_id.get(w, UNK)
                    u_adj = ul.user_score_adjustment(w, is_jianpin=is_jp, is_full_input_match=False) if ul is not None else 0.0
                    sc = (
                        float(init_logp[c0])
                        + u_adj
                        + self._tier_prior(w, tier)
                        - (self.jianpin_penalty if is_jp else 0.0)
                    )
                leading_singles.append((sc, end_pos, w, w_syls))
            leading_singles.sort(key=lambda x: x[0], reverse=True)
            for _, end_pos, w, w_syls in leading_singles:
                if w not in seen:
                    seen.add(w)
                    out.append(
                        InteractiveCandidate(
                            text=w,
                            consumed=end_pos,
                            syllables=w_syls,
                            is_full=False,
                        )
                    )
                    added += 1
                    if added >= max_prefix:
                        break

        return InteractiveResult(
            candidates=out,
            raw_pinyin=raw_pinyin,
            cleaned_pinyin=cleaned,
            display_pinyin=display_pinyin,
        )

    def rescue_english_typo(self, raw_ascii: str, left_context: str = "", top_k: int = 3) -> DecodeResult:
        return self.decode(raw_ascii, left_context=left_context, top_k=top_k)
