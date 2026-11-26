"""Local-only personal word frequency, custom phrases, and forget-word layer.

Never syncs to any cloud. Stored strictly at the path configured in
`config/settings.json` (default: `data/user/user_lexicon.json`).
Supports O(1) incremental online learning and 90-day time decay.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

DECAY_TAU_DAYS = 90.0


class UserLexicon:
    """In-memory + atomic JSON personal lexicon and suppression list."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        # entries[pinyin_str][word] = [count, last_ts]
        self.entries: dict[str, dict[str, list[int]]] = {}
        self.suppressed: set[str] = set()
        self.dirty: bool = False

        # Fast runtime indices
        self.exact_map: dict[str, list[tuple[str, int]]] = {}
        self.prefix_set: set[str] = set()
        self.jianpin_map: dict[str, list[tuple[str, int]]] = {}
        self.word_max_count: dict[str, int] = {}
        self.word_last_ts: dict[str, int] = {}

        if self.path.exists():
            self.load()

    def load(self) -> None:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = data.get("entries", {})
        self.suppressed = set(data.get("suppressed", []))
        self.dirty = False
        self._rebuild_indices()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "entries": self.entries,
            "suppressed": sorted(self.suppressed),
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)
        self.dirty = False

    def flush_if_dirty(self) -> bool:
        if self.dirty:
            self.save()
            return True
        return False

    def _rebuild_indices(self) -> None:
        self.exact_map.clear()
        self.prefix_set.clear()
        self.jianpin_map.clear()
        self.word_max_count.clear()
        self.word_last_ts.clear()

        jp_tmp: dict[str, dict[str, int]] = defaultdict(dict)
        for py, wmap in self.entries.items():
            items: list[tuple[str, int]] = []
            syls = py.split(" ")
            for i in range(1, len(syls)):
                self.prefix_set.add(" ".join(syls[:i]))
            jp_key = " ".join(s[0] for s in syls if s)

            for word, meta in wmap.items():
                if word in self.suppressed:
                    continue
                cnt = int(meta[0]) if meta else 1
                ts = int(meta[1]) if len(meta) >= 2 else 0
                items.append((word, cnt))
                if cnt > self.word_max_count.get(word, 0):
                    self.word_max_count[word] = cnt
                if ts > self.word_last_ts.get(word, 0):
                    self.word_last_ts[word] = ts
                if 1 <= len(syls) <= 6:
                    prev = jp_tmp[jp_key].get(word, 0)
                    if cnt > prev:
                        jp_tmp[jp_key][word] = cnt
            if items:
                items.sort(key=lambda kv: (-kv[1], kv[0]))
                self.exact_map[py] = items

        for jp_key, wdict in jp_tmp.items():
            sorted_jp = sorted(wdict.items(), key=lambda kv: (-kv[1], kv[0]))[:16]
            self.jianpin_map[jp_key] = sorted_jp

    def record_commit(
        self,
        syllables: tuple[str, ...],
        word: str,
        count_delta: int = 1,
        timestamp: int | None = None,
        autosave: bool = True,
    ) -> None:
        """O(1) incremental online learning for committed word."""
        if not syllables or not word:
            return
        py = " ".join(syllables)
        ts = int(timestamp if timestamp is not None else time.time())
        self.suppressed.discard(word)

        bucket = self.entries.setdefault(py, {})
        if word in bucket:
            new_cnt = int(bucket[word][0]) + max(1, count_delta)
            new_ts = max(int(bucket[word][1]), ts)
            bucket[word][0] = new_cnt
            bucket[word][1] = new_ts
        else:
            new_cnt = max(1, count_delta)
            new_ts = ts
            bucket[word] = [new_cnt, new_ts]

        # Incremental index updates (O(1) relative to total lexicon size)
        for i in range(1, len(syllables)):
            self.prefix_set.add(" ".join(syllables[:i]))

        exact_list = [item for item in self.exact_map.get(py, ()) if item[0] != word]
        exact_list.append((word, new_cnt))
        exact_list.sort(key=lambda kv: (-kv[1], kv[0]))
        self.exact_map[py] = exact_list

        if new_cnt > self.word_max_count.get(word, 0):
            self.word_max_count[word] = new_cnt
        if new_ts > self.word_last_ts.get(word, 0):
            self.word_last_ts[word] = new_ts

        if 1 <= len(syllables) <= 6:
            jp_key = " ".join(s[0] for s in syllables if s)
            jp_list = [item for item in self.jianpin_map.get(jp_key, ()) if item[0] != word]
            jp_list.append((word, new_cnt))
            jp_list.sort(key=lambda kv: (-kv[1], kv[0]))
            self.jianpin_map[jp_key] = jp_list[:16]

        self.dirty = True
        if autosave:
            self.save()

    def bulk_merge(
        self,
        records: list[tuple[str, str, int, int]],
        autosave: bool = True,
    ) -> dict[str, int]:
        added = 0
        updated = 0
        for word, py, cnt, ts in records:
            if not word or not py or word in self.suppressed:
                continue
            bucket = self.entries.setdefault(py, {})
            if word in bucket:
                new_cnt = max(int(bucket[word][0]), int(cnt))
                new_ts = max(int(bucket[word][1]), int(ts))
                if new_cnt != bucket[word][0] or new_ts != bucket[word][1]:
                    bucket[word] = [new_cnt, new_ts]
                    updated += 1
            else:
                bucket[word] = [max(1, int(cnt)), int(ts)]
                added += 1
        self._rebuild_indices()
        self.dirty = True
        if autosave:
            self.save()
        return {"added": added, "updated": updated}

    def forget_word(self, word: str, suppress_in_system: bool = True, autosave: bool = True) -> dict[str, int | bool]:
        removed_keys = 0
        for py in list(self.entries.keys()):
            if word in self.entries[py]:
                del self.entries[py][word]
                removed_keys += 1
                if not self.entries[py]:
                    del self.entries[py]
        if suppress_in_system:
            self.suppressed.add(word)
        self._rebuild_indices()
        self.dirty = True
        if autosave:
            self.save()
        return {"removed_keys": removed_keys, "suppressed": word in self.suppressed}

    def unsuppress_word(self, word: str, autosave: bool = True) -> None:
        self.suppressed.discard(word)
        self._rebuild_indices()
        self.dirty = True
        if autosave:
            self.save()

    def export_tsv(self, out_path: str | Path) -> int:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open("w", encoding="utf-8") as f:
            f.write("# neural-ime personal lexicon export: word\\tpinyin\\tcount\\tlast_ts\n")
            for py in sorted(self.entries.keys()):
                for word, (cnt, ts) in sorted(self.entries[py].items()):
                    f.write(f"{word}\t{py}\t{cnt}\t{ts}\n")
                    count += 1
        return count

    def import_tsv(self, in_path: str | Path, autosave: bool = True) -> dict[str, int]:
        records: list[tuple[str, str, int, int]] = []
        with Path(in_path).open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                word = parts[0].strip()
                py = " ".join(parts[1].strip().split())
                cnt = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
                ts = int(parts[3]) if len(parts) >= 4 and parts[3].isdigit() else int(time.time())
                records.append((word, py, cnt, ts))
        return self.bulk_merge(records, autosave=autosave)

    def lookup_exact(self, syllables: tuple[str, ...]) -> list[str]:
        return [w for w, _ in self.exact_map.get(" ".join(syllables), ())]

    def has_prefix(self, syllables: tuple[str, ...]) -> bool:
        key = " ".join(syllables)
        return key in self.prefix_set or key in self.exact_map

    def lookup_jianpin(self, initials: tuple[str, ...]) -> list[str]:
        return [w for w, _ in self.jianpin_map.get(" ".join(initials), ())]

    def has_positive_word(self, word: str) -> bool:
        return word not in self.suppressed and self.word_max_count.get(word, 0) > 0

    def user_score_adjustment(
        self,
        word: str,
        is_jianpin: bool = False,
        is_full_input_match: bool = False,
        now_ts: float | None = None,
    ) -> float:
        if word in self.suppressed:
            return -10.0
        cnt = self.word_max_count.get(word, 0)
        if cnt <= 0:
            return 0.0
        last_ts = self.word_last_ts.get(word, 0)
        if last_ts > 0:
            now = now_ts if now_ts is not None else time.time()
            days_idle = max(0.0, (now - last_ts) / 86400.0)
            eff_cnt = cnt * math.exp(-days_idle / DECAY_TAU_DAYS)
        else:
            eff_cnt = float(cnt)

        if is_full_input_match and len(word) >= 3:
            return min(24.0, 10.0 * math.log1p(eff_cnt))
        if is_full_input_match and len(word) == 2 and not is_jianpin:
            return min(3.6, 0.85 * math.log1p(eff_cnt))
        if is_jianpin:
            return min(1.0, 0.24 * math.log1p(eff_cnt))
        return min(1.1, 0.25 * math.log1p(eff_cnt))

    def stats(self) -> dict[str, int]:
        total_entries = sum(len(v) for v in self.entries.values())
        return {
            "unique_pinyin_keys": len(self.entries),
            "total_entries": total_entries,
            "suppressed_count": len(self.suppressed),
        }
