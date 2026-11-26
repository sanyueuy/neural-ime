"""Full Pinyin (全拼) syllable lattice, Jianpin (简拼), and fuzzy Pinyin splitter."""

from __future__ import annotations

from dataclasses import dataclass

VALID_SYLLABLES: frozenset[str] = frozenset({
    "a", "ai", "an", "ang", "ao",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen",
    "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong",
    "cou", "cu", "cuan", "cui", "cun", "cuo",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu",
    "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "e", "ei", "en", "eng", "er",
    "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan",
    "guang", "gui", "gun", "guo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan",
    "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan",
    "kuang", "kui", "kun", "kuo",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin",
    "ling", "liu", "lo", "long", "lou", "lu", "luan", "lue", "lun", "luo", "lv", "lve",
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming",
    "miu", "mo", "mou", "mu",
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin",
    "ning", "niu", "nong", "nou", "nu", "nuan", "nue", "nun", "nuo", "nv", "nve",
    "o", "ou",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po",
    "pou", "pu",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei",
    "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song",
    "sou", "su", "suan", "sui", "sun", "suo",
    "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou",
    "tu", "tuan", "tui", "tun", "tuo",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe",
    "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun",
    "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
})

# Single-letter initials (consistent with 1-letter Jianpin table)
SINGLE_INITIALS: frozenset[str] = frozenset("bpmfdtnlgkhjqxrzcsyw")

FUZZY_PAIRS: tuple[tuple[str, str], ...] = (
    ("zh", "z"),
    ("ch", "c"),
    ("sh", "s"),
    ("n", "l"),
    ("ang", "an"),
    ("eng", "en"),
    ("ing", "in"),
    ("iang", "ian"),
    ("uang", "uan"),
)


def is_valid_syllable(syl: str) -> bool:
    return syl in VALID_SYLLABLES


@dataclass(frozen=True)
class LatticeEdge:
    start: int
    end: int
    token: str
    is_jianpin: bool = False


class PinyinSplitter:
    """Builds a pruned syllable/initial lattice over raw ASCII pinyin input."""

    def __init__(self, fuzzy: bool = False, allow_jianpin: bool = True) -> None:
        self.fuzzy = fuzzy
        self.allow_jianpin = allow_jianpin

    def expand_fuzzy(self, syl: str) -> list[str]:
        if not self.fuzzy:
            return [syl]
        out = [syl]
        for a, b in FUZZY_PAIRS:
            if syl.startswith(a):
                cand = b + syl[len(a):]
                if cand in VALID_SYLLABLES and cand not in out:
                    out.append(cand)
            elif syl.startswith(b):
                cand = a + syl[len(b):]
                if cand in VALID_SYLLABLES and cand not in out:
                    out.append(cand)
            if syl.endswith(a):
                cand = syl[: -len(a)] + b
                if cand in VALID_SYLLABLES and cand not in out:
                    out.append(cand)
            elif syl.endswith(b):
                cand = syl[: -len(b)] + a
                if cand in VALID_SYLLABLES and cand not in out:
                    out.append(cand)
        return out

    def build_lattice(self, raw: str) -> tuple[str, list[list[LatticeEdge]]]:
        """Return cleaned string and backward-reachable pruned edges[start]."""
        cleaned_chars: list[str] = []
        boundaries: set[int] = {0}
        for ch in raw.lower():
            if ch == "'":
                boundaries.add(len(cleaned_chars))
            elif "a" <= ch <= "z":
                cleaned_chars.append(ch)
        s = "".join(cleaned_chars)
        n = len(s)
        full_edges: list[list[LatticeEdge]] = [[] for _ in range(n)]

        for i in range(n):
            for j in range(i + 1, min(n, i + 6) + 1):
                if any(b in boundaries for b in range(i + 1, j)):
                    break
                sub = s[i:j]
                if sub in VALID_SYLLABLES:
                    full_edges[i].append(LatticeEdge(i, j, sub, is_jianpin=False))

        # Check if a complete Full-Pinyin parse exists from 0 to n
        reach_full = [False] * (n + 1)
        reach_full[n] = True
        for i in range(n - 1, -1, -1):
            for e in full_edges[i]:
                if reach_full[e.end]:
                    reach_full[i] = True
                    break

        if reach_full[0]:
            # Pure Full-Pinyin input: prune dead-end edges, no Jianpin noise needed
            pruned = [[e for e in full_edges[i] if reach_full[e.end]] for i in range(n)]
            return s, pruned

        # Fallback: enable 1-letter Jianpin edges alongside Full-Pinyin edges
        edges: list[list[LatticeEdge]] = [list(full_edges[i]) for i in range(n)]
        if self.allow_jianpin:
            for i in range(n):
                if s[i] in SINGLE_INITIALS:
                    edges[i].append(LatticeEdge(i, i + 1, s[i], is_jianpin=True))

        reach = [False] * (n + 1)
        reach[n] = True
        for i in range(n - 1, -1, -1):
            for e in edges[i]:
                if reach[e.end]:
                    reach[i] = True
                    break
        pruned = [[e for e in edges[i] if reach[e.end]] for i in range(n)]
        return s, pruned
