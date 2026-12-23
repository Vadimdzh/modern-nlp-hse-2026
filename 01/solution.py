"""Byte-level BPE-токенизатор из семинара + применение к Wikitext-2.

Функции и класс перенесены из ноутбука seminar_bpe_minigpt_student_final.ipynb без изменения логики
(ячейки 11, 20, 22, 30, 36, 37, 38). Применение к датасету — в main().

Запуск:  python solution.py [--vocab-size 8192] [--data-dir <папка с train.txt/test.txt>]
"""
import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict

import regex as re_mod


# ============================ код семинара ============================

VISIBLE = {" ": "␣", "\n": "⏎", "\t": "⇥", "\r": "␍"}

def show_bytes(b: bytes) -> str:
    s = b.decode("utf-8", errors="replace")
    return "".join(VISIBLE.get(ch, ch) for ch in s)

def show_ids(ids, vocab) -> str:
    return " | ".join(show_bytes(vocab[i]) for i in ids)

BYTE_VOCAB = {i: bytes([i]) for i in range(256)}


# https://github.com/karpathy/minbpe/blob/master/minbpe/base.py

def count_pairs(ids, counts=None):
    """Частоты соседних пар в одном документе; counts можно накапливать по многим документам."""
    counts = {} if counts is None else counts
    i = 0
    while i < len(ids)-1:
      pair = (ids[i], ids[i+1])
      if pair not in counts:
        counts[pair] = 0
      counts[pair] += 1
      i+=1
    return counts


def merge(ids, pair, new_id):
    """Заменить все вхождения pair на new_id: слева направо, без перекрытий."""
    out, i = [], 0
    while i < len(ids):
      if i+1 < len(ids) and (ids[i] == pair[0] and ids[i+1] == pair[1]):
        out.append(new_id)
        i += 2
      else:
        out.append(ids[i])
        i += 1
    return out


def select_pair(counts):
    """Самая частая пара; при равенстве — лексикографически меньшая пара ID."""
    return min(counts, key=lambda p: (-counts[p], p))

def train_bpe(chunks, vocab_size, min_frequency=1, log=None):
    """Медленное, но понятное обучение BPE.

    chunks: список документов, каждый — список ID (изначально байты 0..255).
    Возвращает merges {(a, b): new_id} в порядке обучения, vocab {id: bytes}, историю и итоговые фрагменты.
    """
    assert vocab_size >= 256, "vocab_size включает 256 базовых байтов"
    chunks = [list(c) for c in chunks]
    merges = {} # dict сохраняет порядок вставки = порядок рангов
    vocab = {i: bytes([i]) for i in range(256)}
    history = []
    for new_id in range(256, vocab_size):
        counts = {}
        for ids in chunks:
          count_pairs(ids, counts)

        if not counts:
          print("конец досрочный")
          break

        pair = select_pair(counts)

        if counts[pair] < min_frequency:
          break

        chunks = [merge(ids, pair, new_id) for ids in chunks]
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] +  vocab[pair[1]]

        history.append(dict(step=len(merges), pair=pair, freq=counts[pair], new_id=new_id))
        if log is not None:
            log(history[-1], chunks, vocab)
    return merges, vocab, history, chunks


# https://github.com/karpathy/minbpe/blob/master/minbpe/basic.py

def encode_chunk(ids, merges, vocab):
    """Применить выученные слияния к одному документу в порядке рангов."""
    ids = list(ids)
    while len(ids) >= 2:
      pairs = set(zip(ids,ids[1:]))
      pair = min(
          pairs,
          key=lambda p: merges.get(p, math.inf)
      )
      if pair not in merges:
        break
      ids = merge(ids, pair, merges[pair])
    return ids


def decode_ids(ids, vocab, errors="strict"):
    out = [vocab[id] for id in ids]
    return (b"".join(out)).decode("utf-8", errors=errors)


# Паттерн GPT-2 из minbpe: https://github.com/karpathy/minbpe/blob/master/minbpe/regex.py
SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def train_bpe_fast(chunks, vocab_size, min_frequency=1):
    assert vocab_size >= 256
    uniq = Counter(tuple(c) for c in chunks) # дедупликация фрагментов
    seqs = [list(w) for w in uniq]
    weights = list(uniq.values())
    counts = Counter() # частоты пар (с весами)
    where = defaultdict(set) # пара → фрагменты, где она (возможно) есть
    for wi, s in enumerate(seqs):
        for p in zip(s, s[1:]):
            counts[p] += weights[wi]
            where[p].add(wi)
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for new_id in range(256, vocab_size):
        if not counts:
            print(f"[стоп] пары закончились: {len(merges)} слияний, словарь {len(vocab)} < {vocab_size}")
            break
        pair = min(counts, key=lambda p: (-counts[p], p))  # то же правило, что select_pair
        if counts[pair] < min_frequency:
            print(f"[стоп] лучшая частота {counts[pair]} < min_frequency={min_frequency}")
            break
        for wi in where.pop(pair):
            s, w = seqs[wi], weights[wi]
            new = merge(s, pair, new_id)
            if new == s:
                continue                                 # устаревшая запись в индексе
            for p in zip(s, s[1:]):                      # убрать старые пары фрагмента
                counts[p] -= w
                if counts[p] == 0:
                    del counts[p]
            for p in zip(new, new[1:]):                  # добавить новые
                counts[p] += w
                where[p].add(wi)
            seqs[wi] = new
        assert pair not in counts
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab


class BPETokenizer:
    """Byte-level BPE: 256 базовых байтов, без нормализации, с (необязательным) предразбиением."""

    FORMAT = "byte-bpe-v1"

    def __init__(self, pattern=SPLIT_PATTERN):
        self.pattern = pattern                       # None = без предразбиения (фрагмент = документ)
        self._re = re_mod.compile(pattern) if pattern else None
        self.merges = {}                             # (a, b) -> new_id, порядок = ранг
        self.vocab = dict(BYTE_VOCAB)                # id -> bytes
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def split(self, text):
        if self._re is None:
            return [text] if text else []
        return self._re.findall(text)

    def train(self, docs, vocab_size, trainer="fast"):
        # фрагменты никогда не пересекают границы документов: разбиваем каждый документ отдельно
        chunks = [list(p.encode("utf-8")) for doc in docs for p in self.split(doc)]
        if trainer == "fast":
            self.merges, self.vocab = train_bpe_fast(chunks, vocab_size)
        else:
            self.merges, self.vocab = train_bpe(chunks, vocab_size)[:2]
        self._cache = {}
        return self

    def encode(self, text):
        ids = []
        for piece in self.split(text):               # то же разбиение, что при обучении
            if piece not in self._cache:
                self._cache[piece] = encode_chunk(
                    list(piece.encode("utf-8")),
                    self.merges,
                    self.vocab,
                )
            ids.extend(self._cache[piece])
        return ids

    def decode(self, ids, errors="strict"):
        return decode_ids(ids, self.vocab, errors=errors)

    # --- сохранение: точные байты, ID и порядок merges ---
    def to_dict(self):
        return {
            "format": self.FORMAT,
            "pattern": self.pattern,
            "tie_break": "max frequency, then lexicographically smallest (id_a, id_b)",
            "merges": [[a, b, i] for (a, b), i in self.merges.items()],    # список: порядок = ранг
            "vocab": {str(i): self.vocab[i].hex() for i in sorted(self.vocab)},
        }

    @classmethod
    def from_dict(cls, d):
        assert d["format"] == cls.FORMAT, d["format"]
        tok = cls(pattern=d["pattern"])
        for rank, (a, b, i) in enumerate(d["merges"]):
            assert i == 256 + rank, "ID новых токенов должны идти подряд с 256"
            tok.merges[(a, b)] = i
            tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
        stored = {int(k): bytes.fromhex(v) for k, v in d["vocab"].items()}
        assert stored == tok.vocab, "словарь не согласован с merges"
        return tok

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def fingerprint(self):
        """Короткий хэш правил токенизации: паттерн + merges по порядку."""
        s = json.dumps({"pattern": self.pattern, "merges": self.to_dict()["merges"]})
        return hashlib.sha256(s.encode()).hexdigest()[:16]


# ============================ Wikitext-2 ============================

ARTICLE_TITLE = re.compile(r"^ = [^=].* = $")   # заголовок статьи; подзаголовки — " = = ... = = "


def read_wikitext(path):
    """Читает сплит Wikitext-2. В версии с Kaggle весь файл обёрнут в кавычки — снимаем их."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.startswith('"') and text.rstrip("\n").endswith('"'):
        text = text[1:].rstrip("\n")[:-1]
    return text


def split_articles(text):
    """Документ = статья: режем по строкам-заголовкам верхнего уровня."""
    docs, cur = [], []
    for line in text.split("\n"):
        if ARTICLE_TITLE.match(line) and any(l.strip() for l in cur):
            docs.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        docs.append("\n".join(cur))
    return docs


def corpus_stats(tok, text):
    t0 = time.perf_counter()
    ids = tok.encode(text)
    dt = time.perf_counter() - t0
    n_bytes = len(text.encode("utf-8"))
    n_words = len(text.split())
    return dict(tokens=len(ids), bytes=n_bytes, words=n_words,
                bytes_per_token=n_bytes / len(ids), tokens_per_word=len(ids) / n_words,
                encode_sec=dt, ids=ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--data-dir", default=None, help="по умолчанию скачивается через kagglehub")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "wikitext2_bpe.json"))
    args = ap.parse_args()

    path = args.data_dir
    if path is None:
        import kagglehub
        path = kagglehub.dataset_download("vivekmettu/wikitext2-data")
    print("Path to dataset files:", path)

    train_text = read_wikitext(os.path.join(path, "train.txt"))
    test_text = read_wikitext(os.path.join(path, "test.txt"))
    train_docs, test_docs = split_articles(train_text), split_articles(test_text)
    print(f"статей: train={len(train_docs)}, test={len(test_docs)}; "
          f"байтов: train={len(train_text.encode()):,}, test={len(test_text.encode()):,}")

    tok = BPETokenizer(pattern=SPLIT_PATTERN)
    n_chunks = sum(len(tok.split(d)) for d in train_docs)
    n_uniq = len({p for d in train_docs for p in tok.split(d)})
    print(f"фрагментов после предразбиения: {n_chunks:,} (уникальных {n_uniq:,})")

    t0 = time.perf_counter()
    tok.train(train_docs, args.vocab_size)
    print(f"обучение: {time.perf_counter() - t0:.1f} с; "
          f"словарь {tok.vocab_size} токенов, {len(tok.merges)} слияний, fingerprint={tok.fingerprint()}")

    # кодирование и обратимость
    print(f"\n{'сплит':6} {'байтов':>11} {'слов':>10} {'токенов':>10} {'байт/токен':>11} {'токенов/слово':>14} {'encode, с':>10}")
    stats = {}
    for name, text in [("train", train_text), ("test", test_text)]:
        s = stats[name] = corpus_stats(tok, text)
        assert tok.decode(s["ids"]) == text, f"{name}: decode(encode(x)) != x"
        print(f"{name:6} {s['bytes']:>11,} {s['words']:>10,} {s['tokens']:>10,} "
              f"{s['bytes_per_token']:>11.2f} {s['tokens_per_word']:>14.3f} {s['encode_sec']:>10.1f}")
    print("decode(encode(text)) == text для train и test ✓")

    # сколько словаря реально используется на test, и сколько символов уходит в «сырые» байты
    test_counts = Counter(stats["test"]["ids"])
    byte_tokens = sum(c for i, c in test_counts.items() if i < 256)
    print(f"\ntest: использовано {len(test_counts)}/{tok.vocab_size} токенов; "
          f"токенов-байтов (id<256): {byte_tokens:,} ({byte_tokens / stats['test']['tokens']:.2%})")

    print("\nпервые 20 слияний:", [show_bytes(tok.vocab[i]) for i in range(256, 276)])
    print("последние 20 слияний:", [show_bytes(tok.vocab[i]) for i in range(tok.vocab_size - 20, tok.vocab_size)])
    longest = sorted(tok.vocab.values(), key=len, reverse=True)[:15]
    print("самые длинные токены:", [show_bytes(b) for b in longest])
    print("самые частые на test:", [(show_bytes(tok.vocab[i]), c) for i, c in test_counts.most_common(15)])

    paragraph = next(l for l in test_docs[0].split("\n") if len(l) > 200)
    for sample in [paragraph[:200],
                   " The <unk> @-@ based model scored 3 @,@ 000 points in 2013 – 14 .",
                   "Привет, мир! Hello 😺"]:
        ids = tok.encode(sample)
        assert tok.decode(ids) == sample
        print(f"\n{sample!r}\n  {len(ids)} токенов: {show_ids(ids, tok.vocab)}")

    # сохранение / загрузка
    tok.save(args.out)
    tok2 = BPETokenizer.load(args.out)
    assert tok2.fingerprint() == tok.fingerprint()
    assert tok2.encode(test_text) == stats["test"]["ids"]
    print(f"\nтокенизатор сохранён в {args.out}; после load кодирование test совпадает ✓")


if __name__ == "__main__":
    main()
