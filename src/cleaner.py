# -*- coding: utf-8 -*-
"""数据清洗模块：在建库前规整、去重文本，提升检索与生成质量。"""
from __future__ import annotations

import math
import re

from .loader import Document
from .splitter import Chunk

_SPACE_RE = re.compile(r"[ \t]+")
_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """规整文本：统一换行、压缩空白、去掉无意义空行。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACE_RE.sub(" ", text)
    text = _NEWLINE_RE.sub("\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def clean_documents(documents: list[Document]) -> list[Document]:
    """对每篇文档文本做清洗，返回新的 Document 列表。"""
    cleaned: list[Document] = []
    for doc in documents:
        text = clean_text(doc.text)
        if text:
            cleaned.append(Document(text=text, source=doc.source, page=doc.page))
    return cleaned


def _char_bigrams(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 2:
        return {compact}
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def _deduplicate_naive(chunks: list[Chunk], threshold: float = 0.92) -> list[Chunk]:
    """原始全量两两比对实现（保留作等价性测试参照）。"""
    kept: list[Chunk] = []
    kept_sets: list[set[str]] = []
    for chunk in chunks:
        sig = _char_bigrams(chunk.text)
        if any(_jaccard(sig, other) >= threshold for other in kept_sets):
            continue
        kept.append(chunk)
        kept_sets.append(sig)
    return kept


def deduplicate_chunks(chunks: list[Chunk], threshold: float = 0.92) -> list[Chunk]:
    """去除近似重复的文本块（字符二元组 Jaccard 相似度），与朴素全量两两比对严格等价。

    精确候选过滤（只跳过数学上不可能达到 Jaccard >= threshold 的候选，输出与朴素逐项一致）：
    1) 长度比必要条件：J(A,B) >= t 蕴含 t*len(A) <= len(B) <= len(A)/t，候选先做长度区间过滤；
    2) 稀有度前缀倒排索引（单边前缀过滤鸽巢定理）：
       - 全局按 bigram 文档频率升序（稀有 bigram 在前）建立统一全序；
       - 若 |A| = na，|B| = nb 且长度比通过，则交集大小满足
         |A∩B| >= ceil(t/(1+t)*(na+nb)) =: O >= O_A（其中 O_A 用最小可行 |B| = floor(t*na) 计算）；
       - 将 A 的最稀有前 (na - O_A + 1) 个 bigram（记为前缀 P_A）插入倒排表。若 P_A 与 B 无交集，
         因 (na - O + 1) 长度的真前缀 ⊆ P_A，A∩B 只能全部落在 A 剩余最多 O-1 个元素的补集内，
         推出 |A∩B| <= O-1 与 |A∩B| >= O 矛盾。故每个 J(A,B)>=t 的 A 必然能通过 B 的某个 bigram 在倒排表中命中。
    """
    if threshold <= 0 or threshold > 1.0:
        raise ValueError("threshold 必须位于 (0, 1] 区间")
    if not chunks:
        return []

    all_sigs = [_char_bigrams(c.text) for c in chunks]
    df: dict[str, int] = {}
    for sig in all_sigs:
        for b in sig:
            df[b] = df.get(b, 0) + 1
    rarity_key = {b: (cnt, b) for b, cnt in df.items()}

    kept: list[Chunk] = []
    kept_sets: list[set[str]] = []
    postings: dict[str, list[int]] = {}

    for chunk, sig in zip(chunks, all_sigs):
        sig_len = len(sig)
        candidate_indices: set[int] = set()
        for token in sig:
            bucket = postings.get(token)
            if bucket:
                candidate_indices.update(bucket)

        duplicate = False
        for idx in sorted(candidate_indices):
            other = kept_sets[idx]
            other_len = len(other)
            if other_len < sig_len * threshold - 1e-9 or other_len > sig_len / threshold + 1e-9:
                continue
            if _jaccard(sig, other) >= threshold:
                duplicate = True
                break

        if duplicate:
            continue

        new_idx = len(kept)
        kept.append(chunk)
        kept_sets.append(sig)
        o_a = math.ceil(threshold / (1.0 + threshold) * (sig_len + int(sig_len * threshold)) - 1e-9)
        p_a_len = max(1, min(sig_len, sig_len - o_a + 1))
        for token in sorted(sig, key=rarity_key.__getitem__)[:p_a_len]:
            postings.setdefault(token, []).append(new_idx)

    return kept
