# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#     "anyseg==0.6.0.dev7",
#     "esmorph==0.8.0.dev6",
#     "numpy==2.5.5",
#     "torch==2.15.0",
# ]
#
# [[tool.uv.index]]
# name = "testpypi"
# url = "https://test.pypi.org/simple/"
# explicit = true
#
# [tool.uv.sources]
# anyseg = { index = "testpypi" }
# esmorph = { index = "testpypi" }
# ///
"""
Training of the esSyntax model: the head and the relation of every word by the words with esMorph tags

Description:
    Takes the training and development parts of UD_Spanish-AnCora and UD_Spanish-GSD from the
    directory of `scripts/export_ud.py`, gives the words the lemma, the part of speech and the
    features of esMorph in context (the parser gets the same tags from the user) and trains the
    model on the training parts of both. The tags are given to the gold words: the tokens of a treebank with
    its sentences and the words of its multiword tokens make an anySeg document, which esMorph
    annotates keeping the given words; a token that esMorph splits otherwise than the treebank
    (`m.36`, `Al`) gets the first analysis of each of its gold words. Training makes the parser
    robust to tagging errors: for an ambiguous word of train the first analysis with other tags
    is taken with the probability `NOISE`, and a pair of features of a word drops out with the
    probability `FEAT_DROPOUT`. The noise is not for a gap between the tags of train and dev:
    esMorph tags AnCora and GSD train almost as accurately as dev. Train gets copies of its
    sentences with accents written without them, as users often write (`ACCENTS`), tagged by
    esMorph as they are, and copies with a vocative at the start or at the end (`VOCATIVES`):
    the treebanks have almost none. The model: the input of a word is its form (the 20 thousand
    most frequent, lowercase), its lemma (the 10 thousand most frequent, lowercase; it drops out as
    the form does, and a word without a lemma gets the unknown row), its endings of length 1-4
    with a word-start mark, the UPOS, the sum of the embeddings of its first 12 pairs of
    features and the embedding of the treebank of its sentence, so the annotation conventions of AnCora and
    GSD do not mix; a BiLSTM of two layers of 128; the head is a biaffine score and the Chu - Liu
    - Edmonds tree with one root, the relation is a linear score of the pair "dependent - head";
    as in the core, `root` is the relation of the word whose head is the root and only of it. In
    training a dev part is parsed with the marker of its treebank: the training point is chosen
    by LAS on AnCora dev, GSD dev is a control, and the log shows both. The written model parses
    every text as AnCora: the marker of AnCora (`MARKER`) goes into the bias of the first BiLSTM
    layer, and the format of the core has no marker. Then the weights are quantized to int8 by
    rows and written in the format of the core (`--output`; the entry `sources` describes the
    sources and `dev_las`, the LAS of the written model on every dev part, as the core parses
    it); `--check` gets the parse of the first sentences of AnCora dev by the written model in
    PyTorch, the reference of the test of the crate that checks the forward pass in Rust. The
    versions of the packages are pinned in train.py.lock. On MPS and GPU training is
    non-deterministic: a rerun gives close but not the same weights

Example:
    uv run --python 3.13 scripts/train.py target/ud --output data/es-syntax.bin --check data/check.conllu
"""

import argparse
import json
import platform
import random
import struct
import time
import zlib
from collections import Counter
from collections.abc import Iterator
from importlib import metadata
from itertools import islice
from pathlib import Path

import anyseg
import esmorph
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

TRAIN = {"AnCora": "es_ancora-ud-train.conllu", "GSD": "es_gsd-ud-train.conllu"}
DEV = {"AnCora": "es_ancora-ud-dev.conllu", "GSD": "es_gsd-ud-dev.conllu"}
# Dev parts by which the training point is chosen
SELECT = ("AnCora",)
# Treebank whose marker the written model parses every text with
MARKER = "AnCora"
TREEBANK_DIM = 16
# Sentences of AnCora dev in the check file of the core; GSD (CC BY-SA 4.0) is not distributed
CHECK = 200
# Tag noise of train by treebank; UPOS and features of esMorph 0.8 are right for 94.5 % of the
# words of AnCora train and 94.4 % of dev, 89.9 % of GSD train and 89.5 % of dev
NOISE = {"ancora": 0.05, "gsd": 0.05}
# Probability that a pair of features of a word drops out in training
FEAT_DROPOUT = 0.1
# Probability of a copy without accents of a train sentence with them
ACCENTS = 0.15
UNACCENTED = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU")
# Probability of a copy of a train sentence with a vocative from `NAMES`
VOCATIVES = 0.02
NAMES = (
    "María", "Juan", "Ana", "Carlos", "Pedro", "Lucía", "Pablo", "Laura", "José", "Marta",
    "Luis", "Elena", "mamá", "papá", "señor", "señora", "amigo", "chicos", "doctor",
    "profesora",
)  # fmt: skip
CONFIG = {
    "hidden": 128,
    "layers": 2,
    "word_dim": 64,
    "lemma_dim": 64,
    "suffix_dim": 16,
    "tag_dim": 50,
    "arc_dim": 128,
    "rel_dim": 64,
    "max_feats": 12,
}
WORDS = 20000
LEMMAS = 10000
DROPOUT = 0.33
WORD_DROPOUT = 0.25
PAD, UNKNOWN = 0, 1
# Characters of the form that the core reads as esMorph does (`normalize` of the core)
INVISIBLE = frozenset(
    "\u00ad\u034f\ufeff"
    + "".join(map(chr, [*range(0x200B, 0x2010), *range(0x202A, 0x202F), *range(0x2060, 0x2065)]))
    + "".join(map(chr, range(0x2066, 0x206A)))
)
HYPHENS = frozenset("\u2010\u2011")
LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
MARKS = {
    "\u0301": {**dict(zip("aeiouAEIOU", "áéíóúÁÉÍÓÚ", strict=True)), "\u0131": "í"},
    "\u0303": {"n": "ñ", "N": "Ñ"},
    "\u0308": {"u": "ü", "U": "Ü"},
}
MAGIC = b"ESSYNTAX"
FORMAT = 2

# Token of a sentence: form, whether a space follows it, rows of its words (10 columns each)
Token = tuple[str, bool, list[list[str]]]
# Sentence: forms, UPOS, features, heads, relations, treebank, lemmas (None - no lemma)
Sentence = tuple[list[str], list[str], list[str], list[int], list[str], str, list[str | None]]


def read(path: Path) -> Iterator[list[Token]]:
    """
    Tokens of the sentences of a CoNLL-U file with their words; empty nodes are left out

    Arguments:
        path (Path): CoNLL-U file

    Returns:
        Iterator[list[Token]]: Tokens of a sentence
    """
    tokens: list[Token] = []
    # Last word of the current multiword token
    last = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.rstrip("\n")
            if not line:
                if tokens:
                    yield tokens
                tokens, last = [], 0
            elif not line.startswith("#"):
                cols = line.split("\t")
                space = "SpaceAfter=No" not in cols[9]
                if "-" in cols[0]:
                    last = int(cols[0].split("-")[1])
                    tokens.append((cols[1], space, []))
                elif cols[0].isdigit() and int(cols[0]) <= last:
                    tokens[-1][2].append(cols)
                elif cols[0].isdigit():
                    tokens.append((cols[1], space, [cols]))
    if tokens:
        yield tokens


def document(sentences: list[list[Token]]) -> anyseg.Document:
    """
    anySeg document of the gold tokens: a sentence is a paragraph, the words of a multiword token are
    those of the treebank

    Arguments:
        sentences (list[list[Token]]): Tokens of the sentences

    Returns:
        anyseg.Document: Document with the tokens, sentences and words of the treebank
    """
    chunks: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    sentence_starts: list[int] = []
    words: dict[int, list[str]] = {}
    at = 0
    for tokens in sentences:
        sentence_starts.append(len(starts))
        for k, (form, space, rows) in enumerate(tokens):
            # The byte order mark is a space for anySeg (GSD train starts with it)
            text = form.replace("﻿", "")
            if len(rows) > 1:
                words[len(starts)] = [row[1] for row in rows]
            starts.append(at)
            chunks.append(text)
            at += len(text)
            ends.append(at)
            if space and k + 1 < len(tokens):
                chunks.append(" ")
                at += 1
        chunks.append("\n\n")
        at += 2
    return anyseg.Document.from_tokens(
        "".join(chunks), starts, ends, sentence_starts=sentence_starts, words=words
    )


def feats_text(feats: dict[str, str]) -> str:
    """
    Features in the CoNLL-U notation, ordered without regard to case, as in UD

    Arguments:
        feats (dict[str, str]): Features of an analysis

    Returns:
        str: Notation `A=B|C=D` or `_`
    """
    pairs = sorted(feats.items(), key=lambda pair: pair[0].lower())
    return "|".join(f"{name}={value}" for name, value in pairs) or "_"


# Tags of a word: UPOS, features, lemma
Tags = tuple[str, str, str | None]


def tag(analyzer: esmorph.Analyzer, sentences: list[list[Token]]) -> list[list[Tags]]:
    """
    Part of speech, features and lemma of esMorph in context for the gold words of the sentences

    Arguments:
        analyzer (esmorph.Analyzer): Morphological analyzer
        sentences (list[list[Token]]): Tokens of the sentences

    Returns:
        list[list[Tags]]: UPOS, features and lemma of every word of every sentence
    """
    tokens = iter(analyzer.annotate(document(sentences)).tokens)
    out = []
    for sentence in sentences:
        tags = []
        for _, _, rows in sentence:
            words = list(next(tokens).words)
            if len(words) == len(rows):
                tags += [(word.upos or "X", word.feats or "_", word.lemma) for word in words]
                continue
            # esMorph splits the token otherwise than the treebank: the first analysis of every word
            for row in rows:
                best = analyzer.analyze(row[1])[0]
                tags.append((best.pos, feats_text(best.feats), best.lemma))
        out.append(tags)
    return out


def unaccented(tokens: list[Token]) -> list[Token]:
    """
    Copy of a sentence written without accents and diaeresis; ñ stays

    Arguments:
        tokens (list[Token]): Tokens of the sentence

    Returns:
        list[Token]: Tokens of the copy
    """
    return [
        (
            form.translate(UNACCENTED),
            space,
            [[row[0], row[1].translate(UNACCENTED), *row[2:]] for row in rows],
        )
        for form, space, rows in tokens
    ]


def vocative(tokens: list[Token], rng: random.Random) -> list[Token] | None:
    """
    Copy of a sentence with a vocative and its comma: at the start, with the first word in
    lowercase unless it is a name, or at the end before the final punctuation

    Arguments:
        tokens (list[Token]): Tokens of the sentence
        rng (random.Random): Random numbers

    Returns:
        list[Token] | None: Tokens of the copy; None for a sentence longer than 25 words or with a
        root other than a verb, a noun or an adjective
    """
    rows = [row for _, _, words in tokens for row in words]
    root = next((row for row in rows if row[6] == "0"), None)
    if root is None or root[3] not in ("VERB", "AUX", "NOUN", "ADJ") or len(rows) > 25:
        return None
    out = [(form, space, [list(row) for row in words]) for form, space, words in tokens]
    name = rng.choice(NAMES)
    upos = "PROPN" if name[0].isupper() else "NOUN"
    voc = ["v1", name, name.lower(), upos, "_", "_", root[0], "vocative", "_", "_"]
    comma = ["v2", ",", ",", "PUNCT", "_", "PunctType=Comm", "v1", "punct", "_", "_"]
    if rng.random() < 0.5 or rows[-1][3] != "PUNCT":
        voc[1] = name[:1].upper() + name[1:]
        form, space, words = out[0]
        if words[0][3] != "PROPN" and form[:1].isupper():
            words[0][1] = words[0][1][:1].lower() + words[0][1][1:]
            out[0] = (form[:1].lower() + form[1:], space, words)
        out = [(voc[1], False, [voc]), (",", True, [comma]), *out]
    else:
        form, _, words = out[-2]
        out[-2] = (form, False, words)
        out = [*out[:-1], (",", True, [comma]), (name, False, [voc]), out[-1]]
    order = [row for _, _, words in out for row in words]
    ids = {row[0]: str(k) for k, row in enumerate(order, 1)}
    for row in order:
        row[6] = ids.get(row[6], "0")
        row[0] = ids[row[0]]
    return out


def augmented(sentences: list[list[Token]], rng: random.Random, seed: int) -> list[list[Token]]:
    """
    Copies of the train sentences: without accents of those with them, each with the
    probability `ACCENTS`, and with a vocative, each with the probability `VOCATIVES`

    Arguments:
        sentences (list[list[Token]]): Tokens of the sentences
        rng (random.Random): Random numbers of the copies without accents
        seed (int): Seed of the copies with a vocative

    Returns:
        list[list[Token]]: Tokens of the copies
    """
    out = []
    for tokens in sentences:
        copy = unaccented(tokens)
        if copy != tokens and rng.random() < ACCENTS:
            out.append(copy)
    voc_rng = random.Random(f"voc-{seed}-{len(sentences)}")
    copies = (vocative(tokens, voc_rng) for tokens in sentences if voc_rng.random() < VOCATIVES)
    out.extend(copy for copy in copies if copy)
    return out


def load(
    path: Path,
    analyzer: esmorph.Analyzer,
    treebank: str,
    rng: random.Random | None = None,
    seed: int = 0,
) -> list[Sentence]:
    """
    Sentences with the tags of esMorph and the gold heads and relations

    Arguments:
        path (Path): CoNLL-U file
        analyzer (esmorph.Analyzer): Morphological analyzer
        treebank (str): Treebank of the file, the marker of its sentences
        rng (random.Random | None): Make the tags noisy by `NOISE` and add the copies of
            `augmented` (for train)
        seed (int): Seed of the copies

    Returns:
        list[Sentence]: Sentences
    """
    sentences = list(read(path))
    if rng:
        sentences += augmented(sentences, random.Random(f"{seed}-{path.name}"), seed)
    noise = NOISE.get(path.name.split("_")[1].split("-")[0], 0.0) if rng else 0.0
    out = []
    for tokens, tags in zip(sentences, tag(analyzer, sentences), strict=True):
        rows = [row for _, _, words in tokens for row in words]
        forms = [row[1] for row in rows]
        for k, form in enumerate(forms):
            if rng and noise and rng.random() < noise:
                other = ((a.pos, feats_text(a.feats), a.lemma) for a in analyzer.analyze(form))
                tags[k] = next((t for t in other if t[:2] != tags[k][:2]), tags[k])
        out.append(
            (
                forms,
                [upos for upos, _, _ in tags],
                [feats for _, feats, _ in tags],
                [int(row[6]) for row in rows],
                [row[7] for row in rows],
                treebank,
                [lemma for _, _, lemma in tags],
            )
        )
    return out


def norm(form: str) -> str:
    """
    Form for the vocabulary of the model, as in the core: lowercase, without invisible characters,
    with the hyphen-minus for a hyphen of Unicode, the letters of a ligature and a combining mark of
    Spanish joined to its letter

    Arguments:
        form (str): Form of a word

    Returns:
        str: Normalized form
    """
    out: list[str] = []
    for c in form:
        if c in INVISIBLE:
            continue
        if c in HYPHENS:
            out.append("-")
        elif c in LIGATURES:
            out.extend(LIGATURES[c])
        elif out and out[-1] in MARKS.get(c, {}):
            out[-1] = MARKS[c][out[-1]]
        else:
            out.append(c)
    return "".join(out).lower()


def suffixes(form: str) -> list[str]:
    """
    Keys of the endings of length 1-4 with the word-start mark "^" (as in the core)

    Arguments:
        form (str): Form of a word

    Returns:
        list[str]: Keys `k:ending`
    """
    word = "^" + norm(form)
    return [f"{k}:{word[-k:]}" for k in range(1, 5)]


def pairs(feats: str) -> list[str]:
    """
    Pairs "feature=value" of a CoNLL-U field, at most `max_feats` (as in the core)

    Arguments:
        feats (str): Field of features

    Returns:
        list[str]: Pairs
    """
    return [pair for pair in feats.split("|") if pair and pair != "_"][: CONFIG["max_feats"]]


class Vocab:
    """
    Vocabularies of the model: rows 0 and 1 of the tables are the padding and the unknown

    Arguments:
        sentences (list[Sentence]): Training sentences
    """

    def __init__(self, sentences: list[Sentence]) -> None:
        words = Counter(norm(w) for s in sentences for w in s[0])
        lemmas = Counter(norm(x) for s in sentences for x in s[6] if x is not None)
        sufs = Counter(x for s in sentences for w in s[0] for x in suffixes(w))
        self.words = sorted(w for w, c in words.most_common(WORDS) if c >= 2)
        self.lemmas = sorted(x for x, c in lemmas.most_common(LEMMAS) if c >= 2)
        self.suffixes = sorted(x for x, c in sufs.items() if c >= 3)
        self.upos = sorted({u for s in sentences for u in s[1]})
        self.treebanks = sorted({s[5] for s in sentences})
        self.feats = sorted({f for s in sentences for fs in s[2] for f in pairs(fs)})
        self.relations = sorted({r for s in sentences for r in s[4]})
        self.index = {
            name: {text: i + 2 for i, text in enumerate(getattr(self, name))}
            for name in ("words", "lemmas", "suffixes", "upos", "feats")
        }
        self.relation = {r: i for i, r in enumerate(self.relations)}

    def number(self, table: str, key: str) -> int:
        return self.index[table].get(key, UNKNOWN)


def encode(vocab: Vocab, sentences: list[Sentence]) -> tuple[torch.Tensor, ...]:
    """
    Tensors of a batch: position 0 is the root (unknown rows, no features)

    Arguments:
        vocab (Vocab): Vocabularies
        sentences (list[Sentence]): Sentences of the batch

    Returns:
        tuple[torch.Tensor, ...]: Words, lemmas, endings, UPOS, features, heads, relations,
        lengths, treebanks
    """
    n = max(len(s[0]) for s in sentences) + 1
    b = len(sentences)
    words = torch.zeros(b, n, dtype=torch.long)
    lemmas = torch.zeros(b, n, dtype=torch.long)
    sufs = torch.zeros(b, n, 4, dtype=torch.long)
    upos = torch.zeros(b, n, dtype=torch.long)
    feats = torch.zeros(b, n, CONFIG["max_feats"], dtype=torch.long)
    heads = torch.zeros(b, n, dtype=torch.long)
    rels = torch.zeros(b, n, dtype=torch.long)
    lens = torch.tensor([len(s[0]) + 1 for s in sentences])
    banks = torch.tensor([vocab.treebanks.index(s[5]) for s in sentences])
    for i, (forms, tags, fs, hs, rs, _, ls) in enumerate(sentences):
        words[i, 0], lemmas[i, 0], sufs[i, 0], upos[i, 0] = UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN
        for j, form in enumerate(forms, 1):
            words[i, j] = vocab.number("words", norm(form))
            lemma = ls[j - 1]
            lemmas[i, j] = UNKNOWN if lemma is None else vocab.number("lemmas", norm(lemma))
            for k, key in enumerate(suffixes(form)):
                sufs[i, j, k] = vocab.number("suffixes", key)
            upos[i, j] = vocab.number("upos", tags[j - 1])
            for k, pair in enumerate(pairs(fs[j - 1])):
                feats[i, j, k] = vocab.number("feats", pair)
            heads[i, j] = hs[j - 1]
            rels[i, j] = vocab.relation.get(rs[j - 1], 0)
    return words, lemmas, sufs, upos, feats, heads, rels, lens, banks


def batches(sentences: list[Sentence], size: int, rng: random.Random | None) -> list[list[int]]:
    """
    Batches of at most `size` positions with padding, sentences of close length together

    Arguments:
        sentences (list[Sentence]): Sentences
        size (int): Positions in a batch
        rng (random.Random | None): Shuffle the batches

    Returns:
        list[list[int]]: Numbers of the sentences of the batches
    """
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i][0]))
    out: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in order:
        n = len(sentences[i][0]) + 1
        if current and max(longest, n) * (len(current) + 1) > size:
            out.append(current)
            current, longest = [], 0
        current.append(i)
        longest = max(longest, n)
    if current:
        out.append(current)
    if rng:
        rng.shuffle(out)
    return out


class Dense(nn.Module):
    """Layer LeakyReLU(Wx + b) with a slope of 0.1 and dropout"""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.lin = nn.Linear(n_in, n_out)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(nn.functional.leaky_relu(self.lin(x), 0.1))


class Parser(nn.Module):
    """
    Model: embeddings, BiLSTM, a biaffine score of heads and a linear score of relations

    Arguments:
        vocab (Vocab): Vocabularies
    """

    def __init__(self, vocab: Vocab) -> None:
        super().__init__()
        c = CONFIG
        self.word = nn.Embedding(len(vocab.words) + 2, c["word_dim"], padding_idx=PAD)
        self.lemma = nn.Embedding(len(vocab.lemmas) + 2, c["lemma_dim"], padding_idx=PAD)
        self.suffix = nn.Embedding(len(vocab.suffixes) + 2, c["suffix_dim"], padding_idx=PAD)
        self.upos = nn.Embedding(len(vocab.upos) + 2, c["tag_dim"], padding_idx=PAD)
        self.feats = nn.EmbeddingBag(
            len(vocab.feats) + 2, c["tag_dim"], mode="sum", padding_idx=PAD
        )
        with torch.no_grad():
            # Train has no unknown pairs: the row does not learn, zero is the absence of a feature
            self.feats.weight[UNKNOWN].zero_()
        # Marker of the treebank of a sentence: the last columns of the input; `fold` removes it
        self.treebank: nn.Embedding | None = nn.Embedding(len(vocab.treebanks), TREEBANK_DIM)
        n_in = (
            c["word_dim"] + c["lemma_dim"] + 4 * c["suffix_dim"] + 2 * c["tag_dim"] + TREEBANK_DIM
        )
        self.lstm = nn.LSTM(
            n_in, c["hidden"], c["layers"], batch_first=True, bidirectional=True, dropout=DROPOUT
        )
        self.drop = nn.Dropout(DROPOUT)
        h2 = 2 * c["hidden"]
        self.arc_dep, self.arc_head = Dense(h2, c["arc_dim"]), Dense(h2, c["arc_dim"])
        self.rel_dep, self.rel_head = Dense(h2, c["rel_dim"]), Dense(h2, c["rel_dim"])
        # Biaffine matrix of (a + 1) rows and a columns: the last row is the bias of the dependent
        self.arc = nn.Parameter(torch.zeros(c["arc_dim"] + 1, c["arc_dim"]))
        self.label = nn.Linear(2 * c["rel_dim"], len(vocab.relations))

    def forward(
        self,
        words: torch.Tensor,
        lemmas: torch.Tensor,
        sufs: torch.Tensor,
        upos: torch.Tensor,
        feats: torch.Tensor,
        lens: torch.Tensor,
        banks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n = words.shape
        if self.training:
            drop = torch.rand(words.shape, device=words.device) < WORD_DROPOUT
            words = words.masked_fill(drop & (words > PAD), UNKNOWN)
            drop = torch.rand(lemmas.shape, device=lemmas.device) < WORD_DROPOUT
            lemmas = lemmas.masked_fill(drop & (lemmas > PAD), UNKNOWN)
            # A pair of features drops out whole: the padding row is the absence of the feature
            drop = torch.rand(feats.shape, device=feats.device) < FEAT_DROPOUT
            feats = feats.masked_fill(drop, PAD)
        parts = [
            self.word(words),
            self.lemma(lemmas),
            self.suffix(sufs).view(b, n, -1),
            self.upos(upos),
            self.feats(feats.view(b * n, -1)).view(b, n, -1),
        ]
        if self.treebank is not None:
            parts.append(self.treebank(banks)[:, None, :].expand(b, n, TREEBANK_DIM))
        x = torch.cat(parts, -1)
        packed = pack_padded_sequence(
            self.drop(x), lens.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=n)
        out = self.drop(out)
        dep = self.arc_dep(out)
        dep = torch.cat([dep, torch.ones_like(dep[..., :1])], -1)
        scores = dep @ self.arc @ self.arc_head(out).transpose(1, 2)
        mask = torch.arange(n, device=words.device)[None, :] < lens[:, None]
        eye = torch.eye(n, dtype=torch.bool, device=words.device)[None]
        scores = scores.masked_fill(~mask[:, None, :] | eye, float("-inf"))
        return scores, self.rel_dep(out), self.rel_head(out)

    def labels(
        self, rel_dep: torch.Tensor, rel_head: torch.Tensor, heads: torch.Tensor
    ) -> torch.Tensor:
        """Scores of the relations by the pair "dependent - head" for the given heads: [b, n, relations]"""
        head = rel_head.gather(1, heads[..., None].expand(-1, -1, rel_head.shape[-1]))
        return self.label(torch.cat([rel_dep, head], -1))


def cycle(heads: list[int]) -> list[int] | None:
    """
    Nodes of the first cycle in the heads (0 - the root)

    Arguments:
        heads (list[int]): Heads of the positions

    Returns:
        list[int] | None: Cycle or None
    """
    color = [0] * len(heads)
    for start in range(1, len(heads)):
        path, v = [], start
        while v != 0 and color[v] == 0:
            color[v] = 1
            path.append(v)
            v = heads[v]
        if v != 0 and color[v] == 1:
            return path[path.index(v) :]
        for p in path:
            color[p] = 2
    return None


def edmonds(s: np.ndarray) -> list[int]:
    """
    Tree of the maximum weight with the root 0: s[d, h], row 0 and the diagonal are -inf

    Arguments:
        s (np.ndarray): Scores of heads

    Returns:
        list[int]: Heads of the positions
    """
    n = len(s)
    heads = [0] + [int(np.argmax(s[d])) for d in range(1, n)]
    cyc = cycle(heads)
    if cyc is None:
        return heads
    in_cycle = np.zeros(n, bool)
    in_cycle[cyc] = True
    rest = np.where(~in_cycle)[0]
    cyc_a = np.array(cyc)
    m = len(rest)
    t = np.full((m + 1, m + 1), -np.inf)
    t[:m, :m] = s[np.ix_(rest, rest)]
    out_scores = s[np.ix_(rest, cyc_a)]
    best_out = cyc_a[out_scores.argmax(1)]
    t[:m, m] = out_scores.max(1)
    in_scores = s[np.ix_(cyc_a, rest)] - s[cyc_a, np.array(heads)[cyc_a]][:, None]
    best_in = cyc_a[in_scores.argmax(0)]
    t[m, :m] = in_scores.max(0)
    t[0, :] = -np.inf
    inner = edmonds(t)
    result = list(heads)
    for i in range(1, m):
        result[rest[i]] = int(best_out[i]) if inner[i] == m else int(rest[inner[i]])
    h = inner[m]
    result[int(best_in[h])] = int(rest[h])
    return result


def tree(scores: np.ndarray) -> list[int]:
    """
    Tree with one root by the log probabilities of heads (as in the core on ordinary sentences)

    Arguments:
        scores (np.ndarray): Log probabilities s[d, h]

    Returns:
        list[int]: Heads of the positions
    """
    s = scores.astype(np.float64)
    np.fill_diagonal(s, -np.inf)
    s[0, :] = -np.inf
    heads = edmonds(s)
    roots = [d for d in range(1, len(s)) if heads[d] == 0]
    if len(roots) == 1:
        return heads
    best, best_heads = -np.inf, heads
    for root in roots:
        t = s.copy()
        t[:, 0] = -np.inf
        t[root, 0] = s[root, 0]
        candidate = edmonds(t)
        total = sum(t[d, candidate[d]] for d in range(1, len(s)))
        if total > best:
            best, best_heads = total, candidate
    return best_heads


def predict(
    model: Parser, vocab: Vocab, sentences: list[Sentence], device: torch.device
) -> list[tuple[list[int], list[str]]]:
    """
    Heads and relations of sentences, as in the core: `root` is the relation of the word whose head
    is the root and only of it

    Arguments:
        model (Parser): Model
        vocab (Vocab): Vocabularies
        sentences (list[Sentence]): Sentences
        device (torch.device): Device

    Returns:
        list[tuple[list[int], list[str]]]: Heads and relations of every sentence
    """
    model.eval()
    root = vocab.relation["root"]
    out: list[tuple[list[int], list[str]]] = [([], [])] * len(sentences)
    with torch.no_grad():
        for idx in batches(sentences, 4000, None):
            words, lemmas, sufs, upos, feats, _, _, lens, banks = (
                t.to(device) for t in encode(vocab, [sentences[i] for i in idx])
            )
            scores, rel_dep, rel_head = model(words, lemmas, sufs, upos, feats, lens, banks)
            logp = torch.log_softmax(scores, -1).cpu().numpy()
            heads = torch.zeros(words.shape, dtype=torch.long)
            for k in range(len(idx)):
                n = int(lens[k])
                heads[k, :n] = torch.tensor(tree(logp[k, :n, :n]))
            scores = model.labels(rel_dep, rel_head, heads.to(device))
            scores[..., root] = float("-inf")
            labels = scores.argmax(-1).cpu()
            labels[heads == 0] = root
            for k, i in enumerate(idx):
                n = int(lens[k])
                out[i] = (
                    heads[k, 1:n].tolist(),
                    [vocab.relations[r] for r in labels[k, 1:n].tolist()],
                )
    return out


def las(sentences: list[Sentence], parses: list[tuple[list[int], list[str]]]) -> float:
    """
    LAS: the share of words with the right head and relation without its subtype, as in the script of
    CoNLL 2018

    Arguments:
        sentences (list[Sentence]): Gold sentences
        parses (list[tuple[list[int], list[str]]]): Parse

    Returns:
        float: LAS, %
    """
    total = right = 0
    for s, (heads, rels) in zip(sentences, parses, strict=True):
        for gh, gr, ph, pr in zip(s[3], s[4], heads, rels, strict=True):
            total += 1
            right += gh == ph and gr.split(":")[0] == pr.split(":")[0]
    return 100 * right / total


def loss_fn(model: Parser, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    words, lemmas, sufs, upos, feats, heads, rels, lens, banks = batch
    scores, rel_dep, rel_head = model(words, lemmas, sufs, upos, feats, lens, banks)
    mask = torch.arange(words.shape[1], device=words.device)[None, :] < lens[:, None]
    mask[:, 0] = False
    arc = nn.functional.cross_entropy(scores[mask], heads[mask])
    rel = nn.functional.cross_entropy(model.labels(rel_dep, rel_head, heads)[mask], rels[mask])
    return arc + rel


def train(
    model: Parser,
    vocab: Vocab,
    sentences: list[Sentence],
    dev: dict[str, list[Sentence]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    """
    Training with the point chosen by the mean LAS of the dev parts `SELECT`: the best weights stay in
    the model

    Arguments:
        model (Parser): Model
        vocab (Vocab): Vocabularies
        sentences (list[Sentence]): Training sentences
        dev (dict[str, list[Sentence]]): Dev parts
        args (argparse.Namespace): Arguments of the run
        device (torch.device): Device

    Returns:
        dict[str, float]: LAS on dev at the best point
    """
    rng = random.Random(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, betas=(0.9, 0.9))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.75 ** (1 / 5000))
    per_epoch = len(batches(sentences, args.batch, None))
    every = min(per_epoch, 1000)
    best: tuple[float, dict[str, float], dict[str, torch.Tensor]] = (-1.0, {}, {})
    step = bad = 0
    start = time.time()
    while step < args.steps and bad < args.patience:
        model.train()
        for idx in batches(sentences, args.batch, rng):
            batch = tuple(t.to(device) for t in encode(vocab, [sentences[i] for i in idx]))
            loss = loss_fn(model, batch)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            if step % every == 0 or step == args.steps:
                scores = {
                    name: las(s, predict(model, vocab, s, device)) for name, s in dev.items()
                }
                select = sum(scores[name] for name in SELECT) / len(SELECT)
                print(
                    f"step {step}, epoch {step / per_epoch:.1f}, {(time.time() - start) / 60:.1f} min: "
                    + ", ".join(f"{name} {value:.2f}" for name, value in scores.items()),
                    flush=True,
                )
                if select > best[0]:
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best, bad = (select, scores, state), 0
                else:
                    bad += 1
                model.train()
            if step >= args.steps or bad >= args.patience:
                break
    model.load_state_dict(best[2])
    return best[1]


def fold(model: Parser, vocab: Vocab, treebank: str) -> None:
    """
    Marker of the treebank `treebank` into the bias of the first BiLSTM layer: with one marker for
    every sentence its part of the gates is constant, and its columns leave the input matrices of
    both directions, so the model needs no marker

    Arguments:
        model (Parser): Model with the marker
        vocab (Vocab): Vocabularies
        treebank (str): Treebank whose marker stays
    """
    assert model.treebank is not None
    with torch.no_grad():
        marker = model.treebank.weight[vocab.treebanks.index(treebank)]
        for suffix in ("", "_reverse"):
            weight = getattr(model.lstm, f"weight_ih_l0{suffix}")
            getattr(model.lstm, f"bias_ih_l0{suffix}").add_(weight[:, -TREEBANK_DIM:] @ marker)
            setattr(
                model.lstm,
                f"weight_ih_l0{suffix}",
                nn.Parameter(weight[:, :-TREEBANK_DIM].clone()),
            )
    model.lstm.input_size -= TREEBANK_DIM
    model.treebank = None


def quantize_(model: Parser) -> None:
    """
    int8 by rows, as in the weight file: the matrices are replaced by the dequantized values

    Arguments:
        model (Parser): Model
    """
    with torch.no_grad():
        for _, tensor in matrices(model):
            scale = tensor.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
            tensor.copy_((tensor / scale).round().clamp(-127, 127) * scale)


def matrices(model: Parser) -> list[tuple[str, torch.Tensor]]:
    """
    Matrices of the model under the names of the weight file (they are written in int8); the biases are
    apart, in f32

    Arguments:
        model (Parser): Model

    Returns:
        list[tuple[str, torch.Tensor]]: Name of the entry and the matrix
    """
    out = [
        ("embed.word", model.word.weight),
        ("embed.lemma", model.lemma.weight),
        ("embed.suffix", model.suffix.weight),
        ("embed.upos", model.upos.weight),
        ("embed.feats", model.feats.weight),
        ("arc.weight", model.arc),
        ("label.weight", model.label.weight),
    ]
    for layer in range(CONFIG["layers"]):
        for direction, suffix in (("forward", ""), ("backward", "_reverse")):
            out.append(
                (
                    f"lstm.{layer}.{direction}.ih",
                    getattr(model.lstm, f"weight_ih_l{layer}{suffix}"),
                )
            )
            out.append(
                (
                    f"lstm.{layer}.{direction}.hh",
                    getattr(model.lstm, f"weight_hh_l{layer}{suffix}"),
                )
            )
    out.extend(
        (f"{name}.weight", getattr(model, name).lin.weight)
        for name in ("arc_dep", "arc_head", "rel_dep", "rel_head")
    )
    return out


def write(model: Parser, vocab: Vocab, sources: dict, path: Path) -> None:
    """
    Weight file of the core: the signature, the format version, CRC32 and the entries; matrices are
    int8 by rows

    Arguments:
        model (Parser): Model (the matrices are already quantized by `quantize_`)
        vocab (Vocab): Vocabularies
        sources (dict): Description of the training for the entry `sources`
        path (Path): Weight file
    """

    def strings(items: list[str]) -> bytes:
        out = bytearray([0]) + struct.pack("<I", len(items))
        for text in items:
            data = text.encode("utf-8")
            out += struct.pack("<I", len(data)) + data
        return bytes(out)

    def floats(tensor: torch.Tensor) -> bytes:
        t = tensor.detach().float().reshape(1, -1).cpu()
        return bytes([1]) + struct.pack("<II", *t.shape) + t.numpy().astype("<f4").tobytes()

    def int8(tensor: torch.Tensor) -> bytes:
        t = tensor.detach().float().cpu()
        scale = t.abs().amax(1).clamp(min=1e-12) / 127
        q = (t / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        return (
            bytes([2])
            + struct.pack("<II", *t.shape)
            + scale.numpy().astype("<f4").tobytes()
            + q.numpy().tobytes()
        )

    c = CONFIG
    entries = {
        "config": bytes([3]) + struct.pack(f"<I{len(c)}I", len(c), *c.values()),
        "sources": strings([json.dumps(sources, ensure_ascii=False)]),
        "vocab.words": strings(vocab.words),
        "vocab.lemmas": strings(vocab.lemmas),
        "vocab.suffixes": strings(vocab.suffixes),
        "vocab.upos": strings(vocab.upos),
        "vocab.feats": strings(vocab.feats),
        "relations": strings(vocab.relations),
        "label.bias": floats(model.label.bias),
    }
    entries.update({name: int8(tensor) for name, tensor in matrices(model)})
    for layer in range(c["layers"]):
        for direction, suffix in (("forward", ""), ("backward", "_reverse")):
            bias = getattr(model.lstm, f"bias_ih_l{layer}{suffix}") + getattr(
                model.lstm, f"bias_hh_l{layer}{suffix}"
            )
            entries[f"lstm.{layer}.{direction}.bias"] = floats(bias)
    for name in ("arc_dep", "arc_head", "rel_dep", "rel_head"):
        entries[f"{name}.bias"] = floats(getattr(model, name).lin.bias)
    body = struct.pack("<I", len(entries))
    for name, value in entries.items():
        data = name.encode("utf-8")
        body += struct.pack("<H", len(data)) + data + value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + struct.pack("<II", FORMAT, zlib.crc32(body)) + body)


def write_check(
    sentences: list[Sentence],
    tokens: list[list[Token]],
    parses: list[tuple[list[int], list[str]]],
    path: Path,
) -> None:
    """
    Check file of the core: forms, lemmas, UPOS and features of esMorph, heads and relations of the
    PyTorch model, with the multiword tokens and SpaceAfter of the treebank, so the file reads as
    its text

    Arguments:
        sentences (list[Sentence]): Sentences
        tokens (list[list[Token]]): Tokens of the sentences
        parses (list[tuple[list[int], list[str]]]): Parse of the quantized model
        path (Path): CoNLL-U file
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for s, sentence, (heads, rels) in zip(sentences, tokens, parses, strict=True):
            words = iter(zip(s[6], s[1], s[2], heads, rels, strict=True))
            for form, space, rows in sentence:
                misc = "_" if space else "SpaceAfter=No"
                if len(rows) > 1:
                    span = f"{rows[0][0]}-{rows[-1][0]}"
                    file.write(f"{span}\t{form}\t_\t_\t_\t_\t_\t_\t_\t{misc}\n")
                    misc = "_"
                for row, (lemma, upos, feats, head, rel) in zip(
                    rows, islice(words, len(rows)), strict=True
                ):
                    lemma = lemma or "_"
                    file.write(
                        f"{row[0]}\t{row[1]}\t{lemma}\t{upos}\t_\t{feats}\t{head}\t{rel}\t_\t{misc}\n"
                    )
            file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument("data", type=Path, help="directory of scripts/export_ud.py")
    parser.add_argument("--output", type=Path, default=Path("data/es-syntax.bin"))
    parser.add_argument("--check", type=Path, default=Path("data/check.conllu"))
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument(
        "--patience", type=int, default=8, help="evaluations on dev without growth before the stop"
    )
    parser.add_argument("--batch", type=int, default=5000, help="positions in a batch")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    analyzer = esmorph.Analyzer()
    sentences = [
        s
        for name, file in TRAIN.items()
        for s in load(args.data / file, analyzer, name, random.Random(args.seed + 7), args.seed)
    ]
    dev = {name: load(args.data / file, analyzer, name) for name, file in DEV.items()}
    vocab = Vocab(sentences)
    model = Parser(vocab).to(device)
    print(
        f"train: {len(sentences)} sentences, {sum(len(s[0]) for s in sentences)} words",
        flush=True,
    )
    best = train(model, vocab, sentences, dev, args, device)
    print(
        "LAS dev at the training point, f32, every part with the marker of its treebank: "
        + ", ".join(f"{name} {value:.2f}" for name, value in best.items()),
        flush=True,
    )
    model = model.cpu()
    # The model that the core computes: the marker of MARKER in the bias, int8 weights
    fold(model, vocab, MARKER)
    quantize_(model)
    written = {
        name: round(las(s, predict(model, vocab, s, torch.device("cpu"))), 2)
        for name, s in dev.items()
    }
    exported = json.loads((args.data / "sources.json").read_text(encoding="utf-8"))
    sources = {
        "ud": exported["release"],
        "licenses": exported["licenses"],
        "treebanks": exported["treebanks"],
        "train": list(TRAIN.values()),
        "select": list(SELECT),
        "treebank_marker": MARKER,
        "tags": f"esmorph {metadata.version('esmorph')}",
        "noise": NOISE,
        "feat_dropout": FEAT_DROPOUT,
        "accents": ACCENTS,
        "vocatives": VOCATIVES,
        "torch": metadata.version("torch"),
        "python": platform.python_version(),
        "seed": args.seed,
        # On CPU a rerun gives the same weights, on MPS and GPU close ones
        "device": args.device,
        "dev_las": written,
    }
    write(model, vocab, sources, args.output)
    check = dev["AnCora"][:CHECK]
    tokens = list(islice(read(args.data / DEV["AnCora"]), CHECK))
    write_check(check, tokens, predict(model, vocab, check, torch.device("cpu")), args.check)
    print(
        f"{args.output}: {args.output.stat().st_size} bytes; LAS dev of the written model: {written}",
        flush=True,
    )


if __name__ == "__main__":
    main()
