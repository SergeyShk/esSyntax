import errno
import io
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import anyseg
import esmorph
import pytest

import essyntax
from essyntax import Parser, __main__ as command

ROOT = Path(__file__).parents[1]
TEXT = "La niña lee un libro. Voy al cine.\n\nPónganselo ya.\n"
WORD = "1\tElla\t_\t_\t_\t_\t_\t_\t_\t_"
FEATS = [
    "Definite=Def|Gender=Fem|Number=Sing|PronType=Art",
    "Gender=Fem|Number=Sing",
    "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin",
]
TAGGED = (
    "# sent_id = a\n# text = La niña lee\n"
    f"1\tLa\t_\tDET\t_\t{FEATS[0]}\t_\t_\t_\t_\n"
    f"2\tniña\t_\tNOUN\t_\t{FEATS[1]}\t_\t_\t_\t_\n"
    f"3\tlee\t_\tVERB\t_\t{FEATS[2]}\t_\t_\t_\t_\n\n"
)


@pytest.fixture(scope="module")
def parser():
    return Parser()


def call(*args, data=b""):
    stdout, stderr = io.BytesIO(), io.StringIO()
    code = command.run(list(args), io.BytesIO(data), stdout, stderr)
    return code, stdout.getvalue().decode(), stderr.getvalue()


def run(*args, data=b""):
    return subprocess.run(
        [sys.executable, "-m", "essyntax", *args], input=data, capture_output=True, check=False
    )


def sentence_ids(conllu):
    return [int(number) for number in re.findall(r"^# sent_id = (\d+)$", conllu, re.MULTILINE)]


def esmorph_conllu(*files):
    return subprocess.run(
        [sys.executable, "-m", "esmorph", "-f", "conllu", *map(str, files)],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout


def without_syntax(conllu):
    return [re.sub(r"^((?:[^\t]*\t){6})[^\t]*\t[^\t]*", r"\1_\t_", line) for line in conllu]


class Chunks:
    """Input of size bytes a read: the chunks end in the middle of lines and characters"""

    def __init__(self, data, size=1):
        self.data, self.size = data, size

    def read(self, size):
        chunk, self.data = self.data[: self.size], self.data[self.size :]
        return chunk


class NonBlocking:
    """A non-blocking descriptor without data: read returns None"""

    def read(self, size):
        return None


def test_text(parser):
    code, out, err = call(data=TEXT.encode())
    assert (code, err) == (0, "")
    assert out == parser.parse_text(TEXT).to_conllu()
    assert sentence_ids(out) == [1, 2, 3]


def test_text_multiword_tokens():
    # Contractions of anySeg and verbs with clitics of esMorph are multiword tokens of the output
    code, out, _ = call(data=TEXT.encode())
    assert code == 0
    lines = out.splitlines()
    assert "2-3\tal\t_\t_\t_\t_\t_\t_\t_\t_" in lines
    assert "1-3\tPónganselo\t_\t_\t_\t_\t_\t_\t_\t_" in lines
    words = [line.split("\t") for line in lines if re.match(r"\d+\t", line)]
    assert [word[1] for word in words[-5:]] == ["Pongan", "se", "lo", "ya", "."]
    assert all(word[6].isdigit() and word[7] != "_" for word in words)


def test_text_like_esmorph(tmp_path):
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text(TEXT, encoding="utf-8")
    second.write_bytes("﻿El gato duerme.\r\nY ya.\r\n".encode())
    code, out, err = call(str(first), str(second))
    assert (code, err) == (0, "")
    assert out.count("# newdoc\n") == 2
    assert sentence_ids(out) == [1, 2, 3, 4, 5]
    morphology = esmorph_conllu(first, second)
    assert without_syntax(out.splitlines()) == without_syntax(morphology.splitlines())


def test_conllu_from_esmorph(tmp_path):
    # The output of esmorph keeps its columns and gets the heads and relations of the text input
    path = tmp_path / "text.txt"
    path.write_text(TEXT, encoding="utf-8")
    morphology = esmorph_conllu(path)
    code, out, err = call("-i", "conllu", data=morphology.encode())
    assert (code, err) == (0, "")
    assert out == call(str(path))[1]
    assert without_syntax(out.splitlines()) == without_syntax(morphology.splitlines())


def test_text_in_pieces(parser):
    # The segmenter cuts a long paragraph without blank lines into pieces: numbers and the paragraph
    # go on
    text = "Supercalifragilístico extraordinariamente. " * 9000 + "\n\nEl gato duerme.\n"
    code, out, err = call(data=text.encode())
    assert (code, err) == (0, "")
    assert sentence_ids(out) == list(range(1, 9002))
    assert (out.count("# newdoc\n"), out.count("# newpar\n")) == (1, 2)
    # Chunks of a byte: lines and characters break at the bounds of the reads
    stdout = io.BytesIO()
    assert command.run([], Chunks(TEXT.encode()), stdout, io.StringIO()) == 0
    assert stdout.getvalue().decode() == parser.parse_text(TEXT).to_conllu()


def test_pieces_like_esmorph(tmp_path):
    # A paragraph without blank lines longer than 256 KiB comes in pieces: the spaces between them
    # are as in the whole text, and a sentence longer than 256 KiB is cut as by esmorph
    lines, words, clitics = (
        tmp_path / "lines.txt",
        tmp_path / "words.txt",
        tmp_path / "clitics.txt",
    )
    lines.write_text("  El niño lee un libro.\n" * 11000, encoding="utf-8")
    # A piece ends with a multiword token
    clitics.write_text("El niño quiere dármelo\n" * 11000, encoding="utf-8")
    # The reads of 64 KiB end in the middle of a letter
    words.write_text("la " + "el niño sueña " * 18751 + "\n", encoding="utf-8")
    for path in (lines, words, clitics):
        code, out, err = call(str(path))
        assert (code, err) == (0, "")
        assert without_syntax(out.splitlines()) == without_syntax(
            esmorph_conllu(path).splitlines()
        )


def test_pieces_go_out_at_once(parser):
    # A piece cut inside a long paragraph is written before the next one is read: a slow source gets
    # the parse of what it has written
    data = ("El niño lee un libro.\n" * 13000).encode()
    reads: list[bytes] = []

    class Slow:
        def read(self, size):
            if len(reads) == 5:
                # The first piece is out before the input goes on
                assert stdout.getvalue().count(b"# sent_id") > 9000
            chunk = data[len(reads) * size : (len(reads) + 1) * size]
            reads.append(chunk)
            return chunk

    stdout = io.BytesIO()
    assert command.run([], Slow(), stdout, io.StringIO()) == 0
    expected = command.run([], io.BytesIO(data), (whole := io.BytesIO()), io.StringIO())
    assert expected == 0 and stdout.getvalue() == whole.getvalue()


def test_pipe_gives_what_has_come():
    # A full read of a pipe that ends inside a line: the paragraphs before it are parsed before the
    # command waits for the rest
    data = ("El gato duerme.\n\n" * 5000).encode()
    more = threading.Event()
    reader, writer = os.pipe()

    class Pipe:
        def __init__(self):
            self.reads = 0

        def fileno(self):
            return reader

        def read(self, size):
            self.reads += 1
            if self.reads == 1:
                return data[:size]
            more.wait(10)
            return data[size:] if self.reads == 2 else b""

    stdout = io.BytesIO()
    worker = threading.Thread(target=command.run, args=([], Pipe(), stdout, io.StringIO()))
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while b"# sent_id" not in stdout.getvalue() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(sentence_ids(stdout.getvalue().decode())) > 3000
    finally:
        more.set()
        worker.join()
        os.close(reader)
        os.close(writer)
    assert len(sentence_ids(stdout.getvalue().decode())) == 5000


def test_long_line(parser):
    # A line longer than a chunk of reading is given in parts at the bounds of characters
    text = "El niño y la niña duermen. " * 6000 + "\n"
    code, out, _ = call(data=text.encode())
    assert code == 0
    assert out == parser.parse_text(text).to_conllu()


@pytest.mark.parametrize("char", ["\u00e9", "\u2019", "\U0001f600"])
def test_long_line_cut_inside_character(char):
    # A long line is cut at the bounds of characters of two, three and four bytes
    size = len(char.encode())
    for shift in range(size):
        data = (char + "a" * shift + char * (2 * command.CHUNK // size)).encode()
        source = command.Input(io.BytesIO(data), lambda: None)
        assert b"".join(iter(source.read, b"")) == data
        assert source.invalid is None


def test_non_blocking_input():
    # "No data yet" is an error of reading, not the end of the input
    stdout, stderr = io.BytesIO(), io.StringIO()
    assert command.run([], NonBlocking(), stdout, stderr) == 1
    assert stderr.getvalue() == f"essyntax: -: {os.strerror(errno.EAGAIN)}\n"
    assert stdout.getvalue() == b""


def test_empty_input():
    assert call() == (0, "", "")
    assert call(data=b"\n \n\n") == (0, "", "")
    stdout, stderr = io.BytesIO(), io.StringIO()
    assert command.run([], None, stdout, stderr) == 0
    assert stdout.getvalue() == b""


def test_conllu_tagged(parser):
    code, out, err = call("-i", "conllu", data=TAGGED.encode())
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert lines[:2] == ["# sent_id = a", "# text = La niña lee"]
    expected = parser.parse(["La", "niña", "lee"], ["DET", "NOUN", "VERB"], FEATS)
    assert [tuple(line.split("\t")[6:8]) for line in lines[2:5]] == [
        (str(head), deprel) for head, deprel in expected
    ]
    # The lemmas of the input are not filled: the morphology is not touched
    assert [line.split("\t")[2] for line in lines[2:5]] == ["_", "_", "_"]


def test_conllu_lemmas(parser):
    # The lemmas of the input reach the model, as in annotate; `_` is no lemma
    forms, upos = ["Voy", "a", "casa"], ["VERB", "ADP", "NOUN"]
    feats = [
        "Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin",
        "_",
        "Gender=Fem|Number=Sing",
    ]
    probs = []
    for lemmas in (["ir", "a", "casa"], ["_", "_", "_"]):
        rows = zip(forms, lemmas, upos, feats, strict=True)
        data = "# text = Voy a casa\n" + "".join(
            f"{i}\t{form}\t{lemma}\t{pos}\t_\t{feat}\t_\t_\t_\t_\n"
            for i, (form, lemma, pos, feat) in enumerate(rows, 1)
        )
        code, out, err = call("-i", "conllu", "--probs", data=(data + "\n").encode())
        assert (code, err) == (0, "")
        given = None if lemmas[0] == "_" else lemmas
        expected = parser.parse(forms, upos, feats, given, probs=True)
        parsed = [line.split("\t") for line in out.splitlines()[1:4]]
        assert [row[2] for row in parsed] == lemmas
        probs.append([row[9] for row in parsed])
        assert probs[-1] == [
            f"HeadProb={head:.4f}|DeprelProb={deprel:.4f}" for _, _, head, deprel in expected
        ]
    assert probs[0] != probs[1]


def test_conllu_untagged(parser):
    # esMorph tags a sentence without parts of speech, a tagged one stays as it is
    untagged = "# newdoc id = x\n" + WORD + "\n2\tduerme\t_\t_\t_\t_\t_\t_\t_\t_\n\n"
    code, out, err = call("--input=conllu", data=(untagged + TAGGED).encode())
    assert (code, err) == (0, "")
    first, second = anyseg.read_conllu(untagged)[0], anyseg.read_conllu(TAGGED)[0]
    first = esmorph.Analyzer().annotate(first)
    parser.annotate(first)
    parser.annotate(second)
    assert out == first.to_conllu() + second.to_conllu()
    assert out.splitlines()[1].split("\t")[2:4] == ["él", "PRON"]


def test_conllu_untagged_multiword_tokens():
    # esMorph splits a verb with clitics of an untagged sentence into its words, as esmorph does
    conllu = "1\tPónganselo\t_\t_\t_\t_\t_\t_\t_\t_\n2\tya\t_\t_\t_\t_\t_\t_\t_\t_\n\n"
    code, out, err = call("-i", "conllu", data=conllu.encode())
    assert (code, err) == (0, "")
    lines = out.splitlines()
    assert lines[0] == "1-3\tPónganselo\t_\t_\t_\t_\t_\t_\t_\t_"
    assert [line.split("\t")[1] for line in lines[1:5]] == ["Pongan", "se", "lo", "ya"]
    assert [line.split("\t")[6] for line in lines[1:5]].count("0") == 1


def test_conllu_errors(tmp_path, parser):
    # A sentence that cannot be read is written as it is, the next ones and the other files are
    # parsed
    parsed = call("-i", "conllu", data=TAGGED.encode())[1]
    bad = WORD + "\n2\tduerme\n\n"
    path = tmp_path / "broken.conllu"
    path.write_text(TAGGED + bad + TAGGED, encoding="utf-8")
    code, out, err = call("-iconllu", str(path), str(path))
    assert (code, out) == (1, (parsed + bad + parsed) * 2)
    message = f"essyntax: {path}: line 8: expected 10 tab-separated columns, got 2\n"
    assert err == message * 2
    mixed = WORD.replace("\t_\t_\t_\t_\t_", "\t_\tPRON\t_\t_\t_") + "\n" + WORD + "\n\n"
    code, out, err = call("-i", "conllu", data=(TAGGED + mixed + TAGGED).encode())
    assert (code, out) == (1, parsed + mixed + parsed)
    assert err == (
        "essyntax: -: line 8: the word has no part of speech, while other words of the sentence "
        "do\n"
    )
    code, out, err = call("-i", "conllu", data=TAGGED.replace("VERB", "verb").encode())
    assert (code, out) == (1, TAGGED.replace("VERB", "verb"))
    assert err.startswith("essyntax: -: line 5: unknown part of speech 'verb': expected")
    # A wrong sentence with parts of speech among such ones: before and after it - parsing
    wrong = TAGGED.replace("3\tlee", "4\tlee")
    data = TAGGED + wrong + wrong + TAGGED + wrong + TAGGED
    code, out, err = call("-i", "conllu", data=data.encode())
    assert (code, out) == (1, parsed + wrong + wrong + parsed + wrong + parsed)
    assert err == "".join(
        f'essyntax: -: line {line}: expected word 3, got "4"\n' for line in (11, 17, 29)
    )
    # Of two errors of a sentence the first by lines is reported
    broken = "x\tElla\t_\tPRON\t_\t_\t_\t_\t_\t_\n2\tduerme\t_\tverb\t_\t_\t_\t_\t_\t_\n\n"
    assert call("-i", "conllu", data=broken.encode())[2] == (
        'essyntax: -: line 1: expected word 1, got "x"\n'
    )


def test_conllu_errors_read_once(parser, monkeypatch):
    # After a wrong sentence the rest is not read again: the text read is at most three times the input
    reads = []
    read_conllu = anyseg.read_conllu

    def counted(text):
        reads.append(text)
        return read_conllu(text)

    monkeypatch.setattr(anyseg, "read_conllu", counted)
    wrong = TAGGED.replace("3\tlee", "4\tlee")
    data = (wrong + TAGGED) * 50
    code, out, err = call("-i", "conllu", data=data.encode())
    parsed = call("-i", "conllu", data=TAGGED.encode())[1]
    assert (code, out) == (1, (wrong + parsed) * 50)
    assert err.count('expected word 3, got "4"') == 50
    assert sum(map(len, reads)) <= 3 * len(data)


def test_conllu_old_relations(parser):
    # The earlier HEAD and DEPREL are replaced by parsing: their values are not checked
    parsed = call("-i", "conllu", data=TAGGED.encode())[1]
    lines = TAGGED.split("\n")
    lines[2] = lines[2].replace("\t_\t_\t_\t_", "\tz\tanything at all\t_\t_")
    lines[3] = lines[3].replace("\t_\t_\t_\t_", "\t7\troot\t_\t_")
    assert call("-i", "conllu", data="\n".join(lines).encode()) == (0, parsed, "")


@pytest.mark.parametrize(
    ("conllu", "message"),
    [
        (WORD.replace("1\t", "x\t", 1) + "\n", 'line 1: expected word 1, got "x"'),
        (WORD.replace("1\t", "1.x\t", 1) + "\n", 'line 1: cannot read the ID "1.x"'),
        ("1-2" + WORD[1:] + "\n" + WORD + "\n", "line 1: a multiword token without all its words"),
        ("2-3" + WORD[1:] + "\n", "line 1: multiword token 2-3 does not start at word 1"),
        ("# newdoc\n", "line 1: a sentence without words"),
        (WORD + "\n# c\n", "line 2: a comment after token lines"),
        (
            "# text = Él\n" + WORD + "\n",
            'line 2: the form "Ella" does not match the text of the sentence',
        ),
        (
            "# text = Ella y\n" + WORD + "\n",
            "line 1: the text of the sentence holds characters that no token has",
        ),
    ],
)
def test_conllu_messages(conllu, message):
    # The messages of anySeg come with the line of the file
    code, _, err = call("-i", "conllu", data=conllu.encode())
    assert (code, err) == (1, f"essyntax: -: {message}\n")


def test_conllu_line_ends_and_pieces(parser):
    # The line ends CR and CRLF, as in text; lines broken by reading are the same
    expected = call("-i", "conllu", data=TAGGED.encode())[1]
    for end in ("\r", "\r\n"):
        assert call("-i", "conllu", data=TAGGED.replace("\n", end).encode()) == (0, expected, "")
    stdout = io.BytesIO()
    assert command.run(["-i", "conllu"], Chunks(TAGGED.encode(), 7), stdout, io.StringIO()) == 0
    assert stdout.getvalue().decode() == expected
    # A very long line without a line end is one error, without a quadratic joining
    code, _, err = call("-i", "conllu", data=b"x" * 3_000_000)
    assert (code, err) == (1, "essyntax: -: line 1: expected 10 tab-separated columns, got 1\n")


def test_read_error():
    # What was read before an error of reading is parsed
    class Failing(Chunks):
        def read(self, size):
            if not self.data:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return super().read(size)

    paragraph = b"El gato duerme.\n\n"
    data = (paragraph * command.CHUNK)[: 2 * command.CHUNK]
    stdout, stderr = io.BytesIO(), io.StringIO()
    assert command.run([], Failing(data, command.CHUNK), stdout, stderr) == 1
    assert stderr.getvalue() == f"essyntax: -: {os.strerror(errno.EIO)}\n"
    assert len(sentence_ids(stdout.getvalue().decode())) == len(data) // len(paragraph)


def test_crlf_split_between_reads():
    # A chunk of reading ends between CR and LF: there is no blank line in the middle of a sentence
    pieces: list[bytes] = []

    class Pieces(command.Input):
        def read(self, size=command.CHUNK, /):
            return pieces.pop(0) if pieces else b""

    def lines(*chunks):
        pieces.extend(chunks)
        reader = Pieces(io.BytesIO(), lambda: None)
        return [item for item in reader.lines() if item is not None]

    assert lines(b"# a\r", b"\n1\r", b"\r\n2\r", b"\n\r\n", b"3\r") == [
        (1, "# a"),
        (2, "1"),
        (3, ""),
        (4, "2"),
        (5, ""),
        (6, "3"),
    ]
    # A held CR followed by the last line without a line end
    assert lines(b"1\r", b"2") == [(1, "1"), (2, "2")]


def test_encoding(tmp_path):
    damaged = "La niña lee.\n\n".encode() + b"\xff el gato\n"
    code, out, err = call(data=damaged)
    assert code == 1
    assert "�" in out and "gato" in out
    assert err == "essyntax: -: line 3: not UTF-8, the wrong bytes are replaced with U+FFFD\n"
    # A file in Latin-1 with ASCII at the start (subtitles) is not parsed, not even in part
    subtitles = tmp_path / "latin1.srt"
    subtitles.write_bytes("1\n00:00:01,000 --> 00:00:02,000\nLa niña lee\n".encode("latin-1"))
    assert call(str(subtitles)) == (
        1,
        "",
        f"essyntax: {subtitles}: the file is not in UTF-8 (line 3)\n",
    )
    # A line of Latin-1 after the first chunks of a file: the paragraphs read before it are parsed
    late = "El gato duerme.\n\n" * 4500 + "La niña lee.\n"
    code, out, err = call(data=late.encode("latin-1"))
    assert (code, err) == (1, "essyntax: -: the file is not in UTF-8 (line 9001)\n")
    assert len(sentence_ids(out)) > 3800
    assert (
        call(data="El gato duerme\n".encode("utf-16"))[2]
        == "essyntax: -: the file is not in UTF-8 (line 1)\n"
    )
    assert call(data=b"A\r\nB\x00\n")[2] == "essyntax: -: the file is not in UTF-8 (line 2)\n"
    # After a line of UTF-8 a NUL is part of the text, and wrong bytes in CoNLL-U are replaced too
    assert call(data="Niño\nB\x00\n".encode())[0] == 0
    conllu = (
        (TAGGED + "1\tNi\xffo\t_\tNOUN\t_\t_\t_\t_\t_\t_\n\n")
        .encode()
        .replace(b"\xc3\xbf", b"\xff")
    )
    code, out, err = call("-i", "conllu", data=conllu)
    assert (code, err) == (
        1,
        "essyntax: -: line 7: not UTF-8, the wrong bytes are replaced with U+FFFD\n",
    )
    assert "Ni�o" in out
    # A line with wrong bytes in a later chunk of a file with UTF-8 at the start
    text = ("La niña lee.\n\n" + "El gato duerme.\n\n" * 4500).encode()
    code, out, err = call(data=text + b"\xff\n\nEl gato duerme.\n")
    assert (code, len(sentence_ids(out))) == (1, 4503)
    assert err == "essyntax: -: line 9003: not UTF-8, the wrong bytes are replaced with U+FFFD\n"
    # A BOM at the start of the input is not a part of its first line
    parsed = call("-i", "conllu", data=TAGGED.encode())[1]
    assert call("-i", "conllu", data=("\ufeff" + TAGGED).encode()) == (0, parsed, "")
    # A BOM inside joined input is an error of its sentence, also after a wrong one
    assert call("-i", "conllu", data=(TAGGED + "\ufeff" + TAGGED).encode())[0::2] == (
        1,
        "essyntax: -: line 7: expected 10 tab-separated columns, got 1\n",
    )
    wrong = TAGGED.replace("3\tlee", "4\tlee")
    assert call("-i", "conllu", data=(wrong + "\ufeff" + TAGGED).encode())[2] == (
        'essyntax: -: line 5: expected word 3, got "4"\n'
        "essyntax: -: line 7: expected 10 tab-separated columns, got 1\n"
    )


def test_files(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text(TEXT, encoding="utf-8")
    code, out, err = call(str(tmp_path / "ningún.txt"), str(tmp_path), str(path))
    assert code == 1
    assert sentence_ids(out) == [1, 2, 3]
    assert err == (
        f"essyntax: {tmp_path / 'ningún.txt'}: no such file\n"
        f"essyntax: {tmp_path}: is a directory\n"
    )
    # After "--" a name with a dash is a file
    dashed = tmp_path / "-text.txt"
    dashed.write_text(TEXT, encoding="utf-8")
    code, out, _ = call("--", str(dashed), data=b"")
    assert code == 0 and sentence_ids(out) == [1, 2, 3]
    assert call("-", data=TEXT.encode())[1] == out


def test_output_file(tmp_path):
    path, output = tmp_path / "text.txt", tmp_path / "text.conllu"
    path.write_text(TEXT, encoding="utf-8")
    assert call("-o", str(output), str(path)) == (0, "", "")
    assert output.read_text(encoding="utf-8") == call(str(path))[1]
    assert call("--output", "-", str(path))[1] == output.read_text(encoding="utf-8")
    # An output file that would overwrite an input or the model is not created
    message = f"essyntax: {path}: the output file is an input file or the model file\n"
    assert call("-o", str(path), str(path)) == (1, "", message)
    model = tmp_path / "model.bin"
    shutil.copy(ROOT / "data" / "es-syntax.bin", model)
    assert call("-m", str(model), "-o", str(model), str(path))[0] == 1
    assert path.read_text(encoding="utf-8") == TEXT
    assert call("-o", str(tmp_path), str(path)) == (
        1,
        "",
        f"essyntax: {tmp_path}: is a directory\n",
    )
    if sys.platform != "win32":
        # The standard input from the output file
        with path.open("rb") as stdin:
            result = subprocess.run(
                [sys.executable, "-m", "essyntax", "-o", str(path)],
                stdin=stdin,
                capture_output=True,
                check=False,
            )
        assert result.returncode == 1
        assert path.read_text(encoding="utf-8") == TEXT
        # The input /dev/stdin: on macOS stat of this path is a file of devfs, not the redirected file
        for name in ("/dev/stdin", "/dev/fd/0"):
            with path.open("rb") as stdin:
                result = subprocess.run(
                    [sys.executable, "-m", "essyntax", "-o", str(path), name],
                    stdin=stdin,
                    capture_output=True,
                    check=False,
                )
            assert result.returncode == 1, name
            assert path.read_text(encoding="utf-8") == TEXT
        # The standard output appended to an input file
        with path.open("ab") as stdout:
            result = subprocess.run(
                [sys.executable, "-m", "essyntax", str(path)],
                stdout=stdout,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
        assert result.returncode == 1
        assert (
            result.stderr == b"essyntax: the standard output is an input file or the model file\n"
        )
        assert path.read_text(encoding="utf-8") == TEXT


def test_closed_stdout(tmp_path, monkeypatch):
    # A closed standard output (>&-) is an error, as nothing would be written
    path = tmp_path / "text.conllu"
    for args in ([], ["-V"]):
        stderr = io.StringIO()
        assert command.run(args, io.BytesIO(TEXT.encode()), None, stderr) == 1
        assert stderr.getvalue() == "essyntax: the standard output is closed\n"
    stderr = io.StringIO()
    assert command.run(["-o", str(path)], io.BytesIO(TEXT.encode()), None, stderr) == 0
    assert path.read_text(encoding="utf-8") == call(data=TEXT.encode())[1]
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw, encoding="utf-8"))
    monkeypatch.setattr(sys, "argv", ["essyntax", "-V"])
    with pytest.raises(SystemExit) as exit_info:
        command.main()
    assert exit_info.value.code == 1
    assert raw.getvalue() == b"essyntax: the standard output is closed\n"


def test_model_option(tmp_path, monkeypatch):
    model = tmp_path / "model.bin"
    shutil.copy(ROOT / "data" / "es-syntax.bin", model)
    assert call("--model", str(model), data=TEXT.encode())[1] == call(data=TEXT.encode())[1]
    model.write_bytes(b"not a model")
    code, out, err = call("-m", str(model), data=TEXT.encode())
    assert (code, out) == (1, "")
    assert err.startswith(f"essyntax: {model}: ")
    # A model that cannot be opened is as the input files: the path as given and the reason
    missing = tmp_path / "ningún.bin"
    assert call("-m", str(missing)) == (1, "", f"essyntax: {missing}: no such file\n")
    assert call("-m", str(tmp_path)) == (1, "", f"essyntax: {tmp_path}: is a directory\n")
    # The paths are as given: relative ones and an empty one
    monkeypatch.chdir(tmp_path)
    for name in ("model.bin", "./model.bin"):
        code, _, err = call("-m", name)
        assert code == 1
        assert err.startswith(f"essyntax: {name}: wrong model format: ")
    assert call("-m", "./ningún.bin") == (1, "", "essyntax: ./ningún.bin: no such file\n")
    assert call("-m", "") == (1, "", "essyntax: : no such file\n")
    assert call("-o", "", data=TEXT.encode()) == (1, "", "essyntax: : no such file\n")
    message = "essyntax: ./ningún/x.conllu: no such file\n"
    assert call("-o", "./ningún/x.conllu", data=TEXT.encode()) == (1, "", message)
    assert call("./ningún.txt") == (1, "", "essyntax: ./ningún.txt: no such file\n")


def without_probs(conllu):
    """CoNLL-U without HeadProb and DeprelProb in MISC and the probabilities of the words in order"""
    lines, probs = [], []
    for line in conllu.split("\n"):
        fields = line.split("\t")
        if len(fields) == 10 and fields[0].isdigit():
            values = fields[9].split("|")
            assert "_" not in values, line
            head, deprel = values[-2:]
            assert re.fullmatch(r"HeadProb=[01]\.\d{4}", head), line
            assert re.fullmatch(r"DeprelProb=[01]\.\d{4}", deprel), line
            probs.append((float(head.partition("=")[2]), float(deprel.partition("=")[2])))
            fields[9] = "|".join(values[:-2]) or "_"
            line = "\t".join(fields)
        lines.append(line)
    return "\n".join(lines), probs


def test_probs(parser, tmp_path):
    # The probabilities go to the MISC of every word after what is there; the rest is as without
    # them
    code, out, err = call("--probs", data=TEXT.encode())
    plain, probs = without_probs(out)
    assert (code, plain, err) == (0, call(data=TEXT.encode())[1], "")
    assert "SpaceAfter=No|HeadProb=" in out
    document = parser.parse_text(TEXT)
    expected = parser.annotate(document, probs=True)
    assert probs == [(round(head, 4), round(deprel, 4)) for head, deprel in expected]
    # A paragraph in pieces: the spaces after the last token of a piece keep its probabilities
    path = tmp_path / "lines.txt"
    path.write_text("  El niño lee un libro.\n" * 11000, encoding="utf-8")
    code, out, err = call("--probs", str(path))
    assert (code, without_probs(out)[0], err) == (0, call(str(path))[1], "")
    # The CoNLL-U input; a wrong sentence is as it is, without probabilities
    bad = WORD + "\n2\tduerme\n\n"
    code, out, _ = call("-i", "conllu", "--probs", data=(TAGGED + bad + TAGGED).encode())
    plain, probs = without_probs(out.replace(bad, ""))
    assert (code, plain) == (1, call("-i", "conllu", data=(TAGGED * 2).encode())[1])
    assert bad in out and len(probs) == 6
    # Parsing the output again replaces the probabilities, as the heads and the relations, and
    # without --probs removes them
    probs_out = call("--probs", data=TEXT.encode())[1]
    assert call("-i", "conllu", "--probs", data=probs_out.encode()) == (0, probs_out, "")
    assert (
        call("-i", "conllu", data=probs_out.encode())[1]
        == call("-i", "conllu", data=call(data=TEXT.encode())[1].encode())[1]
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--format", "xml"], "unknown option --format"),
        (["--probs=1"], "unknown option --probs=1"),
        (["-i", "tokens"], "unknown input tokens, expected one of: text, conllu"),
        (["--model"], "option --model needs a value"),
        (["-hx"], "unknown option -hx"),
        (["--version=1"], "unknown option --version=1"),
    ],
)
def test_usage_errors(args, message):
    assert call(*args) == (2, "", f"essyntax: {message}\nHelp: essyntax --help\n")


def test_help_and_version():
    code, out, _ = call("--help")
    assert code == 0 and out.startswith("essyntax - dependency parsing of Spanish text")
    assert call("-h")[1] == out
    versions = f"anyseg {anyseg.__version__}, esmorph {esmorph.__version__}"
    assert call("-V") == (0, f"essyntax {essyntax.__version__} ({versions})\n", "")


class Closed(io.BytesIO):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def write(self, data):
        raise self.error


def test_write_errors():
    stderr = io.StringIO()
    assert command.run([], io.BytesIO(TEXT.encode()), Closed(BrokenPipeError()), stderr) == 0
    assert command.run(["-V"], None, Closed(BrokenPipeError()), stderr) == 0
    assert stderr.getvalue() == ""
    assert command.run([], io.BytesIO(TEXT.encode()), Closed(OSError(28, "No space")), stderr) == 1
    assert stderr.getvalue() == "essyntax: write error: [Errno 28] No space\n"
    # Wrong sentences before the output is closed: exit code 1, as without closing
    stderr = io.StringIO()
    wrong = TAGGED.replace("3\tlee", "4\tlee")
    data = (wrong + TAGGED).encode()
    assert command.run(["-i", "conllu"], io.BytesIO(data), Closed(BrokenPipeError()), stderr) == 1
    assert stderr.getvalue() == 'essyntax: -: line 5: expected word 3, got "4"\n'
    # Wrong bytes before the output is closed - too
    stderr = io.StringIO()
    data = "Niño duerme.\n\n".encode() + b"\xff\n\n" + TEXT.encode() * 3000
    assert command.run([], io.BytesIO(data), Closed(BrokenPipeError()), stderr) == 1
    assert (
        stderr.getvalue()
        == "essyntax: -: line 3: not UTF-8, the wrong bytes are replaced with U+FFFD\n"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="no limit on the size of a file")
def test_write_error_at_exit(tmp_path):
    # What is left in the buffer after an error of writing is not written again when Python exits
    import resource

    def limit():
        resource.setrlimit(resource.RLIMIT_FSIZE, (100, 100))

    with (tmp_path / "out.conllu").open("wb") as stdout:
        result = subprocess.run(
            # -B: with the limit Python could write a part of a .pyc file
            [sys.executable, "-B", "-m", "essyntax"],
            input=TEXT.encode(),
            stdout=stdout,
            stderr=subprocess.PIPE,
            preexec_fn=limit,
            check=False,
        )
    message = f"essyntax: write error: [Errno {errno.EFBIG}] {os.strerror(errno.EFBIG)}\n"
    assert (result.returncode, result.stderr.decode()) == (1, message)


def test_closed_pipe(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text(TEXT * 3000, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "essyntax", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None and process.stderr is not None
    assert process.stdout.readline().decode() == "# newdoc\n"
    process.stdout.close()
    assert process.wait(timeout=60) == 0
    assert process.stderr.read() == b""


@pytest.mark.parametrize(
    ("args", "paragraph"), [([], "Somos amigos\n\n"), (["-i", "conllu"], WORD + "\n\n")]
)
def test_paragraph_by_paragraph(args, paragraph):
    # The command answers every paragraph without waiting for the end of the input: it can be kept
    # open
    process = subprocess.Popen(
        [sys.executable, "-m", "essyntax", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    assert process.stdin is not None and process.stdout is not None
    stdout = process.stdout
    try:
        for _ in range(2):
            process.stdin.write(paragraph)
            process.stdin.flush()
            lines: list[str] = []

            def read(out: list[str] = lines) -> None:
                while not out or out[-1] not in {"\n", ""}:
                    out.append(stdout.readline())

            reader = threading.Thread(target=read)
            reader.start()
            reader.join(timeout=60)
            assert lines[-1] == "\n" and lines[-2].split("\t")[1] in {"amigos", "Ella"}
    finally:
        process.stdin.close()
        process.wait(timeout=60)


def test_console_script():
    script = shutil.which("essyntax", path=str(Path(sys.executable).parent))
    assert script is not None
    result = subprocess.run([script, "-V"], capture_output=True, encoding="utf-8", check=False)
    assert result.stdout.startswith(f"essyntax {essyntax.__version__} (")


def test_main_in_process(tmp_path, monkeypatch, capfd):
    path = tmp_path / "text.txt"
    path.write_text(TEXT, encoding="utf-8")
    handlers = []
    monkeypatch.setattr(signal, "signal", lambda *args: handlers.append(args))
    monkeypatch.setattr(sys, "argv", ["essyntax", str(path)])
    with pytest.raises(SystemExit) as exit_info:
        command.main()
    assert exit_info.value.code == 0
    assert handlers[0] == (signal.SIGINT, signal.SIG_DFL)
    assert capfd.readouterr().out.startswith("# newdoc\n# newpar\n# sent_id = 1\n")
    # An ignored SIGINT stays ignored
    handlers.clear()
    monkeypatch.setattr(signal, "getsignal", lambda _: signal.SIG_IGN)
    with pytest.raises(SystemExit):
        command.main()
    assert handlers == []


def test_messages_in_utf8(tmp_path, monkeypatch):
    # The stream of errors is not a console: the messages are in UTF-8, not in the encoding of the
    # stream of Python
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(raw, encoding="ascii"))
    monkeypatch.setattr(sys, "argv", ["essyntax", str(tmp_path / "ningún.txt")])
    with pytest.raises(SystemExit) as exit_info:
        command.main()
    assert exit_info.value.code == 1
    assert raw.getvalue().decode() == f"essyntax: {tmp_path / 'ningún.txt'}: no such file\n"
    # The wrapper does not close the stream of errors of Python
    sys.stderr.write("open")


def test_closed_stderr(tmp_path, monkeypatch):
    # A closed stream of errors: there is nowhere to write a message, the exit code is the same
    raw = io.BytesIO()
    closed = io.TextIOWrapper(raw)
    raw.close()
    monkeypatch.setattr(sys, "stderr", closed)
    monkeypatch.setattr(sys, "argv", ["essyntax", str(tmp_path / "ningún.txt")])
    with pytest.raises(SystemExit) as exit_info:
        command.main()
    assert exit_info.value.code == 1


def test_subprocess_smoke():
    result = run("-i", "conllu", data=TAGGED.encode())
    assert (result.returncode, result.stderr) == (0, b"")
    heads = [line.split("\t")[6] for line in result.stdout.decode().splitlines()[2:5]]
    assert heads.count("0") == 1
