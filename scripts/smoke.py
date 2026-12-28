"""
Check of the installed package before publishing: parsing of text, the tags of esMorph and the
command essyntax

Run as `python scripts/smoke.py [version]`; from the `scripts` directory the package is the installed
one, not the sources of the repository.
"""

import shutil
import subprocess
import sys
import sysconfig
import unicodedata
from pathlib import Path

import anyseg
import esmorph

import essyntax

assert "site-packages" in essyntax.__file__, essyntax.__file__
# In Python without the GIL importing the module must not enable the GIL again
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    assert not sys._is_gil_enabled()
if len(sys.argv) > 1:
    assert essyntax.__version__ == sys.argv[1], (essyntax.__version__, sys.argv[1])
# The model of the package and the way from text through the installed anyseg and esmorph
document = essyntax.Parser().parse_text("La niña lee un libro.")
parse = [(word.head, word.deprel) for word in document.words]
expected = [(2, "det"), (3, "nsubj"), (0, "root"), (5, "det"), (3, "obj"), (3, "punct")]
assert parse == expected, parse
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    assert not sys._is_gil_enabled()
# The tags of the installed esMorph are those the model is trained on: data/check.conllu has the
# training tags. The package takes new 0.x versions of esMorph, and the tests of the repository see
# only the one pinned in uv.lock
check = Path(__file__).parents[1] / "data" / "check.conllu"
(document,) = anyseg.read_conllu(check.read_text(encoding="utf-8"))
names = ("upos", "feats", "lemma")
trained = [document.column(name) for name in names]
tagged = esmorph.Analyzer().annotate(document)


def key(value: str | None) -> str:
    """A value as the model reads it: the case and the Unicode form of a lemma do not matter"""
    return unicodedata.normalize("NFC", value or "_").lower()


for name, before in zip(names, trained, strict=True):
    after = tagged.column(name)
    differ = sum(key(a) != key(b) for a, b in zip(before, after, strict=True))
    assert len(before) > 4000 and differ <= len(before) * 0.005, (
        esmorph.__version__,
        name,
        len(before),
        differ,
    )


def case(value: str | None) -> str | None:
    """The case of a word by its features in the CoNLL-U notation"""
    pairs = (pair.partition("=") for pair in (value or "").split("|"))
    return next((case for name, _, case in pairs if name == "Case"), None)


# The relation of a clitic follows its case: a shift in the case of the pronouns, a small share of
# the words, is caught on its own
pronouns = [
    (before, after)
    for word, before, after in zip(trained[0], trained[1], tagged.column("feats"), strict=True)
    if word == "PRON" and case(before)
]
case_diff = sum(case(before) != case(after) for before, after in pronouns)
assert len(pronouns) > 100 and case_diff <= 2, (esmorph.__version__, len(pronouns), case_diff)
# The command: as a module and as the console script next to the interpreter
result = subprocess.run(
    [sys.executable, "-m", "essyntax"],
    input="Voy al cine.\n",
    capture_output=True,
    encoding="utf-8",
    check=True,
)
assert "2-3\tal\t" in result.stdout and "1\tVoy\tir\tVERB" in result.stdout, result
assert "\t0\troot\t" in result.stdout, result
script = shutil.which("essyntax", path=str(Path(sys.executable).parent))
assert script is not None, Path(sys.executable).parent
result = subprocess.run([script, "-V"], capture_output=True, encoding="utf-8", check=True)
assert result.stdout.startswith(f"essyntax {essyntax.__version__} ("), result
print(f"essyntax {essyntax.__version__}")
