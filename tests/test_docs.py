"""Every English page of the documentation has a Spanish twin with the same headings, anchors and links;
the signatures, tables and options on the pages match the code, and the examples of the pages and of
README give the shown results"""

import ast
import contextlib
import doctest
import inspect
import io
import re
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from essyntax import Parser

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
READMES = [ROOT / "README.md", ROOT / "README.es.md"]
ALL_PAGES = sorted(DOCS.rglob("*.md"))
PAGES = [path for path in ALL_PAGES if not path.name.endswith(".es.md")]
# The block of a signature: ``` {.python .signature} with one call in one line
SIGNATURE = re.compile(r"^``` \{\.python \.signature\}\n(\w+)\((.*)\)\n```$", re.MULTILINE)
# The tabs of the code and of its result; an example that does not match is found by the start of its tab
CODE_TAB = re.compile(r'=== "(?:Code|Código)"')
EXAMPLES = re.compile(
    CODE_TAB.pattern + r"\n\n    ``` python\n(.*?)    ```\n\n"
    r'=== "(?:Result|Resultado)"\n\n    ```\n(.*?)    ```',
    re.DOTALL,
)
# A command that takes its input from echo or printf, and the block of what it writes
COMMAND = re.compile(r"^((?:echo|printf) [^\n]*\| essyntax[^\n]*)$", re.MULTILINE)
COMMANDS = re.compile(COMMAND.pattern + r"\n```\n\n```\n(.*?)\n```", re.MULTILINE | re.DOTALL)
# The rows of the tables: a property; a parameter with its default, "-" if it is required; an option.
# A bar inside a cell is escaped
CELL = r" (?:[^|\\]|\\.)+ "
PROPERTY_ROW = re.compile(rf"^\| `(\w+)` \|{CELL}\|{CELL}\|$", re.MULTILINE)
PARAMETER_ROW = re.compile(rf"^\| `(\w+)` \|{CELL}\| (?:-|`([^`|]+)`) \|{CELL}\|$", re.MULTILINE)
OPTION_ROW = re.compile(r"^\| (?:`(-\w)`, )?`(--[\w-]+)` \|", re.MULTILINE)
USAGE_OPTION = re.compile(r"^  (?:(-\w), |    )(--[\w-]+)", re.MULTILINE)
# The class and its methods
TARGETS = {"Parser": Parser} | {
    name: value
    for name, value in vars(Parser).items()
    if callable(value) and not name.startswith("_")
}


def anchors(text: str) -> set[str]:
    return set(re.findall(r"\{ #([\w-]+) \}", text))


def links(text: str) -> set[str]:
    return set(re.findall(r"\]\(([^)#\s]+\.md)", text))


@pytest.mark.parametrize("page", PAGES, ids=[str(page.relative_to(DOCS)) for page in PAGES])
def test_spanish_page(page):
    spanish = page.with_name(page.name[:-3] + ".es.md")
    assert spanish.is_file(), f"missing Spanish version {spanish.relative_to(DOCS)}"
    english_text = page.read_text(encoding="utf-8")
    spanish_text = spanish.read_text(encoding="utf-8")
    assert anchors(spanish_text) == anchors(english_text)
    assert links(spanish_text) == links(english_text)
    assert english_text.count("\n## ") == spanish_text.count("\n## ")
    assert SIGNATURE.findall(spanish_text) == SIGNATURE.findall(english_text)


def test_no_orphan_spanish_pages():
    spanish = {path.relative_to(DOCS) for path in DOCS.rglob("*.es.md")}
    assert spanish == {page.relative_to(DOCS).with_suffix(".es.md") for page in PAGES}


def signature_text(target: object) -> str:
    """The parameters as the block of a signature has them: without self and the positional mark"""
    parts = []
    keyword_only = False
    for param in inspect.signature(target).parameters.values():
        if param.name == "self":
            continue
        if param.kind is param.KEYWORD_ONLY and not keyword_only:
            parts.append("*")
            keyword_only = True
        if param.default is param.empty:
            parts.append(param.name)
        else:
            parts.append(f"{param.name}={param.default!r}")
    return ", ".join(parts)


def test_signatures_match_the_code():
    written = SIGNATURE.findall((DOCS / "parser.md").read_text(encoding="utf-8"))
    assert dict(written) == {name: signature_text(target) for name, target in TARGETS.items()}


def parameter_rows(target: object) -> list[tuple[str, str]]:
    return [
        (name, "" if param.default is param.empty else repr(param.default))
        for name, param in inspect.signature(target).parameters.items()
        if name != "self"
    ]


@pytest.mark.parametrize("suffix", [".md", ".es.md"])
def test_tables_match_the_code(suffix):
    text = (DOCS / ("parser" + suffix)).read_text(encoding="utf-8")
    head, *sections = re.split(r"^### ", text, flags=re.MULTILINE)
    properties = {name for name, value in vars(Parser).items() if inspect.isdatadescriptor(value)}
    assert set(PROPERTY_ROW.findall(head)) == properties
    assert PARAMETER_ROW.findall(head) == parameter_rows(Parser)
    for section in sections:
        ((name, _),) = SIGNATURE.findall(section)
        assert PARAMETER_ROW.findall(section) == parameter_rows(TARGETS[name]), name


@pytest.mark.parametrize("suffix", [".md", ".es.md"])
def test_options_match_the_command(suffix):
    command = [sys.executable, "-X", "utf8", "-m", "essyntax", "--help"]
    usage = subprocess.run(command, capture_output=True, encoding="utf-8", check=True).stdout
    page = (DOCS / ("cli" + suffix)).read_text(encoding="utf-8")
    assert set(OPTION_ROW.findall(page)) == set(USAGE_OPTION.findall(usage))


def pages_with(pattern: re.Pattern[str]):
    pages = [
        page for page in ALL_PAGES + READMES if pattern.search(page.read_text(encoding="utf-8"))
    ]
    assert pages, pattern.pattern
    ids = [str(page.relative_to(ROOT)) for page in pages]
    return pytest.mark.parametrize("page", pages, ids=ids)


def run(code: str, namespace: dict) -> str:
    """What an example prints: the value of an expression as the interactive interpreter shows it"""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for node in ast.parse(code).body:
            exec(compile(ast.Interactive([node]), "<example>", "single"), namespace)
    return output.getvalue()


@pages_with(CODE_TAB)
def test_examples(page):
    text = page.read_text(encoding="utf-8")
    examples = EXAMPLES.findall(text)
    assert len(examples) == len(CODE_TAB.findall(text))
    namespace: dict = {}
    for code, result in examples:
        found = run(textwrap.dedent(code), namespace)
        # Long results are wrapped on the page
        assert "".join(found.split()) == "".join(result.split()), (code, found)


@pages_with(COMMAND)
def test_commands(page):
    text = page.read_text(encoding="utf-8")
    commands = COMMANDS.findall(text)
    assert len(commands) == len(COMMAND.findall(text))
    for command, shown in commands:
        source, sentence, pipe, program, *args = shlex.split(command)
        assert (pipe, program) == ("|", "essyntax"), command
        if source == "printf":
            sentence = sentence.replace("\\t", "\t").replace("\\n", "\n")
        done = subprocess.run(
            [sys.executable, "-m", "essyntax", *args], input=sentence.encode(), capture_output=True
        )
        # An example of an error shows the message
        assert (done.stderr or done.stdout).decode().strip() == shown, command


@pytest.mark.parametrize("readme", READMES, ids=lambda path: path.name)
def test_readme_example(readme):
    blocks = re.findall(r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), re.DOTALL)
    test = doctest.DocTestParser().get_doctest("\n".join(blocks), {}, readme.name, None, 0)
    output = io.StringIO()
    found = doctest.DocTestRunner().run(test, out=output.write)
    assert found.attempted > 0 and found.failed == 0, output.getvalue()
