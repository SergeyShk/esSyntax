# Comparison

From raw text esSyntax parses more accurately than spaCy, its transformer model included, and UDPipe 1 on all four test sets: by 3.0-7.1 LAS points than spaCy `es_dep_news_trf` and by 6.1-13.1 than the others. It is level with the default Stanza model on AnCora and COSER and behind it on GSD and PUD, whose conventions that model learns from GSD; it is ahead of the AnCora model of Stanza on GSD and PUD and behind it by 1.1-1.4 points on AnCora and COSER; Stanza accurate, with a transformer, is ahead on all four sets. At the same time esSyntax parses 31 thousand words per second in one thread together with the esMorph tags - 7-12 % slower than the spaCy models without a transformer, 23 times faster than spaCy `es_dep_news_trf` and 28 times faster than Stanza - loads in 0.04 s and needs 133 MB of memory, 5.6 times less than the smallest spaCy model.

## Quality { #quality }

The gold standard is the test parts of the [UD Spanish AnCora](https://github.com/UniversalDependencies/UD_Spanish-AnCora), [GSD](https://github.com/UniversalDependencies/UD_Spanish-GSD), [PUD](https://github.com/UniversalDependencies/UD_Spanish-PUD) and [COSER](https://github.com/UniversalDependencies/UD_Spanish-COSER) treebanks from the UD 2.19 release: news, web texts, news and Wikipedia sentences translated from other languages, and rural speech. The scores are those of the official [CoNLL 2018](https://universaldependencies.org/conll18/evaluation.html) evaluation script: UAS is the share of words with the right head, LAS - with the right head and relation (without its subtype); punctuation is counted. The treebanks follow different conventions, so systems should be compared on the same set rather than sets against each other.

What the models are trained on:

- esSyntax - the training parts of AnCora and GSD, and it parses in the conventions of AnCora;
- spaCy `es_core_news_sm`, `es_core_news_md`, `es_core_news_lg` and the transformer model `es_dep_news_trf` - AnCora;
- Stanza (the `default` package) and Stanza accurate (`default_accurate`, with the bertin-roberta-base-spanish transformer) - AnCora and GSD;
- Stanza ancora (the `ancora` package) - AnCora;
- UDPipe 1 - AnCora of UD 2.5.

AnCora is the home set of every system. PUD and GSD were both annotated by Google with the same guidelines, so the models that learn the conventions of GSD, Stanza and Stanza accurate, are ahead on PUD too. COSER, transcribed rural speech, is new to all of them. UDPipe 2, a web service, and trankit are not compared.

### Raw text { #raw }

Every system splits the text into sentences, tokens and words itself, as it works for the user; esSyntax does it with `parse_text` (anySeg and esMorph). UAS / LAS, %:

| System | AnCora | GSD | PUD | COSER |
| :----- | -----: | --: | --: | ----: |
| esSyntax | 92.05 / 89.46 | 87.51 / 81.57 | 89.80 / 82.35 | 73.94 / 65.70 |
| spaCy es_core_news_sm | 84.07 / 79.77 | 77.96 / 70.48 | 81.90 / 72.82 | 68.08 / 59.24 |
| spaCy es_core_news_md | 84.73 / 80.63 | 78.46 / 71.23 | 82.45 / 73.63 | 68.07 / 59.64 |
| spaCy es_core_news_lg | 84.81 / 80.84 | 78.15 / 70.99 | 82.73 / 73.83 | 66.53 / 58.37 |
| spaCy es_dep_news_trf | 88.46 / 85.01 | 81.40 / 74.45 | 84.84 / 75.85 | 71.22 / 62.73 |
| Stanza | 91.88 / 89.31 | 89.32 / 84.85 | 90.45 / 83.98 | 73.53 / 65.67 |
| Stanza ancora | 92.92 / **90.90** | 86.12 / 80.20 | 89.30 / 81.41 | 73.90 / **66.76** |
| Stanza accurate | 93.05 / 90.75 | 90.85 / **86.94** | 91.38 / **85.16** | 74.37 / 66.56 |
| UDPipe 1 | 84.12 / 78.73 | 77.28 / 68.48 | 82.15 / 72.19 | 67.10 / 58.24 |

An error in the words or sentences carries over to the parse. spaCy does not split `del`, `al` and a verb with its clitics into words, and UDPipe 1 splits only some of them: from the gold words to raw text they lose 2.1-4.2 LAS points, while esSyntax and Stanza lose 0.1-0.8 outside COSER. COSER is transcribed speech without paragraphs, and on it every system finds the sentence boundaries worst.

??? note "Words and sentences"

    Words / sentences F1, %:

    | System | AnCora | GSD | PUD | COSER |
    | :----- | -----: | --: | --: | ----: |
    | esSyntax (anySeg and esMorph) | 99.93 / 98.66 | 99.90 / 90.97 | 99.77 / 98.80 | 99.76 / 83.82 |
    | spaCy es_core_news_sm | 96.60 / 97.70 | 96.39 / 88.14 | 96.60 / 97.34 | 98.41 / 82.65 |
    | spaCy es_core_news_md | 96.60 / 97.42 | 96.39 / 86.99 | 96.60 / 96.89 | 98.41 / 81.26 |
    | spaCy es_core_news_lg | 96.60 / 97.33 | 96.39 / 87.85 | 96.60 / 96.89 | 98.41 / 79.88 |
    | spaCy es_dep_news_trf | 96.60 / 98.96 | 96.39 / 95.62 | 96.60 / 99.20 | 98.41 / 89.47 |
    | Stanza | 99.95 / 98.78 | 99.81 / 93.44 | 99.66 / 98.20 | 99.54 / 79.21 |
    | Stanza ancora | 99.97 / 98.95 | 99.72 / 90.62 | 99.73 / 98.45 | 99.62 / 83.38 |
    | Stanza accurate | 99.95 / 98.34 | 99.79 / 93.67 | 99.65 / 98.35 | 99.53 / 80.12 |
    | UDPipe 1 | 97.12 / 98.32 | 96.83 / 89.18 | 96.96 / 97.60 | 98.66 / 73.99 |

### Gold words { #words }

The systems get the gold words and sentences, with `del` as `de` and `el` and a verb apart from its clitics, and tag them themselves (esSyntax with the esMorph tags in context): this shows the parse without the errors of splitting. UAS / LAS, %:

| System | AnCora | GSD | PUD | COSER |
| :----- | -----: | --: | --: | ----: |
| esSyntax | 92.26 / 89.65 | 88.26 / 82.29 | 90.12 / 82.64 | 75.63 / 67.25 |
| spaCy es_core_news_sm | 87.64 / 82.93 | 82.24 / 74.35 | 85.34 / 75.79 | 71.00 / 61.79 |
| spaCy es_core_news_md | 88.34 / 83.91 | 82.67 / 74.90 | 85.87 / 76.64 | 71.01 / 62.24 |
| spaCy es_core_news_lg | 88.40 / 84.14 | 82.59 / 74.96 | 86.24 / 76.90 | 70.25 / 61.59 |
| spaCy es_dep_news_trf | 92.33 / 88.57 | 85.87 / 78.42 | 88.30 / 78.82 | 73.62 / 64.83 |
| Stanza | 92.02 / 89.44 | 89.98 / 85.45 | 90.85 / 84.34 | 75.99 / 67.92 |
| Stanza ancora | 93.02 / **91.00** | 87.02 / 80.98 | 89.59 / 81.64 | 75.98 / 68.67 |
| Stanza accurate | 93.19 / 90.89 | 91.52 / **87.57** | 91.76 / **85.48** | 77.00 / **68.81** |
| UDPipe 1 | 86.91 / 81.39 | 81.08 / 71.96 | 84.97 / 75.03 | 71.70 / 62.41 |

Every system tags the words with its own tagger, as it does for the user. The parsers of Stanza also read the fine-grained AnCora tags (XPOS) of its tagger, which esMorph does not give, so the systems are not compared on the same morphology.

## Speed { #speed }

Parsing the gold words of AnCora test (53,622 words) in one thread, the best of six runs (two in each of three rounds over all the systems) without loading; esSyntax together with the esMorph tags. Loading is the import and the creation of the parser with the parse of the first sentence, the shortest of the rounds; memory is the peak of the process.

| System | Words/s | Loading, s | Memory, MB |
| :----- | ------: | ---------: | ---------: |
| esSyntax | 30,885 | **0.04** | **133** |
| spaCy es_core_news_sm | **35,269** | 2.13 | 742 |
| spaCy es_core_news_md | 33,454 | 1.79 | 960 |
| spaCy es_core_news_lg | 33,036 | 1.92 | 1,508 |
| spaCy es_dep_news_trf | 1,344 | 2.22 | 2,878 |
| Stanza | 1,114 | 2.80 | 3,503 |
| Stanza ancora | 1,113 | 2.77 | 3,312 |
| Stanza accurate | 429 | 4.01 | 4,411 |
| UDPipe 1 | 6,054 | 0.85 | 241 |

spaCy gets the words as a ready `Doc`, esSyntax as an anySeg document, and both tag them before parsing. Stanza accurate was measured on the first 20,034 words. The peak memory depends on the amount of text per call: the other systems got the whole AnCora test in one call, so the memory of Stanza accurate does not compare with theirs. The peak of the systems on torch also varies between the measurements: that of Stanza and Stanza ancora was from 3.3 to 5.6 GB. The computer is an Apple M3 Pro with macOS 26 and other applications running; every pair of runs started at a 1-minute load average below 4.

## How to reproduce { #reproduce }

The script `scripts/compare.py` downloads the test parts of the treebanks, the CoNLL 2018 evaluation script and the models of the other systems with their SHA-256 checked (the Stanza models with its own downloader, then the checksums of their files), parses the sets with every system and computes the scores, measures speed, loading and memory in a separate process for every system, and writes the tables. The raw text of a set is the text of its sentences by paragraphs; GSD and COSER have no paragraphs and are one text each. The versions of the packages are pinned in `scripts/compare.py.lock`; esSyntax comes from a wheel built from the repository, and esMorph and anySeg are pinned in the command (their versions go into the results):

``` bash
rm -rf target/compare/wheels
uvx maturin@1.15.0 build --release --locked -o target/compare/wheels
uvx uv@0.13.5 run --with target/compare/wheels/essyntax-*.whl --with esmorph==0.8.0 --with anyseg==0.7.0 \
    scripts/compare.py target/compare
```

Versions: Python 3.11, esMorph 0.8.0, anySeg 0.7.0, spaCy 3.8.16 with the models 3.8.0 without NER, Stanza 1.15.0 with its models 1.15.0 on the CPU (torch 2.14.1, transformers 4.57.6), UDPipe 1.4.0.1 with the `spanish-ancora-ud-2.5-191206` model.
