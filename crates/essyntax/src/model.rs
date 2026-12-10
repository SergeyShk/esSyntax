//! Model: weights from the file and the forward pass - a BiLSTM over words with tags, a biaffine score
//! of heads, a linear score of relations by the pair "dependent - head".

use std::collections::HashMap;

use crate::Error;
use crate::format::{self, Entries, invalid};
use crate::kernels::{BATCH, Lstm, Matrix, Tiled, bilstm, bilstm_many, dot};
use crate::tree;

/// Number of endings of a word at the input: of length 1..=4 with the word-start mark "^"
pub(crate) const SUFFIXES: usize = 4;
/// Row of a table for an unknown string (row 0 is the padding, it takes no part in the sums)
const UNKNOWN: usize = 1;

/// Layer `out = LeakyReLU(W · in + b)` with a slope of 0.1
#[derive(Debug)]
struct Dense {
    weight: Tiled,
    bias: Vec<f32>,
    rows: usize,
}

impl Dense {
    fn read(
        entries: &mut Entries<'_>,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Self, Error> {
        Ok(Dense {
            weight: Tiled::new(&entries.matrix(&format!("{name}.weight"), rows, cols)?),
            bias: entries.vector(&format!("{name}.bias"), rows)?,
            rows,
        })
    }

    fn apply(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; count * self.rows];
        self.weight.apply_all(inputs, &self.bias, &mut out);
        // Without a branch the loop is vectorized
        for value in &mut out {
            *value = if *value < 0.0 { *value * 0.1 } else { *value };
        }
        out
    }
}

/// Table of embeddings: the number of a row by its key
#[derive(Debug)]
struct Table {
    index: HashMap<String, u32>,
    rows: Matrix,
}

impl Table {
    fn read(
        entries: &mut Entries<'_>,
        strings: &str,
        matrix: &str,
        cols: usize,
    ) -> Result<Self, Error> {
        let index = entries.index(strings, 2)?;
        let rows = entries.matrix(matrix, index.len() + 2, cols)?;
        Ok(Table { index, rows })
    }

    fn number(&self, key: &str) -> usize {
        self.number_or(key, UNKNOWN)
    }

    fn number_or(&self, key: &str, unknown: usize) -> usize {
        self.index
            .get(key)
            .map_or(unknown, |&number| number as usize)
    }

    fn row(&self, number: usize) -> &[f32] {
        &self.rows.data[number * self.rows.cols..(number + 1) * self.rows.cols]
    }
}

/// Word at the input of the model
pub(crate) struct Input<'a> {
    pub form: &'a str,
    pub lemma: Option<&'a str>,
    pub upos: &'a str,
    pub feats: &'a str,
}

/// Link of a word: the head (0 - the root), the number of the relation and their probabilities
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Link {
    pub head: usize,
    pub label: usize,
    pub head_prob: f32,
    pub label_prob: f32,
}

/// Links of the words of a sentence
pub(crate) type Parse = Vec<Link>;

#[derive(Debug)]
pub(crate) struct Model {
    hidden: usize,
    max_feats: usize,
    words: Option<Table>,
    /// Lemmas: a word without a lemma gets the unknown row
    lemmas: Option<Table>,
    suffixes: Table,
    upos: Table,
    /// Row of a part of speech unknown to the model at a word: `X`, if the vocabulary has it (the model
    /// sees the unknown row only at the root)
    unknown_upos: usize,
    feats: Table,
    lstm: Vec<[Lstm; 2]>,
    arc_dep: Dense,
    arc_head: Dense,
    rel_dep: Dense,
    rel_head: Dense,
    /// Biaffine score of heads: `u = W·dep + b`, the score of the head `j` is `u · head_j`
    arc: Tiled,
    arc_bias: Vec<f32>,
    arc_dim: usize,
    label: Tiled,
    label_bias: Vec<f32>,
    rel_dim: usize,
    /// Number of the relation `root`: only the word with head 0 has it, and that word has only it
    root: Option<usize>,
    pub relations: Vec<String>,
    pub sources: Option<String>,
    /// CRC32 of the file after the header
    pub checksum: u32,
}

impl Model {
    /// Weights from a model file: the format, the checksum and the sizes of all matrices are checked
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        let mut entries = format::read(data)?;
        let config = entries.numbers("config")?;
        let &[
            hidden,
            layers,
            word_dim,
            lemma_dim,
            suffix_dim,
            tag_dim,
            arc_dim,
            rel_dim,
            max_feats,
        ] = config.as_slice()
        else {
            return Err(invalid("config does not have 9 numbers"));
        };
        let [
            hidden,
            layers,
            word_dim,
            lemma_dim,
            suffix_dim,
            tag_dim,
            arc_dim,
            rel_dim,
            max_feats,
        ] = [
            hidden, layers, word_dim, lemma_dim, suffix_dim, tag_dim, arc_dim, rel_dim, max_feats,
        ]
        .map(|value| value as usize);
        if [hidden, suffix_dim, tag_dim, arc_dim, rel_dim]
            .iter()
            .any(|&value| value == 0 || value > 1024)
            || word_dim > 1024
            || lemma_dim > 1024
            || !(1..=4).contains(&layers)
            || !(1..=64).contains(&max_feats)
        {
            return Err(invalid("wrong sizes in config"));
        }
        let words = if word_dim > 0 {
            Some(Table::read(
                &mut entries,
                "vocab.words",
                "embed.word",
                word_dim,
            )?)
        } else {
            None
        };
        let lemmas = if lemma_dim > 0 {
            Some(Table::read(
                &mut entries,
                "vocab.lemmas",
                "embed.lemma",
                lemma_dim,
            )?)
        } else {
            None
        };
        let suffixes = Table::read(&mut entries, "vocab.suffixes", "embed.suffix", suffix_dim)?;
        let upos = Table::read(&mut entries, "vocab.upos", "embed.upos", tag_dim)?;
        let unknown_upos = upos.number("X");
        let feats = Table::read(&mut entries, "vocab.feats", "embed.feats", tag_dim)?;
        let mut lstm = Vec::with_capacity(layers);
        let mut din = word_dim + lemma_dim + SUFFIXES * suffix_dim + 2 * tag_dim;
        for layer in 0..layers {
            let mut cell = |direction: &str| -> Result<Lstm, Error> {
                let prefix = format!("lstm.{layer}.{direction}");
                Ok(Lstm {
                    input: Tiled::new(&entries.matrix(&format!("{prefix}.ih"), 4 * hidden, din)?),
                    hidden: Tiled::new(&entries.matrix(
                        &format!("{prefix}.hh"),
                        4 * hidden,
                        hidden,
                    )?),
                    bias: entries.vector(&format!("{prefix}.bias"), 4 * hidden)?,
                })
            };
            lstm.push([cell("forward")?, cell("backward")?]);
            din = 2 * hidden;
        }
        let arc_dep = Dense::read(&mut entries, "arc_dep", arc_dim, 2 * hidden)?;
        let arc_head = Dense::read(&mut entries, "arc_head", arc_dim, 2 * hidden)?;
        let rel_dep = Dense::read(&mut entries, "rel_dep", rel_dim, 2 * hidden)?;
        let rel_head = Dense::read(&mut entries, "rel_head", rel_dim, 2 * hidden)?;
        // The file has the matrix of the biaffine layer of PyTorch (a + 1) × a: the last row is the bias
        // of the dependent
        let biaffine = entries.matrix("arc.weight", arc_dim + 1, arc_dim)?;
        let mut transposed = vec![0.0f32; arc_dim * arc_dim];
        for row in 0..arc_dim {
            for col in 0..arc_dim {
                transposed[col * arc_dim + row] = biaffine.data[row * arc_dim + col];
            }
        }
        let arc_bias = biaffine.data[arc_dim * arc_dim..].to_vec();
        let arc = Tiled::new(&Matrix {
            rows: arc_dim,
            cols: arc_dim,
            data: transposed,
        });
        let relations: Vec<String> = entries
            .strings("relations")?
            .iter()
            .map(|text| (*text).to_owned())
            .collect();
        if relations.is_empty() {
            return Err(invalid("the list of relations is empty"));
        }
        let label = Tiled::new(&entries.matrix("label.weight", relations.len(), 2 * rel_dim)?);
        let label_bias = entries.vector("label.bias", relations.len())?;
        let root = relations.iter().position(|relation| relation == "root");
        let sources = entries.text("sources")?.map(str::to_owned);
        entries.finish()?;
        Ok(Model {
            hidden,
            max_feats,
            words,
            lemmas,
            suffixes,
            upos,
            unknown_upos,
            feats,
            lstm,
            arc_dep,
            arc_head,
            rel_dep,
            rel_head,
            arc,
            arc_bias,
            arc_dim,
            label,
            label_bias,
            rel_dim,
            root,
            relations,
            sources,
            checksum: format::checksum(data),
        })
    }

    fn input_dim(&self) -> usize {
        self.words.as_ref().map_or(0, |table| table.rows.cols)
            + self.lemmas.as_ref().map_or(0, |table| table.rows.cols)
            + SUFFIXES * self.suffixes.rows.cols
            + self.upos.rows.cols
            + self.feats.rows.cols
    }

    /// Input of the BiLSTM: the root (unknown rows, no features) and the words - `(n + 1) × din`; a lemma
    /// is looked up in its vocabulary as a form is
    pub(crate) fn embed(&self, words: &[Input<'_>]) -> Vec<f32> {
        let din = self.input_dim();
        let mut x = vec![0.0f32; (words.len() + 1) * din];
        let mut key = String::new();
        let mut row = |t: usize, word: Option<&Input<'_>>| {
            let mut out = &mut x[t * din..(t + 1) * din];
            let normal = word.map(|word| normalize(word.form));
            if let Some(table) = &self.words {
                let number = normal.as_deref().map_or(UNKNOWN, |form| table.number(form));
                let (head, rest) = std::mem::take(&mut out).split_at_mut(table.rows.cols);
                head.copy_from_slice(table.row(number));
                out = rest;
            }
            if let Some(table) = &self.lemmas {
                let lemma = word.and_then(|word| word.lemma);
                let number = lemma.map_or(UNKNOWN, |lemma| table.number(&normalize(lemma)));
                let (head, rest) = std::mem::take(&mut out).split_at_mut(table.rows.cols);
                head.copy_from_slice(table.row(number));
                out = rest;
            }
            let mut numbers = [UNKNOWN; SUFFIXES];
            if let Some(form) = normal.as_deref() {
                suffix_keys(form, &mut key, |k, key| {
                    numbers[k] = self.suffixes.number(key)
                });
            }
            for number in numbers {
                let (head, rest) = std::mem::take(&mut out).split_at_mut(self.suffixes.rows.cols);
                head.copy_from_slice(self.suffixes.row(number));
                out = rest;
            }
            let (head, rest) = std::mem::take(&mut out).split_at_mut(self.upos.rows.cols);
            head.copy_from_slice(self.upos.row(word.map_or(UNKNOWN, |word| {
                self.upos.number_or(word.upos, self.unknown_upos)
            })));
            if let Some(word) = word {
                for pair in feat_pairs(word.feats).take(self.max_feats) {
                    for (value, add) in rest.iter_mut().zip(self.feats.row(self.feats.number(pair)))
                    {
                        *value += add;
                    }
                }
            }
        };
        row(0, None);
        for (t, word) in words.iter().enumerate() {
            row(t + 1, Some(word));
        }
        x
    }

    /// Parse of up to `BATCH` non-empty sentences at once
    pub fn parse_group(&self, sentences: &[&[Input<'_>]]) -> Vec<Parse> {
        debug_assert!(!sentences.is_empty() && sentences.len() <= BATCH);
        let d = 2 * self.hidden;
        let lens: Vec<usize> = sentences.iter().map(|words| words.len() + 1).collect();
        let mut states: Vec<Vec<f32>> = sentences.iter().map(|words| self.embed(words)).collect();
        for layer in &self.lstm {
            states = if states.len() == 1 {
                vec![bilstm(layer, &states[0], lens[0], d)]
            } else {
                let inputs: Vec<&[f32]> = states.iter().map(Vec::as_slice).collect();
                bilstm_many(layer, &inputs, &lens, d)
            };
        }
        states
            .iter()
            .zip(&lens)
            .map(|(state, &n)| self.decode(state, n))
            .collect()
    }

    /// Heads and relations of one sentence by the output of the BiLSTM (`n` positions, 0 - the root)
    fn decode(&self, state: &[f32], n: usize) -> Parse {
        let (a, r) = (self.arc_dim, self.rel_dim);
        let dep = self.arc_dep.apply(state, n);
        let head = self.arc_head.apply(state, n);
        let mut u = vec![0.0f32; n * a];
        self.arc.apply_all(&dep, &self.arc_bias, &mut u);
        let score = |i: usize, j: usize| dot(&u[i * a..(i + 1) * a], &head[j * a..(j + 1) * a]);
        let (heads, head_probs) = tree::heads(n, &score);
        let rel_dep = self.rel_dep.apply(state, n);
        let rel_head = self.rel_head.apply(state, n);
        let mut pairs = vec![0.0f32; (n - 1) * 2 * r];
        for (i, pair) in pairs.chunks_exact_mut(2 * r).enumerate() {
            pair[..r].copy_from_slice(&rel_dep[(i + 1) * r..(i + 2) * r]);
            let h = heads[i + 1];
            pair[r..].copy_from_slice(&rel_head[h * r..(h + 1) * r]);
        }
        let labels = self.relations.len();
        let mut scores = vec![0.0f32; (n - 1) * labels];
        self.label.apply_all(&pairs, &self.label_bias, &mut scores);
        // Huge finite weights give infinite scores, and with them NaN in the probability of a relation
        scores
            .iter_mut()
            .for_each(|value| *value = tree::finite(*value));
        (1..n)
            .zip(scores.chunks_exact(labels))
            .map(|(i, row)| {
                // The root gets the relation root by the rule, not by the score
                let (label, label_prob) = match self.root {
                    Some(root) if heads[i] == 0 => (root, 1.0),
                    root => {
                        let label = best_label(row, root);
                        (label, label_prob(row, label, root))
                    }
                };
                Link {
                    head: heads[i],
                    label,
                    head_prob: head_probs[i],
                    label_prob,
                }
            })
            .collect()
    }
}

/// Probability of the relation `label` - softmax of the scores of the relations without `skip` (the
/// relation of the root at a word whose head is not the root)
fn label_prob(row: &[f32], label: usize, skip: Option<usize>) -> f32 {
    let values = || {
        (row.iter().enumerate())
            .filter(move |&(other, _)| Some(other) != skip || other == label)
            .map(|(_, &value)| f64::from(value))
    };
    let max = values().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = values().map(|value| (value - max).exp()).sum();
    ((f64::from(row[label]) - max).exp() / sum) as f32
}

/// Relation with the best score except `skip` (if there are no other relations, `skip`)
fn best_label(row: &[f32], skip: Option<usize>) -> usize {
    let mut best: Option<usize> = None;
    for (label, &value) in row.iter().enumerate() {
        if Some(label) != skip && best.is_none_or(|best| value > row[best]) {
            best = Some(label);
        }
    }
    best.or(skip).unwrap_or(0)
}

/// Form for the vocabulary of the model: lowercase letters, as esMorph reads a word - without
/// invisible characters, with the hyphen-minus for a hyphen of Unicode, the letters of a ligature
/// (U+FB01 is `fi`) and a combining mark of Spanish joined to its letter (`o` + U+0301 is `ó`, and so
/// is the dotless `ı` + U+0301 that a PDF of LaTeX gives for `í`)
fn normalize(form: &str) -> String {
    if form.is_ascii() || !form.chars().any(changes) {
        return form.to_lowercase();
    }
    let mut out = String::with_capacity(form.len());
    for c in form.chars() {
        if is_invisible(c) {
            continue;
        }
        if is_hyphen(c) {
            out.push('-');
            continue;
        }
        if let Some(letters) = ligature(c) {
            out.push_str(letters);
            continue;
        }
        match out.chars().next_back().and_then(|last| combined(last, c)) {
            Some(joined) => {
                out.pop();
                out.push(joined);
            }
            None => out.push(c),
        }
    }
    out.to_lowercase()
}

/// A character that the form loses or that changes: an invisible one, a hyphen of Unicode, a
/// ligature or a combining mark of Spanish
fn changes(c: char) -> bool {
    is_invisible(c) || is_hyphen(c) || ligature(c).is_some() || combined(' ', c).is_some()
}

/// Soft hyphen, zero width characters, marks of the direction of text, invisible operators, the
/// combining grapheme joiner and the byte order mark
fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{AD}'
            | '\u{34F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

/// The hyphen and the non-breaking hyphen of Unicode
fn is_hyphen(c: char) -> bool {
    matches!(c, '\u{2010}' | '\u{2011}')
}

/// The letters of a Latin ligature of Unicode, which text taken from a PDF often has
fn ligature(c: char) -> Option<&'static str> {
    match c {
        '\u{FB00}' => Some("ff"),
        '\u{FB01}' => Some("fi"),
        '\u{FB02}' => Some("fl"),
        '\u{FB03}' => Some("ffi"),
        '\u{FB04}' => Some("ffl"),
        '\u{FB05}' | '\u{FB06}' => Some("st"),
        _ => None,
    }
}

/// The letter of a base and a combining mark of Spanish; the base `' '` tells only the mark apart
fn combined(base: char, mark: char) -> Option<char> {
    let table: &[(char, char)] = match mark {
        '\u{301}' => &[
            ('a', 'á'),
            ('e', 'é'),
            ('i', 'í'),
            ('ı', 'í'),
            ('o', 'ó'),
            ('u', 'ú'),
            ('A', 'Á'),
            ('E', 'É'),
            ('I', 'Í'),
            ('O', 'Ó'),
            ('U', 'Ú'),
            (' ', ' '),
        ],
        '\u{303}' => &[('n', 'ñ'), ('N', 'Ñ'), (' ', ' ')],
        '\u{308}' => &[('u', 'ü'), ('U', 'Ü'), (' ', ' ')],
        _ => return None,
    };
    table
        .iter()
        .find(|&&(letter, _)| letter == base)
        .map(|&(_, joined)| joined)
}

/// Keys of the endings `k:ending` of length `k` = 1..=4 of a form with the word-start mark "^" (for
/// short forms the whole form with the mark) one by one in the buffer `key`: `each(k - 1, key)`
fn suffix_keys(normal: &str, key: &mut String, mut each: impl FnMut(usize, &str)) {
    let mut starts = [None; SUFFIXES];
    for (start, (at, _)) in starts.iter_mut().zip(normal.char_indices().rev()) {
        *start = Some(at);
    }
    for (k, start) in starts.into_iter().enumerate() {
        key.clear();
        key.push(char::from(b'1' + k as u8));
        key.push(':');
        match start {
            Some(at) => key.push_str(&normal[at..]),
            None => {
                key.push('^');
                key.push_str(normal);
            }
        }
        each(k, key);
    }
}

/// Pairs "feature=value" of the CoNLL-U field `A=B|C=D`; `_` and an empty string have no features
fn feat_pairs(feats: &str) -> impl Iterator<Item = &str> {
    feats
        .split('|')
        .filter(|pair| !pair.is_empty() && *pair != "_")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(normal: &str) -> Vec<String> {
        let mut out = Vec::new();
        suffix_keys(normal, &mut String::new(), |k, key| {
            assert_eq!(k, out.len());
            out.push(key.to_owned());
        });
        out
    }

    #[test]
    fn suffixes_mark_word_start() {
        assert_eq!(keys("y"), ["1:y", "2:^y", "3:^y", "4:^y"]);
        assert_eq!(keys("casa"), ["1:a", "2:sa", "3:asa", "4:casa"]);
        assert_eq!(keys("canción"), ["1:n", "2:ón", "3:ión", "4:ción"]);
        assert_eq!(keys(""), ["1:^", "2:^", "3:^", "4:^"]);
    }

    #[test]
    fn root_label_only_at_root() {
        let row = [0.0, 3.0, 1.0];
        assert_eq!(best_label(&row, None), 1);
        assert_eq!(best_label(&row, Some(1)), 2);
        assert_eq!(best_label(&[5.0], Some(0)), 0);
    }

    #[test]
    fn normalize_lowercases() {
        assert_eq!(normalize("ÁRBOL"), "árbol");
        assert_eq!(normalize("Ñandú"), "ñandú");
    }

    #[test]
    fn normalize_reads_as_esmorph() {
        // Combining marks after the letter, also in capitals
        assert_eq!(normalize("camio\u{301}n"), "camión");
        assert_eq!(normalize("CAMIO\u{301}N"), "camión");
        assert_eq!(normalize("an\u{303}o"), "año");
        assert_eq!(normalize("pingu\u{308}ino"), "pingüino");
        // Invisible characters, hyphens and ligatures
        assert_eq!(normalize("ca\u{AD}sa"), "casa");
        assert_eq!(normalize("\u{FEFF}En\u{200B}"), "en");
        assert_eq!(normalize("ex\u{2011}ministro"), "ex-ministro");
        assert_eq!(normalize("\u{FB01}n"), "fin");
        // The dotless i with an acute of a PDF of LaTeX
        assert_eq!(normalize("pa\u{131}\u{301}ses"), "países");
        // A mark on a letter that does not take it and a lone mark stay
        assert_eq!(normalize("cas\u{301}a"), "cas\u{301}a");
        assert_eq!(normalize("\u{301}a"), "\u{301}a");
        assert_eq!(normalize("\u{AD}"), "");
    }

    #[test]
    fn feats_skip_empty() {
        assert_eq!(feat_pairs("_").count(), 0);
        assert_eq!(feat_pairs("").count(), 0);
        assert_eq!(
            feat_pairs("Gender=Fem|Number=Sing").collect::<Vec<_>>(),
            ["Gender=Fem", "Number=Sing"]
        );
    }
}
