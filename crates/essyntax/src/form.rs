//! The form of a word for the vocabulary of the model

/// Form for the vocabulary of the model: lowercase letters, as esMorph reads a word - without
/// invisible characters, with the hyphen-minus for a hyphen of Unicode, the letters of a ligature
/// (U+FB01 is `fi`) and a combining mark of Spanish joined to its letter (`o` + U+0301 is `ó`, and so
/// is the dotless `ı` + U+0301 that a PDF of LaTeX gives for `í`)
pub(crate) fn normalize(form: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
