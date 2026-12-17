//! Issue #7: `MathRelIndex` — deterministic LaTeX ↔ Unicode mathematical symbol,
//! subscript/superscript, and directional inequality normalization index.
//!
//! Normalization is purely syntactic and order-canonicalizing:
//! - Maps LaTeX Greek commands (`\alpha`..`\omega`, `\Gamma`..`\Omega`, `\varepsilon`, etc.),
//!   blackboard sets (`\mathbb{R}` ↔ `ℝ`), and operators (`\le`/`\leq` ↔ `≤`, `\ge`/`\geq` ↔ `≥`,
//!   `\neq`/`\ne` ↔ `≠`, `\in` ↔ `∈`, `\cdot`/`\times` ↔ `×`/`·`) onto a single canonical form.
//! - Canonicalizes Unicode & LaTeX subscripts/superscripts (`\rho_{2}` ↔ `\rho_2` ↔ `ρ₂`,
//!   `x^{2}` ↔ `x^2` ↔ `x²`, `x^{-1}` ↔ `x⁻¹`).
//! - Canonicalizes reversed inequalities (`x < y` ↔ `y > x`, `a \le b` ↔ `b \ge a`,
//!   `A \supset B` ↔ `B \subset A`, `A \ni x` ↔ `x \in A`) and symmetric equalities/disequalities
//!   (`2 = \alpha` ↔ `α = 2`, `\delta \neq \tau` ↔ `τ ≠ δ`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

/// Canonical relational operator after directional normalization.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum MathRelOp {
    Lt = 0,
    Le = 1,
    Eq = 2,
    Ne = 3,
    In = 4,
    NotIn = 5,
    Subset = 6,
    SubsetEq = 7,
    Approx = 8,
    Equiv = 9,
}

/// Canonicalized binary mathematical relation extracted from prose or math spans.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MathRelation {
    pub lhs: String,
    pub op: MathRelOp,
    pub rhs: String,
    pub negated: bool,
}

/// Inverted posting index over canonicalized [`MathRelation`] keys.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct MathRelIndex {
    pub postings: BTreeMap<MathRelation, Vec<u64>>,
}

impl MathRelIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert an occurrence ID for a pre-extracted canonical [`MathRelation`].
    pub fn insert(&mut self, occ_id: u64, relation: MathRelation) {
        let ids = self.postings.entry(relation).or_default();
        match ids.binary_search(&occ_id) {
            Ok(_) => {}
            Err(pos) => ids.insert(pos, occ_id),
        }
    }

    /// Extract all mathematical relations from `text` and index them under `occ_id`.
    pub fn index_text(&mut self, occ_id: u64, text: &str) -> usize {
        let rels = extract_relations(text);
        let count = rels.len();
        for rel in rels {
            self.insert(occ_id, rel);
        }
        count
    }

    /// Lookup sorted occurrence IDs containing canonical relation `r`.
    pub fn lookup(&self, r: &MathRelation) -> &[u64] {
        self.postings.get(r).map(Vec::as_slice).unwrap_or_default()
    }

    /// Extract all canonical relations from `query` and return deduplicated matching `occ_id`s.
    pub fn matching_occurrences(&self, query: &str) -> Vec<u64> {
        let mut hits = BTreeSet::new();
        for rel in extract_relations(query) {
            for &id in self.lookup(&rel) {
                hits.insert(id);
            }
        }
        hits.into_iter().collect()
    }

    /// Number of distinct canonical relation keys stored in the index.
    pub fn len(&self) -> usize {
        self.postings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.postings.is_empty()
    }
}

pub(crate) const GREEK: [&str; 24] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi",
    "psi", "omega",
];

/// Normalize a single LaTeX command or Unicode mathematical symbol token.
pub fn normalize_symbol(s: &str) -> String {
    let w = s.strip_prefix('\\').unwrap_or(s);
    if w != s && GREEK.contains(&w.to_ascii_lowercase().as_str()) {
        return w.to_owned();
    }
    if w != s {
        match w {
            "varepsilon" | "vartheta" | "varkappa" | "varpi" | "varrho" | "varsigma" | "varphi" => {
                return w.to_owned();
            }
            "emptyset" | "varnothing" => return "∅".to_owned(),
            "partial" => return "∂".to_owned(),
            "nabla" => return "∇".to_owned(),
            "forall" => return "∀".to_owned(),
            "exists" => return "∃".to_owned(),
            _ => {}
        }
    }
    if !s.is_ascii() {
        let mut chars = s.chars();
        if let Some(c) = chars.next() {
            if chars.next().is_none() {
                if let Some(index) = "αβγδεζηθικλμνξοπρστυφχψω".chars().position(|x| x == c)
                {
                    return GREEK[index].to_owned();
                }
                if let Some(index) = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ".chars().position(|x| x == c)
                {
                    let mut word = GREEK[index].to_owned();
                    word[..1].make_ascii_uppercase();
                    return word;
                }
            }
        }
    }
    match s {
        "ϵ" => "varepsilon",
        "ϑ" => "vartheta",
        "ϰ" => "varkappa",
        "ϖ" => "varpi",
        "ϱ" => "varrho",
        "ς" => "varsigma",
        "ϕ" => "varphi",
        "−" => "-",
        "×" | "·" | "\\cdot" | "\\times" => "*",
        "÷" | "\\div" => "/",
        "∞" => "\\infty",
        "∫" => "\\int",
        "¬" | "\\neg" | "\\lnot" | "\\not" => "not",
        _ => s,
    }
    .to_owned()
}

/// Map a relational operator token to `(canonical_op, should_reverse_operands)`.
pub fn parse_rel_operator(s: &str) -> Option<(MathRelOp, bool)> {
    use MathRelOp::*;
    Some(match s {
        "<" | "\\lt" => (Lt, false),
        ">" | "\\gt" => (Lt, true),
        "<=" | "≤" | "\\le" | "\\leq" | "\\leqslant" => (Le, false),
        ">=" | "≥" | "\\ge" | "\\geq" | "\\geqslant" => (Le, true),
        "=" | "==" => (Eq, false),
        "!=" | "≠" | "\\ne" | "\\neq" => (Ne, false),
        "∈" | "\\in" => (In, false),
        "∋" | "\\ni" | "\\owns" => (In, true),
        "∉" | "\\notin" => (NotIn, false),
        "⊂" | "\\subset" => (Subset, false),
        "⊆" | "\\subseteq" => (SubsetEq, false),
        "⊃" | "\\supset" => (Subset, true),
        "⊇" | "\\supseteq" => (SubsetEq, true),
        "≈" | "\\approx" => (Approx, false),
        "≡" | "\\equiv" => (Equiv, false),
        _ => return None,
    })
}

#[inline]
fn unicode_subscript_to_ascii(c: char) -> Option<char> {
    if ('₀'..='₉').contains(&c) {
        return Some((b'0' + (c as u32 - '₀' as u32) as u8) as char);
    }
    Some(match c {
        'ₐ' => 'a',
        'ₑ' => 'e',
        'ₕ' => 'h',
        'ᵢ' => 'i',
        'ⱼ' => 'j',
        'ₖ' => 'k',
        'ₗ' => 'l',
        'ₘ' => 'm',
        'ₙ' => 'n',
        'ₒ' => 'o',
        'ₚ' => 'p',
        'ᵣ' => 'r',
        'ₛ' => 's',
        'ₜ' => 't',
        'ᵤ' => 'u',
        'ᵥ' => 'v',
        'ₓ' => 'x',
        '₊' => '+',
        '₋' => '-',
        _ => return None,
    })
}

#[inline]
fn unicode_superscript_to_ascii(c: char) -> Option<char> {
    Some(match c {
        '⁰' => '0',
        '¹' => '1',
        '²' => '2',
        '³' => '3',
        '⁴'..='⁹' => (b'4' + (c as u32 - '⁴' as u32) as u8) as char,
        'ⁿ' => 'n',
        'ⁱ' => 'i',
        '⁺' => '+',
        '⁻' => '-',
        _ => return None,
    })
}

#[inline]
fn blackboard_bold_prefix(rest: &str) -> Option<(char, usize)> {
    let inner = rest.strip_prefix("\\mathbb{")?;
    let mut chars = inner.chars();
    let letter = chars.next()?;
    if chars.next() != Some('}') {
        return None;
    }
    let mapped = match letter {
        'R' => 'ℝ',
        'N' => 'ℕ',
        'Z' => 'ℤ',
        'Q' => 'ℚ',
        'C' => 'ℂ',
        _ => return None,
    };
    Some((mapped, "\\mathbb{X}".len()))
}

/// Normalize LaTeX and Unicode subscripts, superscripts, and `\mathbb{...}` sets
/// consistently for both lexical and typed relation extraction.
///
/// Examples:
/// - `\rho_{2}` and `ρ₂` -> `\rho_2` / `ρ_2` (both lex to `rho_2`)
/// - `x^{2}` and `x²` -> `x^2`
/// - `x^{-1}` and `x⁻¹` -> `x^{-1}`
/// - `x_{i+1}` preserves grouping `x_{i+1}`
pub fn normalize_scripts(text: &str) -> Cow<'_, str> {
    let needs_work = text.contains("_{")
        || text.contains("^{")
        || text.contains("\\mathbb{")
        || text.chars().any(|c| {
            unicode_subscript_to_ascii(c).is_some() || unicode_superscript_to_ascii(c).is_some()
        });
    if !needs_work {
        return Cow::Borrowed(text);
    }

    let mut output = String::with_capacity(text.len() + 8);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some((bb, consumed)) = blackboard_bold_prefix(rest) {
            output.push(bb);
            rest = &rest[consumed..];
            continue;
        }
        if unicode_subscript_to_ascii(c).is_some() {
            let mut buf = String::new();
            while let Some(ch) = rest.chars().next() {
                if let Some(mapped) = unicode_subscript_to_ascii(ch) {
                    buf.push(mapped);
                    rest = &rest[ch.len_utf8()..];
                } else {
                    break;
                }
            }
            output.push('_');
            if buf.chars().all(char::is_alphanumeric) {
                output.push_str(&buf);
            } else {
                output.push('{');
                output.push_str(&buf);
                output.push('}');
            }
            continue;
        }
        if unicode_superscript_to_ascii(c).is_some() {
            let mut buf = String::new();
            while let Some(ch) = rest.chars().next() {
                if let Some(mapped) = unicode_superscript_to_ascii(ch) {
                    buf.push(mapped);
                    rest = &rest[ch.len_utf8()..];
                } else {
                    break;
                }
            }
            output.push('^');
            if buf.chars().all(char::is_alphanumeric) {
                output.push_str(&buf);
            } else {
                output.push('{');
                output.push_str(&buf);
                output.push('}');
            }
            continue;
        }
        if let Some((marker, inner)) = rest
            .strip_prefix("_{")
            .map(|s| ('_', s))
            .or_else(|| rest.strip_prefix("^{").map(|s| ('^', s)))
        {
            if let Some((body, after_brace)) = inner.split_once('}') {
                let trimmed = body.trim();
                let simple_alnum =
                    !trimmed.is_empty() && trimmed.chars().all(char::is_alphanumeric);
                let single_cmd = trimmed.strip_prefix('\\').is_some_and(|cmd| {
                    !cmd.is_empty() && cmd.bytes().all(|b| b.is_ascii_alphabetic())
                });
                if simple_alnum || single_cmd {
                    output.push(marker);
                    output.push_str(trimmed);
                    rest = after_brace;
                    continue;
                }
            }
        }
        output.push(c);
        rest = &rest[c.len_utf8()..];
    }
    Cow::Owned(output)
}

pub(crate) fn number_len(s: &str) -> usize {
    let digits = |x: &str| x.bytes().take_while(u8::is_ascii_digit).count();
    let mut len = digits(s);
    if s[len..].starts_with('.') && digits(&s[len + 1..]) > 0 {
        len += 1 + digits(&s[len + 1..]);
    }
    if len > 0 && s[len..].starts_with(['e', 'E']) {
        let exp = len + 1 + usize::from(s[len + 1..].starts_with(['-', '+']));
        let n = digits(&s[exp..]);
        if n > 0 {
            len = exp + n;
        }
    }
    len
}

#[derive(Debug)]
struct Token {
    text: String,
    adjacent: bool,
    negated: bool,
    pair: Option<usize>,
}

fn lex(mut s: &str) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    let mut stack = Vec::new();
    let mut neg = false;
    let mut pending = false;
    let mut force_non_adjacent = false;

    while !s.trim_start().is_empty() {
        let had_ws = s.starts_with(char::is_whitespace);
        let adjacent = !had_ws && !force_non_adjacent;
        force_non_adjacent = false;
        s = s.trim_start();

        // Handle TeX math delimiters `\(` `\)` `\[` `\]` and spacing `\,` `\;` `\:` `\!`
        if s.starts_with("\\(")
            || s.starts_with("\\)")
            || s.starts_with("\\[")
            || s.starts_with("\\]")
        {
            s = &s[2..];
            pending = false;
            out.push(Token {
                text: "$".into(),
                adjacent: false,
                negated: neg,
                pair: None,
            });
            force_non_adjacent = true;
            continue;
        }
        if s.starts_with("\\,")
            || s.starts_with("\\;")
            || s.starts_with("\\:")
            || s.starts_with("\\!")
            || s.starts_with("\\ ")
        {
            s = &s[2..];
            force_non_adjacent = true;
            continue;
        }

        let c = s.chars().next().unwrap();
        let n = if c == '\\' {
            let alpha_len = s[1..].bytes().take_while(u8::is_ascii_alphabetic).count();
            if alpha_len > 0 {
                1 + alpha_len
            } else if s.len() >= 2 {
                1 + s[1..].chars().next().unwrap().len_utf8()
            } else {
                1
            }
        } else if c.is_ascii_digit()
            || (c == '.' && s.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        {
            number_len(s)
        } else if c.is_ascii_alphabetic() {
            s.bytes().take_while(u8::is_ascii_alphanumeric).count()
        } else if ["<=", ">=", "==", "!="].iter().any(|op| s.starts_with(op)) {
            2
        } else {
            c.len_utf8()
        };

        let (raw, tail) = s.split_at(n);
        s = tail;
        if matches!(
            raw,
            "\\left"
                | "\\right"
                | "\\middle"
                | "\\quad"
                | "\\qquad"
                | "\\displaystyle"
                | "\\textstyle"
        ) {
            force_non_adjacent = matches!(raw, "\\quad" | "\\qquad");
            continue;
        }

        let text = normalize_symbol(raw);
        if adjacent
            && text.starts_with(char::is_alphabetic)
            && parse_rel_operator(&text).is_none()
            && out.last().is_some_and(|t| {
                t.text.starts_with(|ch: char| ch.is_ascii_digit())
                    && number_len(&t.text) == t.text.len()
            })
        {
            out.push(Token {
                text: "*".into(),
                adjacent: true,
                negated: neg,
                pair: None,
            });
        }

        let mut pair = None;
        if matches!(text.as_str(), "(" | "[" | "{") {
            stack.push((out.len(), neg));
            neg ^= pending;
            pending = false;
        } else if matches!(text.as_str(), ")" | "]" | "}") {
            if let Some((start, previous)) = stack.pop() {
                out[start].pair = Some(out.len());
                pair = Some(start);
                neg = previous;
            }
            pending = false;
        } else if text.eq_ignore_ascii_case("not") {
            pending = !pending;
        } else if matches!(
            text.as_str(),
            "." | "," | ";" | ":" | "and" | "or" | "but" | "then" | "!"
        ) {
            pending = false;
        } else if parse_rel_operator(&text).is_some() {
            out.push(Token {
                text,
                adjacent,
                negated: neg ^ pending,
                pair,
            });
            pending = false;
            continue;
        }

        out.push(Token {
            text,
            adjacent,
            negated: neg,
            pair,
        });
    }
    out
}

fn is_arithmetic(t: &str) -> bool {
    matches!(t, "+" | "-" | "*" | "/" | "^" | "_")
}

fn is_atom(t: &str) -> bool {
    parse_rel_operator(t).is_none()
        && !t.eq_ignore_ascii_case("not")
        && (t.starts_with(char::is_alphanumeric)
            || t.starts_with('\\')
            || (t.starts_with('.') && t.len() > 1)
            || matches!(t, "∅" | "ℝ" | "ℕ" | "ℤ" | "ℚ" | "ℂ" | "∂" | "∇"))
}

fn is_unary(t: &[Token], i: usize) -> bool {
    matches!(t[i].text.as_str(), "-" | "+")
        && (i == 0
            || (!is_atom(&t[i - 1].text) && !matches!(t[i - 1].text.as_str(), ")" | "]" | "}"))
            || (!t[i].adjacent
                && t.get(i + 1).is_some_and(|x| x.adjacent)
                && matches!(
                    t[i - 1].text.to_ascii_lowercase().as_str(),
                    "if" | "when"
                        | "for"
                        | "under"
                        | "given"
                        | "assume"
                        | "suppose"
                        | "where"
                        | "and"
                        | "or"
                        | "then"
                        | "with"
                )))
}

/// Scan one mathematical expression on either side of an operator at index `op`,
/// stopping at prose boundaries, delimiters, or adjacent relational operators.
fn scan_operand(t: &[Token], op: usize, back: bool) -> String {
    let mut i = if back { op } else { op + 1 };
    let mut boundary = i;
    let mut need_atom = true;
    while let Some(k) = if back {
        i.checked_sub(1)
    } else {
        (i < t.len()).then_some(i)
    } {
        if k.abs_diff(op) > 256 {
            return String::new();
        }
        let tok = &t[k];
        let s = tok.text.as_str();
        if is_arithmetic(s) {
            if is_unary(t, k) {
                if back && !need_atom {
                    boundary = k;
                    i = k;
                    if k > 0 && is_arithmetic(&t[k - 1].text) {
                        continue;
                    }
                    break;
                }
                if !back && need_atom {
                    i += 1;
                    continue;
                }
                break;
            }
            if need_atom {
                break;
            }
            need_atom = true;
            i = if back { k } else { k + 1 };
            continue;
        }
        let group = if back {
            matches!(s, ")" | "]" | "}")
        } else {
            matches!(s, "(" | "[" | "{")
        };
        if !need_atom {
            let call = if back {
                t[i].adjacent
                    && matches!(t[i].text.as_str(), "(" | "[" | "{")
                    && (is_atom(s) || group)
            } else {
                tok.adjacent && group
            };
            if !call {
                break;
            }
        }
        if group {
            let Some(j) = tok.pair else { break };
            if j.abs_diff(op) > 256 {
                return String::new();
            }
            i = if back { j } else { j + 1 };
        } else if is_atom(s) {
            i = if back { k } else { k + 1 };
        } else {
            break;
        }
        need_atom = false;
        boundary = i;
    }

    let part = if back {
        &t[boundary..op]
    } else {
        &t[op + 1..boundary]
    };
    let mut text = String::new();
    for (n, x) in part.iter().enumerate() {
        if n > 0 && is_atom(&part[n - 1].text) && is_atom(&x.text) {
            text.push(' ');
        }
        if text.len() + x.text.len() > 4096 {
            return String::new();
        }
        text.push_str(&x.text);
    }
    text
}

/// Normalize a standalone scalar/variable operand string using the exact same
/// script + Greek/Unicode symbol rules as [`extract_relations`].
pub fn normalize_math_identifier(s: &str) -> String {
    let scripted = normalize_scripts(s.trim());
    let trimmed = scripted.trim();
    if let Some(unsigned) = trimmed.strip_prefix('−') {
        return format!("-{unsigned}");
    }
    let tokens = lex(trimmed);
    if tokens.is_empty() {
        return trimmed.to_owned();
    }
    let mut out = String::new();
    for (idx, tok) in tokens.iter().enumerate() {
        if tok.text == "$" {
            continue;
        }
        if idx > 0 && is_atom(&tokens[idx - 1].text) && is_atom(&tok.text) {
            out.push(' ');
        }
        out.push_str(&tok.text);
    }
    out
}

/// Extract all canonical mathematical relations in reading order (including chained
/// inequalities such as `a < b < c` ↔ `c > b > a`).
pub fn extract_relations(text: &str) -> Vec<MathRelation> {
    use MathRelOp::*;
    let normalized = normalize_scripts(text);
    let tokens = lex(&normalized);
    let mut result = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        let Some((op, reverse)) = parse_rel_operator(&t.text) else {
            continue;
        };
        let separated_not = i > 0 && tokens[i - 1].text == "not";
        let mut lhs = scan_operand(&tokens, i - usize::from(separated_not), true);
        let mut rhs = scan_operand(&tokens, i, false);
        if lhs.is_empty() || rhs.is_empty() {
            continue;
        }
        let order = |s: &str| {
            // Prefer bare/subscripted variables on the LHS of symmetric relations,
            // keep numeric literals on the RHS, and break ties lexically.
            if s.starts_with(char::is_alphabetic)
                && s.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                0
            } else if s
                .trim_start_matches(['+', '-'])
                .starts_with(|c: char| c.is_ascii_digit() || c == '.')
            {
                2
            } else {
                1
            }
        };
        let symmetric = matches!(op, Eq | Ne | Approx | Equiv);
        if reverse || (symmetric && (order(&lhs), &lhs) > (order(&rhs), &rhs)) {
            std::mem::swap(&mut lhs, &mut rhs);
        }
        result.push(MathRelation {
            lhs,
            op,
            rhs,
            negated: t.negated,
        });
    }
    result
}
