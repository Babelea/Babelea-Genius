//! Structural Academic & Formal Proof Intermediate Representation (`ResearchDocIR`, Issue #3).
//!
//! Capabilities:
//! - Parses `.tex`, `.latex`, `.md`, `.markdown`, `.txt`, normalized scientific `.html`/`.htm`,
//!   and `.lean` (via [`super::lean`]) into deterministic 64-bit `occ_id` occurrences.
//! - Preserves [`OccurrenceRole`] (`Theorem`, `Lemma`, `Proposition`, `Corollary`, `Assumption`,
//!   `Definition`, `Proof`, `Prose`, `CaseClause`, `TableCell`, `ExperimentResult`), hierarchical
//!   `scope_path`, exact half-open UTF-8 `byte_span` into `extracted`, and uncertainty bitflags
//!   ([`OCR_AMBIGUOUS`], [`UNRESOLVED_REF`], [`PROOF_LOCAL`], [`TRUNCATED_SPAN`],
//!   [`MACRO_UNEXPANDED`], [`UNPROVED_HOLE`], [`UNTRUSTED_AXIOM`]).
//! - Discovers multi-file LaTeX projects (`\begin{document}`, single-line `\input{...}` and
//!   `\include{...}` with strict path-traversal rejection for `..`, absolute paths, drive prefixes,
//!   and import cycles), performs safe non-recursive zero-arg preamble symbol macro expansion
//!   without arbitrary TeX execution, and resolves cross-file `\label{...}` and explicit premise
//!   edges (`By \Cref{lem:1}`, `% babelea:requires`, and HTML theorem anchors ->
//!   [`DependencyKind::Requires`]).

use super::{short_hash, skip_repository_entry};
use crate::ingest::html_clean::research_html;
use crate::serve::bproof::{hash256, hex_encode_32, Hasher256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

/// OCR or broken math replacement marker (`\u{FFFD}`) observed in extracted text.
pub const OCR_AMBIGUOUS: u16 = 1 << 0;
/// Unresolved `\ref` / `\Cref` / `% babelea:requires` / HTML fragment or ambiguous Lean symbol.
pub const UNRESOLVED_REF: u16 = 1 << 1;
/// Proof-local step (`\begin{proof}`, `Proof. ... QED`, or Lean `example`), ineligible as an external premise.
pub const PROOF_LOCAL: u16 = 1 << 2;
/// Unclosed formal environment or truncated group span.
pub const TRUNCATED_SPAN: u16 = 1 << 3;
/// Unexpanded, parameterized, or untrusted TeX macro observed in statement text.
pub const MACRO_UNEXPANDED: u16 = 1 << 4;
/// Unproven Lean 4 hole (`sorry`, `admit`, `sorryAx`) directly or transitively via `Requires`.
pub const UNPROVED_HOLE: u16 = 1 << 5;
/// Unaudited Lean 4 axiom or kernel escape (`axiom`, `constant`, `opaque`, `extern`,
/// `implemented_by`, `native_decide`) directly or transitively via `Requires`.
pub const UNTRUSTED_AXIOM: u16 = 1 << 6;

/// Wire schema version for [`ResearchDocIR`].
pub const STRUCTURE_VERSION: u32 = 1;

const BEGIN_DOC: &str = r"\begin{document}";
const END_DOC: &str = r"\end{document}";
const MAX_PREAMBLE_BYTES: usize = 32_768;
const MAX_IMPORT_DEPTH: usize = 16;

/// Structural role of an extracted occurrence inside [`ResearchDocIR`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum OccurrenceRole {
    Theorem = 0,
    Lemma = 1,
    Proposition = 2,
    Corollary = 3,
    Assumption = 4,
    Definition = 5,
    Proof = 6,
    Prose = 7,
    CaseClause = 8,
    TableCell = 9,
    ExperimentResult = 10,
}

impl OccurrenceRole {
    /// Canonical discriminant table used by `.bres` binary decoding.
    pub const ALL: [Self; 11] = [
        Self::Theorem,
        Self::Lemma,
        Self::Proposition,
        Self::Corollary,
        Self::Assumption,
        Self::Definition,
        Self::Proof,
        Self::Prose,
        Self::CaseClause,
        Self::TableCell,
        Self::ExperimentResult,
    ];

    #[inline]
    pub fn is_formal_claim(self) -> bool {
        matches!(
            self,
            Self::Theorem | Self::Lemma | Self::Proposition | Self::Corollary
        )
    }

    #[inline]
    pub fn is_hypothesis(self) -> bool {
        matches!(self, Self::Assumption | Self::Definition | Self::CaseClause)
    }

    #[inline]
    pub fn is_proof(self) -> bool {
        self == Self::Proof
    }
}

/// Directed structural dependency edge category between two [`Occurrence`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DependencyKind {
    Requires = 0,
    Defines = 1,
    CaseOf = 2,
    ExceptionTo = 3,
    ProofLocal = 4,
    RefersTo = 5,
    TableCondition = 6,
}

impl DependencyKind {
    /// Canonical discriminant table used by `.bres` binary decoding.
    pub const ALL: [Self; 7] = [
        Self::Requires,
        Self::Defines,
        Self::CaseOf,
        Self::ExceptionTo,
        Self::ProofLocal,
        Self::RefersTo,
        Self::TableCondition,
    ];

    /// Returns `true` when the target occurrence acts as a logical prerequisite for `from_occ`.
    #[inline]
    pub fn is_prerequisite(self) -> bool {
        !matches!(
            self,
            Self::ProofLocal | Self::RefersTo | Self::TableCondition
        )
    }
}

/// Directed edge from dependent `from_occ` to target `to_occ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DependencyEdge {
    pub from_occ: u64,
    pub to_occ: u64,
    pub kind: DependencyKind,
}

/// One structural claim, assumption, definition, proof step, or prose occurrence in [`ResearchDocIR`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Occurrence {
    pub occ_id: u64,
    pub byte_span: (u32, u32),
    pub role: OccurrenceRole,
    pub scope_path: Vec<String>,
    pub uncertainty_flags: u16,
}

impl Occurrence {
    /// Compute the deterministic 64-bit `occ_id` from document identity, extracted SHA-256,
    /// structure version, byte span, role, scope path, and raw span SHA-256.
    pub fn identity(&self, doc: &ResearchDocIR) -> Option<u64> {
        let (start, end) = self.byte_span;
        if start >= end {
            return None;
        }
        let raw = doc.extracted.get(start as usize..end as usize)?;
        let mut path = Vec::new();
        for name in &self.scope_path {
            path.extend((name.len() as u64).to_le_bytes());
            path.extend(name.as_bytes());
        }
        Some(short_hash(&[
            doc.doc_id.as_bytes(),
            &doc.extracted_sha256,
            &doc.structure_version.to_le_bytes(),
            &self.byte_span.0.to_le_bytes(),
            &self.byte_span.1.to_le_bytes(),
            &[self.role as u8],
            &path,
            &hash256(raw.as_bytes()),
        ]))
    }

    #[inline]
    pub fn is_local(&self) -> bool {
        self.uncertainty_flags & PROOF_LOCAL != 0 || self.role == OccurrenceRole::Proof
    }

    #[inline]
    pub fn is_hypothesis(&self) -> bool {
        self.role.is_hypothesis()
    }

    /// Local proof-mode eligibility check: an occurrence with any uncertainty/taint bitflag
    /// (`sorry`, `axiom`, `UNRESOLVED_REF`, `MACRO_UNEXPANDED`, `PROOF_LOCAL`, etc.) is never
    /// `proof_eligible`.
    #[inline]
    pub fn proof_eligible(&self) -> bool {
        !self.is_local() && self.uncertainty_flags == 0
    }
}

/// Extracted intermediate representation of a single academic or formal proof document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchDocIR {
    pub doc_id: String,
    pub source_sha256: [u8; 32],
    pub extracted_sha256: [u8; 32],
    pub extractor_id: String,
    pub structure_version: u32,
    pub extracted: String,
    pub occurrences: Vec<Occurrence>,
    pub edges: Vec<DependencyEdge>,
}

const GREEK_CONTROLS: [&str; 24] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi",
    "psi", "omega",
];

#[rustfmt::skip]
fn is_known_math_control(word: &str) -> bool {
    GREEK_CONTROLS.contains(&word.to_ascii_lowercase().as_str())
        || matches!(
            word,
            "lt" | "gt" | "le" | "leq" | "leqslant" | "ge" | "geq" | "geqslant"
            | "ne" | "neq" | "in" | "notin" | "subset" | "subseteq" | "supset" | "supseteq"
            | "varepsilon" | "vartheta" | "varkappa" | "varpi" | "varrho" | "varsigma" | "varphi"
            | "infty" | "partial" | "nabla" | "ell" | "hbar" | "imath" | "jmath" | "Re" | "Im"
            | "aleph" | "beth" | "wp" | "angle" | "triangle" | "square" | "Box" | "prime"
            | "dots" | "cdots" | "ldots" | "vdots" | "ddots" | "dagger" | "ddagger"
            | "forall" | "exists" | "nexists" | "neg" | "lnot" | "not" | "land" | "lor"
            | "wedge" | "vee" | "top" | "bot" | "perp" | "parallel" | "mid" | "nmid"
            | "implies" | "impliedby" | "iff" | "vdash" | "dashv" | "models" | "vDash"
            | "cup" | "cap" | "setminus" | "smallsetminus" | "emptyset" | "varnothing" | "ni"
            | "subsetneq" | "supsetneq" | "nsubseteq" | "nsupseteq" | "sqsubseteq" | "sqsupseteq"
            | "approx" | "simeq" | "sim" | "equiv" | "cong" | "asymp" | "propto" | "doteq"
            | "ll" | "gg" | "lesssim" | "gtrsim" | "prec" | "succ" | "preceq" | "succeq"
            | "to" | "gets" | "mapsto" | "longmapsto" | "rightarrow" | "leftarrow"
            | "Rightarrow" | "Leftarrow" | "leftrightarrow" | "Leftrightarrow" | "uparrow"
            | "downarrow" | "longrightarrow" | "longleftarrow" | "longleftrightarrow"
            | "Longrightarrow" | "Longleftarrow" | "Longleftrightarrow" | "hookrightarrow"
            | "xrightarrow" | "xleftarrow" | "nearrow" | "searrow"
            | "times" | "cdot" | "div" | "pm" | "mp" | "circ" | "ast" | "star" | "bullet"
            | "otimes" | "oplus" | "ominus" | "odot" | "oslash" | "bigotimes" | "bigoplus"
            | "int" | "iint" | "iiint" | "oint" | "sum" | "prod" | "coprod" | "bigcup"
            | "bigcap" | "bigvee" | "bigwedge" | "lim" | "limsup" | "liminf" | "sup" | "inf"
            | "max" | "min" | "log" | "ln" | "lg" | "exp" | "sin" | "cos" | "tan" | "cot"
            | "arcsin" | "arccos" | "arctan" | "sinh" | "cosh" | "tanh" | "coth" | "sec"
            | "csc" | "ker" | "dim" | "hom" | "arg" | "det" | "Pr" | "deg" | "gcd"
            | "bmod" | "pmod" | "mod" | "sqrt" | "frac" | "dfrac" | "tfrac" | "binom"
            | "dbinom" | "tbinom" | "choose" | "over" | "limits" | "nolimits" | "substack"
            | "rm" | "bf" | "em" | "it" | "notag" | "nicefrac"
            | "mathbb" | "mathcal" | "mathrm" | "mathbf" | "mathit" | "mathfrak" | "mathsf"
            | "mathtt" | "mathscr" | "boldsymbol" | "bm" | "text" | "textrm" | "textbf"
            | "textit" | "emph" | "operatorname" | "mathop" | "mathrel" | "mathbin"
            | "tilde" | "widetilde" | "hat" | "widehat" | "bar" | "vec" | "dot" | "ddot"
            | "check" | "breve" | "acute" | "grave" | "overline" | "underline" | "overbrace"
            | "underbrace" | "overrightarrow" | "overset" | "underset" | "stackrel" | "boxed"
            | "left" | "right" | "middle" | "langle" | "rangle" | "lceil" | "rceil"
            | "lfloor" | "rfloor" | "lbrace" | "rbrace" | "lvert" | "rvert" | "vert"
            | "Vert" | "lVert" | "rVert" | "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr"
            | "Bigl" | "Bigr" | "biggl" | "biggr" | "Biggl" | "Biggr" | "quad" | "qquad"
            | "enspace" | "thinspace" | "hspace" | "displaystyle" | "textstyle" | "scriptstyle"
            | "scriptscriptstyle" | "phantom" | "hphantom" | "vphantom" | "tag" | "nonumber"
            | "qed" | "qedhere" | "item" | "noindent" | ""
        )
}

/// Find the byte offset immediately after a matched single-line `$...$` or `$$...$$` math span
/// starting at `open_b` (`bytes[open_b] == b'$'`), rejecting bare currency tokens (`$5. Next $10.`).
#[inline]
fn is_escaped_by_odd_backslashes(bytes: &[u8], pos: usize) -> bool {
    let mut count = 0usize;
    let mut cur = pos;
    while cur > 0 && bytes[cur - 1] == b'\\' {
        count += 1;
        cur -= 1;
    }
    count % 2 == 1
}

pub(crate) fn find_inline_math_end_on_line(bytes: &[u8], open_b: usize) -> Option<usize> {
    if is_escaped_by_odd_backslashes(bytes, open_b) {
        return None;
    }
    let len = bytes.len();
    if open_b + 2 < len && bytes[open_b + 1] == b'$' {
        let mut k = open_b + 2;
        while k + 1 < len && bytes[k] != b'\n' {
            if bytes[k] == b'$' && bytes[k + 1] == b'$' && !is_escaped_by_odd_backslashes(bytes, k) {
                return Some(k + 2);
            }
            k += 1;
        }
        return None;
    }
    if open_b + 1 >= len || bytes[open_b + 1].is_ascii_whitespace() {
        return None;
    }
    let mut k = open_b + 1;
    while k < len && bytes[k] != b'\n' {
        if bytes[k] == b'$' && !is_escaped_by_odd_backslashes(bytes, k) {
            if bytes[k - 1].is_ascii_whitespace() {
                return None;
            }
            if bytes
                .get(k + 1)
                .is_some_and(|&nx| nx.is_ascii_digit() || nx == b'$')
            {
                return None;
            }
            return Some(k + 1);
        }
        k += 1;
    }
    None
}

fn is_arxiv_archive_prefix(prefix: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[
        b"cs", b"math", b"stat", b"physics", b"eess", b"econ", b"q-bio", b"q-fin", b"cond-mat",
        b"astro-ph", b"nlin", b"hep-th", b"hep-ph", b"hep-ex", b"hep-lat", b"gr-qc", b"quant-ph",
        b"nucl-th", b"nucl-ex",
    ];
    PREFIXES.iter().any(|p| prefix.eq_ignore_ascii_case(p))
}

pub(crate) fn is_non_terminal_period(bytes: &[u8], dot_b: usize) -> bool {
    let prev = (dot_b > 0).then(|| bytes[dot_b - 1]);
    let next = bytes.get(dot_b + 1).copied();

    if prev.is_some_and(|p| p.is_ascii_digit()) && next.is_some_and(|n| n.is_ascii_digit()) {
        return true;
    }
    if prev.is_some_and(|p| p.is_ascii_alphanumeric())
        && next == Some(b'.')
        && bytes
            .get(dot_b + 2)
            .is_some_and(|n2| n2.is_ascii_alphanumeric())
    {
        return true;
    }

    let mut tok_s = dot_b;
    while tok_s > 0 && (bytes[tok_s - 1].is_ascii_alphanumeric() || bytes[tok_s - 1] == b'-') {
        tok_s -= 1;
    }
    let word = &bytes[tok_s..dot_b];
    let clean_boundary =
        tok_s == 0 || (!bytes[tok_s - 1].is_ascii_alphanumeric() && bytes[tok_s - 1] != b'_');

    if clean_boundary
        && !word.is_empty()
        && bytes.get(dot_b + 1).is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(dot_b + 2).is_some_and(u8::is_ascii_alphabetic)
        && is_arxiv_archive_prefix(word)
    {
        return true;
    }

    if clean_boundary
        && word.len() == 1
        && (word[0].eq_ignore_ascii_case(&b'e') || word[0].eq_ignore_ascii_case(&b'i'))
    {
        let expected_second = if word[0].eq_ignore_ascii_case(&b'e') {
            b'g'
        } else {
            b'e'
        };
        if bytes
            .get(dot_b + 1)
            .is_some_and(|c| c.eq_ignore_ascii_case(&expected_second))
            && bytes.get(dot_b + 2) == Some(&b'.')
        {
            return true;
        }
    }
    if dot_b >= 3 {
        let tri = &bytes[dot_b - 3..dot_b];
        let tri_boundary = dot_b == 3 || !bytes[dot_b - 4].is_ascii_alphanumeric();
        if tri_boundary
            && (tri.eq_ignore_ascii_case(b"e.g") || tri.eq_ignore_ascii_case(b"i.e"))
            && next.is_some_and(|n| n != b'\n')
        {
            return true;
        }
    }

    if clean_boundary && next.is_some_and(|n| matches!(n, b' ' | b'\t' | b',' | b'(')) {
        if (word.eq_ignore_ascii_case(b"cf") || word.eq_ignore_ascii_case(b"vs"))
            && next.is_some_and(|n| n == b' ' || n == b'\t')
        {
            return true;
        }
        if word.eq_ignore_ascii_case(b"al") && tok_s >= 3 {
            let before = &bytes[tok_s - 3..tok_s];
            let et_boundary = tok_s == 3 || !bytes[tok_s - 4].is_ascii_alphanumeric();
            if et_boundary
                && (before.eq_ignore_ascii_case(b"et ") || before.eq_ignore_ascii_case(b"et\t"))
            {
                return true;
            }
        }
    }

    if clean_boundary
        && matches!(
            word,
            b"Fig"
                | b"Figs"
                | b"Eq"
                | b"Eqs"
                | b"Thm"
                | b"Thms"
                | b"Lem"
                | b"Lems"
                | b"Prop"
                | b"Cor"
                | b"Def"
                | b"Sec"
                | b"Secs"
                | b"App"
                | b"Ref"
                | b"Refs"
                | b"Vol"
                | b"No"
        )
        && next.is_some_and(|n| n == b' ' || n == b'\t')
    {
        let mut p = dot_b + 2;
        while p < bytes.len() && (bytes[p] == b' ' || bytes[p] == b'\t') {
            p += 1;
        }
        if bytes
            .get(p)
            .is_some_and(|&nx| nx.is_ascii_digit() || matches!(nx, b'(' | b'[' | b'$'))
        {
            return true;
        }
    }

    false
}

/// Strip `%` comments while capturing `% babelea:requires <label>` directives with their exact
/// byte offset in the stripped text.
fn tex_source(source: &str, strip_comments: bool) -> (String, Vec<(usize, bool, String)>) {
    let mut text = String::with_capacity(source.len());
    let mut directives = Vec::new();
    for line in source.split_inclusive('\n') {
        let mut escaped = false;
        let cut = line.bytes().enumerate().find_map(|(i, b)| {
            let percent = b == b'%' && !escaped;
            escaped = b == b'\\' && !escaped;
            if !percent {
                return None;
            }
            let label = line[i + 1..].trim_start().strip_prefix("babelea:requires ");
            (strip_comments || label.is_some()).then_some((i, label))
        });
        if let Some((i, label)) = cut {
            let prefix = &line[..i];
            text.push_str(prefix);
            if let Some(label) = label {
                directives.push((
                    text.len(),
                    prefix.trim().is_empty(),
                    label.trim().to_owned(),
                ));
            }
            if line.ends_with('\n') {
                text.push('\n');
            }
        } else {
            text.push_str(line);
        }
    }
    (text, directives)
}

fn theorem_env(env: &str) -> bool {
    matches!(
        env,
        "theorem"
            | "lemma"
            | "proposition"
            | "corollary"
            | "claim"
            | "fact"
            | "property"
            | "conjecture"
    )
}

fn formal_claim_role(env: &str) -> OccurrenceRole {
    match env {
        "lemma" => OccurrenceRole::Lemma,
        "proposition" => OccurrenceRole::Proposition,
        "corollary" => OccurrenceRole::Corollary,
        _ => OccurrenceRole::Theorem,
    }
}

fn formal_env(env: &str) -> bool {
    theorem_env(env) || matches!(env, "assumption" | "hypothesis" | "definition" | "case")
}

fn prerequisite_noun(word: &str) -> bool {
    formal_env(word)
        || matches!(
            word,
            "theorems"
                | "lemmas"
                | "propositions"
                | "corollaries"
                | "assumptions"
                | "hypotheses"
                | "definitions"
        )
}

fn explicit_requirement(prefix: &str) -> bool {
    let mut words = prefix
        .trim_end_matches([' ', '\t', '~', '\n'])
        .rsplit(|c: char| !c.is_alphabetic())
        .filter(|s| !s.is_empty());
    let mut verb = words.next().unwrap_or_default();
    if prerequisite_noun(&verb.to_ascii_lowercase()) {
        verb = words.next().unwrap_or_default();
    }
    matches!(
        verb.to_ascii_lowercase().as_str(),
        "requires" | "assuming" | "assume"
    ) && !words.next().is_some_and(|w| {
        matches!(
            w.to_ascii_lowercase().as_str(),
            "not" | "never" | "without"
        )
    })
}

pub(crate) fn check_limit(
    doc_id: &str,
    dimension: &str,
    observed: u64,
    max: u64,
) -> Result<(), String> {
    if observed > max {
        return Err(format!(
            "research import limit exceeded: {dimension} observed={observed} max={max} doc_id={doc_id}"
        ));
    }
    Ok(())
}

fn check_graph(doc_id: &str, occurrences: usize, dependencies: usize) -> Result<(), String> {
    check_limit(doc_id, "occurrences", occurrences as u64, 1_000_000)?;
    check_limit(doc_id, "dependencies", dependencies as u64, 4_000_000)
}

/// Validate a LaTeX `\input{...}` / `\include{...}` / `\usepackage{...}` argument, strictly
/// rejecting `..` path traversal, `.` segments, empty segments, leading `/` or `~`, backslashes,
/// drive colons, and control bytes.
pub fn validate_tex_import_path(raw_arg: &str, default_ext: &str) -> Result<String, String> {
    let arg = raw_arg.trim();
    if arg.is_empty() || arg.len() > 240 {
        return Err(format!("invalid LaTeX import path `{raw_arg}`"));
    }
    if arg.starts_with('/')
        || arg.starts_with('\\')
        || arg.starts_with('~')
        || arg.contains('\\')
        || arg.contains(':')
        || arg.contains('\0')
    {
        return Err(format!(
            "rejected LaTeX absolute or unsafe import path `{raw_arg}`"
        ));
    }
    for seg in arg.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!(
                "rejected LaTeX path traversal in import `{raw_arg}`"
            ));
        }
        if !seg
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.+".contains(&c))
        {
            return Err(format!(
                "rejected unsafe character in LaTeX import `{raw_arg}`"
            ));
        }
    }
    let mut normalized = arg.to_string();
    let lower = normalized.to_ascii_lowercase();
    if default_ext == ".tex" {
        if !lower.ends_with(".tex") && !lower.ends_with(".latex") {
            normalized.push_str(".tex");
        }
    } else if !lower.ends_with(default_ext) {
        normalized.push_str(default_ext);
    }
    Ok(normalized)
}

/// Verify that every `\input{...}` and `\include{...}` command anywhere in `comment_stripped_tex`
/// uses a safe relative path without `..` or absolute components.
fn enforce_safe_tex_imports_in_buffer(doc_id: &str, text: &str) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len() && !bytes[i + 1].is_ascii_alphabetic() {
                let step = text[i + 1..].chars().next().map_or(0, char::len_utf8);
                i += 1 + step;
                continue;
            }
            if let Some((word, arg, consumed)) = command(&text[i..]) {
                if matches!(word, "input" | "include") {
                    validate_tex_import_path(arg, ".tex")
                        .map_err(|e| format!("{doc_id}: {e}"))?;
                }
                i += consumed;
                continue;
            }
        }
        i += 1;
    }
    Ok(())
}

/// None marks a declaration whose meaning is parameterized, redefined, or unsafe to expand.
type Notation = BTreeMap<String, Option<String>>;
type Reference = (usize, Rc<str>, RefIntent);

#[derive(Clone, Copy)]
enum RefIntent {
    Mention,
    Inferred,
    Directive,
}

#[derive(Default)]
struct Scope {
    heading_level: usize,
    name: String,
    env: String,
    group: Vec<String>,
    assumptions: Vec<u64>,
    definitions: Vec<u64>,
    required_labels: Vec<Rc<str>>,
    case: Option<u64>,
    case_base: Option<(usize, usize, usize, Option<u64>)>,
    owner: Option<u64>,
    start: usize,
}

#[derive(Clone)]
struct LabelBinding {
    targets: Vec<u64>,
    formal: bool,
}

#[derive(Default)]
struct Labels {
    bindings: HashMap<String, LabelBinding>,
    informal: HashSet<u64>,
}

#[derive(Default)]
struct Adapter<'a> {
    notation: Cow<'a, Notation>,
    scopes: Vec<Scope>,
    last_claim: Option<u64>,
    labels: Labels,
    refs: Vec<Reference>,
    table_header: Vec<Option<u64>>,
    pending_labels: Vec<(String, bool)>,
}

impl ResearchDocIR {
    /// Parse a single document (`.tex`, `.latex`, `.md`, `.markdown`, `.txt`, `.html`, `.htm`, or
    /// `.lean`) into [`ResearchDocIR`].
    pub fn parse(doc_id: &str, source: &str) -> Result<Self, String> {
        if doc_id.is_empty() {
            return Err("document ID must not be empty".into());
        }
        if doc_id.to_ascii_lowercase().ends_with(".lean") {
            let doc = super::lean::parse_lean_file(doc_id, source)?;
            check_graph(doc_id, doc.occurrences.len(), doc.edges.len())?;
            return Ok(doc);
        }
        let (mut doc, adapter) = Self::scan(doc_id, source, None, false)?;
        adapter.labels.resolve(&mut doc, adapter.refs)?;
        Ok(doc)
    }

    /// Parse an in-memory multi-file corpus (`doc_id -> source`), automatically discovering
    /// multi-file LaTeX `\begin{document}` + `\input`/`\include` projects, expanding safe
    /// zero-arg preamble symbol macros, resolving cross-file `\label` + `\Cref`/`% babelea:requires`
    /// premise edges, and running multi-file Lean 4 taint propagation.
    pub fn parse_project(inputs: BTreeMap<String, String>) -> Result<Vec<Self>, String> {
        project_docs(inputs)
    }

    /// Discover and parse all supported academic/formal proof files under `dir`, rejecting
    /// symlinks escaping `dir` and any `\input{../...}` path-traversal attempts.
    pub fn parse_directory(dir: &Path) -> Result<Vec<Self>, String> {
        if !dir.is_dir() {
            return Err(format!("`{}` is not a directory", dir.display()));
        }
        let canonical_root = dir.canonicalize().map_err(|e| e.to_string())?;
        let mut paths = BTreeSet::new();
        collect_supported_files(dir, &mut paths)?;
        let mut inputs = BTreeMap::new();
        for file in paths {
            let rel = file
                .strip_prefix(dir)
                .map_err(|e| e.to_string())?
                .components()
                .map(|part| match part {
                    Component::Normal(name) => name.to_str(),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
                .ok_or("invalid relative document path")?
                .join("/");
            let canonical_file = file.canonicalize().map_err(|e| e.to_string())?;
            if !canonical_file.starts_with(&canonical_root) || !canonical_file.is_file() {
                return Err(format!(
                    "rejected document escaping project root: `{rel}`"
                ));
            }
            let content =
                fs::read_to_string(&canonical_file).map_err(|e| format!("{rel}: {e}"))?;
            inputs.insert(rel, content);
        }
        if inputs.is_empty() {
            return Err("no supported academic or formal proof files found".into());
        }
        project_docs(inputs)
    }

    fn scan<'a>(
        doc_id: &str,
        source: &str,
        shared: Option<&'a Notation>,
        strip_resolved_imports: bool,
    ) -> Result<(Self, Adapter<'a>), String> {
        let ext = doc_id
            .rsplit_once('.')
            .map_or("", |(_, ext)| ext)
            .to_ascii_lowercase();
        let html = matches!(ext.as_str(), "htm" | "html");
        let tex = match ext.as_str() {
            "tex" | "latex" => true,
            "md" | "markdown" | "txt" | "htm" | "html" => false,
            _ => source.contains(r"\begin{") || source.contains(r"\ref{") || source.contains(r"\Cref{"),
        };
        let input = if html {
            Cow::Owned(research_html(source)?)
        } else {
            Cow::Borrowed(source)
        };
        let (mut text, mut directives) = if tex || input.contains("babelea:requires") {
            tex_source(&input, tex)
        } else {
            (input.into_owned(), Vec::new())
        };

        if tex {
            enforce_safe_tex_imports_in_buffer(doc_id, &text)?;
        }

        let mut adapter = Adapter::default();
        if tex {
            tex_body(
                &mut text,
                &mut directives,
                shared.is_none().then(|| adapter.notation.to_mut()),
            );
            if strip_resolved_imports {
                strip_single_line_tex_imports(&mut text, &mut directives);
            }
            let active_notation: &Notation = match shared {
                Some(n) => n,
                None => &adapter.notation,
            };
            let safe_map: BTreeMap<&str, &str> = active_notation
                .iter()
                .filter_map(|(k, v)| Some((k.as_str(), v.as_deref()?)))
                .collect();
            if !safe_map.is_empty() {
                text = expand_macros_preserving_directives(&text, &mut directives, &safe_map);
            }
        }

        if text.len() > u32::MAX as usize || doc_id.is_empty() {
            return Err("invalid document ID or extracted length".into());
        }

        let mut extractor_id = if html {
            "research-html/2".to_string()
        } else if tex || text != source {
            "tex-comments/2".to_string()
        } else {
            "utf8/1".to_string()
        };

        if let Some(names) = shared {
            adapter.notation = Cow::Borrowed(names);
        }
        let used_macros: BTreeMap<&str, &str> = adapter
            .notation
            .iter()
            .filter_map(|(k, v)| {
                let body = v.as_deref()?;
                (source.contains(&format!("\\{k}"))).then_some((k.as_str(), body))
            })
            .collect();
        if !used_macros.is_empty() {
            let mut h = Hasher256::new();
            for (name, decl) in used_macros {
                h.update(&hash256(name.as_bytes()));
                h.update(&hash256(decl.as_bytes()));
            }
            extractor_id.push_str("+notation/1-");
            extractor_id.push_str(&hex_encode_32(&h.finalize()));
        }

        let mut doc = Self {
            doc_id: doc_id.into(),
            source_sha256: hash256(source.as_bytes()),
            extracted_sha256: hash256(text.as_bytes()),
            extractor_id,
            structure_version: STRUCTURE_VERSION,
            extracted: text,
            occurrences: Vec::new(),
            edges: Vec::new(),
        };
        adapter.scan(&mut doc, directives)?;
        Ok((doc, adapter))
    }

    /// Borrow the exact raw UTF-8 span of `o` inside `self.extracted`.
    #[inline]
    pub fn raw(&self, o: &Occurrence) -> &str {
        &self.extracted[o.byte_span.0 as usize..o.byte_span.1 as usize]
    }

    /// Unwrap physical line breaks inside `o` into single-space-normalized text.
    pub fn text(&self, o: &Occurrence) -> String {
        self.raw(o)
            .lines()
            .map(str::trim)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Evaluate intra-document `proof_eligible` for `occ_id`, requiring `occ_id` and every
    /// intra-document prerequisite in its transitive closure to have `uncertainty_flags == 0`
    /// and `!is_local()`.
    pub fn proof_eligible(&self, occ_id: u64) -> bool {
        let by_id: HashMap<u64, &Occurrence> =
            self.occurrences.iter().map(|o| (o.occ_id, o)).collect();
        let Some(&root) = by_id.get(&occ_id) else {
            return false;
        };
        if !root.proof_eligible() {
            return false;
        }
        let mut visited = HashSet::new();
        let mut stack = vec![occ_id];
        visited.insert(occ_id);
        while let Some(cur) = stack.pop() {
            for edge in &self.edges {
                if edge.from_occ == cur && edge.kind.is_prerequisite() {
                    let Some(&target) = by_id.get(&edge.to_occ) else {
                        return false;
                    };
                    if !target.proof_eligible() {
                        return false;
                    }
                    if visited.insert(edge.to_occ) {
                        stack.push(edge.to_occ);
                    }
                }
            }
        }
        true
    }
}

fn collect_supported_files(dir: &Path, out: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let typ = entry.file_type().map_err(|e| e.to_string())?;
        if skip_repository_entry(&entry.file_name(), typ.is_dir()) {
            continue;
        }
        let path = entry.path();
        if typ.is_dir() {
            collect_supported_files(&path, out)?;
        } else if typ.is_file()
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "lean" | "md" | "markdown" | "tex" | "latex" | "sty" | "txt" | "html" | "htm"
                )
            })
        {
            out.insert(path);
        }
    }
    Ok(())
}

fn outer_comma(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' | ';' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn strip_markdown_emphasis(s: &str) -> &str {
    let mut cur = s.trim_start();
    for marker in ["**", "__", "*", "_"] {
        if let Some(rest) = cur.strip_prefix(marker) {
            cur = rest;
            break;
        }
    }
    cur
}

fn match_run_in_formal_role(low: &str) -> Option<OccurrenceRole> {
    for (prefixes, role) in [
        (
            &["theorem ", "theorem:", "conjecture ", "conjecture:"][..],
            OccurrenceRole::Theorem,
        ),
        (&["lemma ", "lemma:"][..], OccurrenceRole::Lemma),
        (
            &["proposition ", "proposition:"][..],
            OccurrenceRole::Proposition,
        ),
        (&["corollary ", "corollary:"][..], OccurrenceRole::Corollary),
    ] {
        if prefixes.iter().any(|p| low.starts_with(p)) {
            return Some(role);
        }
    }
    None
}

fn classify(text: &str, env: &str) -> (OccurrenceRole, bool) {
    let stripped = strip_markdown_emphasis(text);
    let low = stripped.to_lowercase();
    let starts = |words: &[&str]| words.iter().any(|w| low.starts_with(w));

    if matches!(env, "assumption" | "hypothesis")
        || starts(&[
            "assume ",
            "we assume ",
            "suppose ",
            "throughout ",
            "let ",
            "assumption ",
            "assumption:",
            "hypothesis ",
            "hypothesis:",
        ])
    {
        let consequent = low.contains(" then ")
            || low.contains(",then ")
            || low.contains(" implies ")
            || outer_comma(&low).is_some_and(|i| {
                let tail = low[i + 1..].trim_start();
                !low.starts_with("throughout ")
                    && !tail.starts_with("and ")
                    && (tail.starts_with("the ")
                        || tail.starts_with("we ")
                        || tail.split_whitespace().any(|w| {
                            matches!(
                                w.trim_end_matches('.'),
                                "is" | "are"
                                    | "holds"
                                    | "falls"
                                    | "increases"
                                    | "decreases"
                                    | "converges"
                                    | "has"
                                    | "must"
                                    | "can"
                                    | "will"
                            )
                        }))
            });
        if !consequent {
            let role = if theorem_env(env) {
                formal_claim_role(env)
            } else {
                OccurrenceRole::Assumption
            };
            return (role, true);
        }
    }

    if theorem_env(env) {
        return (formal_claim_role(env), false);
    }
    if let Some(formal_role) = match_run_in_formal_role(&low) {
        return (formal_role, false);
    }
    if env == "definition"
        || starts(&[
            "definition ",
            "definition:",
            "define ",
            "we define ",
            "denote ",
            "we denote ",
        ])
    {
        return (OccurrenceRole::Definition, false);
    }
    if starts(&["case ", "case:", "otherwise:", "except ", "unless "]) {
        return (OccurrenceRole::CaseClause, false);
    }
    if starts(&[
        "experiment ",
        "experimental result",
        "results:",
        "we measured ",
        "we observed ",
    ]) {
        return (OccurrenceRole::ExperimentResult, false);
    }
    (OccurrenceRole::Prose, false)
}

fn command(s: &str) -> Option<(&str, &str, usize)> {
    let n = 1 + s
        .strip_prefix('\\')?
        .bytes()
        .take_while(u8::is_ascii_alphabetic)
        .count();
    let rest = s[n..].trim_start_matches('*').trim_start();
    let arg = rest.strip_prefix('{')?;
    let mut level = 0usize;
    for (i, c) in arg.char_indices() {
        match c {
            '{' => level += 1,
            '}' if level == 0 => return Some((&s[1..n], &arg[..i], s.len() - rest.len() + i + 2)),
            '}' => level -= 1,
            _ => {}
        }
    }
    None
}

/// Detect whether a period `.` at the end of `current_occ_slice` is a run-in theorem/lemma header
/// period such as `"Theorem 1."` or `"**Lemma 2.1 (Stability).**"` rather than a sentence terminator.
fn is_run_in_header_period(current_occ_slice: &str, after_dot: &str) -> bool {
    let next_trimmed = after_dot.trim_start_matches(['*', '_']).trim_start();
    if next_trimmed.is_empty() || next_trimmed.starts_with("\\end{") {
        return false;
    }
    let clean = strip_markdown_emphasis(current_occ_slice)
        .trim()
        .trim_end_matches(['*', '_'])
        .trim();
    if clean.is_empty() || clean.len() > 64 || clean.contains('\n') {
        return false;
    }
    let mut parts = clean.split_whitespace();
    let Some(head) = parts.next() else {
        return false;
    };
    if !matches!(
        head.to_ascii_lowercase().as_str(),
        "theorem"
            | "lemma"
            | "proposition"
            | "corollary"
            | "assumption"
            | "hypothesis"
            | "definition"
            | "claim"
            | "conjecture"
            | "remark"
            | "example"
    ) {
        return false;
    }
    let rest: Vec<&str> = parts.collect();
    if rest.is_empty() {
        return true;
    }
    // First token after `Theorem`/`Lemma` must look like a number/letter tag (`1`, `2.1`, `A`, `(1)`)
    // and none of the tokens may be a finite prose verb.
    let tag = rest[0].trim_matches(['(', ')', '*', '_']);
    let valid_tag = !tag.is_empty()
        && tag.len() <= 12
        && (tag.bytes().any(|b| b.is_ascii_digit())
            || (tag.len() <= 3 && tag.bytes().all(|b| b.is_ascii_uppercase())));
    valid_tag
        && !rest.iter().any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "is" | "are" | "holds" | "follows" | "converges" | "implies" | "has"
            )
        })
}

fn continues_after_period(text: &str, occ_start: usize, dot: usize) -> bool {
    if is_non_terminal_period(text.as_bytes(), dot) {
        return true;
    }
    let before = &text[..dot];
    let after = text[dot + 1..].trim_start();
    if after.is_empty() || after.starts_with("\\label{") {
        return false;
    }
    if occ_start <= dot && is_run_in_header_period(&text[occ_start..dot], &text[dot + 1..]) {
        return true;
    }
    let mut words = before
        .rsplit(|c: char| !c.is_ascii_alphabetic() && c != '.')
        .filter(|s| !s.is_empty());
    let word = words.next().unwrap_or("").to_ascii_lowercase();
    match word.as_str() {
        "al" => words.next().is_some_and(|w| w.eq_ignore_ascii_case("et")),
        "e.g" | "i.e" | "vs" | "cf" => true,
        "fig" | "figs" | "eq" | "eqs" | "thm" | "thms" | "lem" | "lems" | "prop" | "cor"
        | "def" | "sec" | "secs" | "app" | "ref" | "refs" | "vol" | "no" => {
            after.starts_with(['(', '[', '$', '\\'])
                || after.starts_with(|c: char| c.is_ascii_digit())
                || after
                    .split(|c: char| !c.is_ascii_alphabetic())
                    .next()
                    .is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_uppercase()))
        }
        _ => false,
    }
}

impl Labels {
    fn bind(&mut self, name: String, targets: Vec<u64>, formal: bool) {
        self.bindings
            .entry(name)
            .and_modify(|v| {
                v.targets = targets.clone();
                v.formal = formal;
            })
            .or_insert(LabelBinding { targets, formal });
    }

    fn resolve(&self, doc: &mut ResearchDocIR, refs: Vec<Reference>) -> Result<(), String> {
        let occurrences = doc.occurrences.len();
        for (i, label, intent) in refs {
            let o = &mut doc.occurrences[i];
            if let Some(binding) = self
                .bindings
                .get(label.as_ref())
                .filter(|v| !v.targets.is_empty() && !v.targets.contains(&o.occ_id))
            {
                let targets = &binding.targets;
                let required = match intent {
                    RefIntent::Mention => false,
                    RefIntent::Inferred => binding.formal,
                    RefIntent::Directive => true,
                };
                let kind = if required && !targets.iter().any(|id| self.informal.contains(id)) {
                    DependencyKind::Requires
                } else {
                    DependencyKind::RefersTo
                };
                check_graph(&doc.doc_id, occurrences, doc.edges.len() + targets.len())?;
                for &target in targets {
                    doc.edges.push(DependencyEdge {
                        from_occ: o.occ_id,
                        to_occ: target,
                        kind,
                    });
                }
            } else {
                o.uncertainty_flags |= UNRESOLVED_REF;
            }
        }
        let mut seen = HashSet::new();
        doc.edges
            .retain(|e| seen.insert((e.from_occ, e.to_occ, e.kind as u8)));
        Ok(())
    }
}

impl Adapter<'_> {
    fn heading(&mut self, doc: &mut ResearchDocIR, level: usize, name: &str) {
        while self.scopes.len() > 1 {
            let frame = self.scopes.last().unwrap();
            if frame.heading_level > 0 && frame.heading_level < level {
                break;
            }
            if !frame.env.is_empty() {
                Self::flag_from(doc, frame.start);
            }
            self.scopes.pop();
        }
        self.scopes.push(Scope {
            heading_level: level,
            name: name.trim().into(),
            ..Scope::default()
        });
        self.last_claim = None;
        self.table_header.clear();
    }

    fn flag_from(doc: &mut ResearchDocIR, start: usize) {
        for o in &mut doc.occurrences[start..] {
            o.uncertainty_flags |= TRUNCATED_SPAN;
        }
    }

    fn begin(&mut self, doc: &ResearchDocIR, env: &str) {
        self.scopes.push(Scope {
            env: env.to_owned(),
            name: format!("\\begin{{{env}}}"),
            owner: self.last_claim,
            start: doc.occurrences.len(),
            ..Scope::default()
        });
    }

    fn end(&mut self, doc: &mut ResearchDocIR, env: &str) {
        if let Some(pos) = self.scopes.iter().rposition(|f| f.env == env) {
            if self.scopes.len() != pos + 1 {
                Self::flag_from(doc, self.scopes[pos].start);
            }
            let old = self.scopes.remove(pos);
            self.scopes.truncate(pos);
            if matches!(env, "remark" | "example") {
                self.labels
                    .informal
                    .extend(doc.occurrences[old.start..].iter().map(|o| o.occ_id));
                self.last_claim = old.owner;
            }
            if !old.group.is_empty() {
                let members = &doc.occurrences[old.start..];
                let mut targets: Vec<_> = members
                    .iter()
                    .filter(|o| {
                        !o.is_local()
                            && o.scope_path.len() == pos
                            && match env {
                                "assumption" | "hypothesis" | "definition" => o.is_hypothesis(),
                                "case" => o.role == OccurrenceRole::CaseClause,
                                "remark" | "example" => true,
                                _ => {
                                    (o.role.is_formal_claim() || o.role == OccurrenceRole::Prose)
                                        && !old.assumptions.contains(&o.occ_id)
                                }
                            }
                    })
                    .map(|o| o.occ_id)
                    .collect();
                if targets.is_empty() && theorem_env(env) {
                    targets.extend(
                        members
                            .iter()
                            .filter(|o| !o.is_local() && o.scope_path.len() == pos)
                            .map(|o| o.occ_id),
                    );
                }
                if targets.len() > 128 {
                    Self::flag_from(doc, old.start);
                } else {
                    for label in old.group {
                        self.labels.bind(label, targets.clone(), formal_env(env));
                    }
                }
            }
            if matches!(env, "definition" | "assumption" | "hypothesis") {
                let parent = self.scopes.last_mut().unwrap();
                parent.assumptions.extend(old.assumptions);
                parent.definitions.extend(old.definitions);
            }
        }
    }

    fn emit(
        &mut self,
        doc: &mut ResearchDocIR,
        start: usize,
        end: usize,
        cell: bool,
    ) -> Result<Option<u64>, String> {
        use DependencyKind::*;
        let raw = &doc.extracted[start..end];
        let text = raw.trim();
        if text.is_empty() {
            return Ok(None);
        }
        let start = start + raw.len() - raw.trim_start().len();
        let mut occ = Occurrence {
            occ_id: 0,
            byte_span: (start as u32, (start + text.len()) as u32),
            role: OccurrenceRole::Prose,
            scope_path: self.scopes[1..].iter().map(|s| s.name.clone()).collect(),
            uncertainty_flags: 0,
        };
        let folded = doc.text(&occ);
        let statement = folded
            .strip_prefix("- ")
            .or_else(|| folded.strip_prefix("* "))
            .unwrap_or(&folded);
        let proof = self
            .scopes
            .iter()
            .rev()
            .find(|s| s.env == "proof")
            .map(|s| s.owner);
        let informal = self
            .scopes
            .iter()
            .any(|s| matches!(s.env.as_str(), "remark" | "example"));
        let frame = self.scopes.last_mut().unwrap();
        let (role, is_premise) = if proof.is_some() {
            occ.uncertainty_flags |= PROOF_LOCAL;
            (OccurrenceRole::Proof, false)
        } else if cell {
            (OccurrenceRole::TableCell, false)
        } else if frame.env == "case" && frame.start == doc.occurrences.len() {
            (OccurrenceRole::CaseClause, false)
        } else {
            classify(statement, &frame.env)
        };
        occ.role = role;

        if occ.role == OccurrenceRole::CaseClause {
            let (a, d, r, parent) = *frame.case_base.get_or_insert((
                frame.assumptions.len(),
                frame.definitions.len(),
                frame.required_labels.len(),
                self.last_claim,
            ));
            frame.assumptions.truncate(a);
            frame.definitions.truncate(d);
            frame.required_labels.truncate(r);
            self.last_claim = parent;
        }

        if occ.role.is_formal_claim()
            || matches!(
                occ.role,
                OccurrenceRole::Prose | OccurrenceRole::ExperimentResult
            )
        {
            self.refs.extend(
                frame
                    .required_labels
                    .iter()
                    .map(|label| (doc.occurrences.len(), label.clone(), RefIntent::Inferred)),
            );
        }

        if text.contains('\u{fffd}') {
            occ.uncertainty_flags |= OCR_AMBIGUOUS;
        }

        let formal_label = (formal_env(&frame.env) || occ.role.is_formal_claim() || occ.role.is_hypothesis())
            && !text.contains(r"\begin{");

        for (i, _) in text.match_indices('\\') {
            if is_escaped_by_odd_backslashes(text.as_bytes(), i) {
                continue;
            }
            let cmd = &text[i..];
            let word = cmd[1..]
                .split(|c: char| !c.is_ascii_alphabetic())
                .next()
                .unwrap_or("");
            if let Some(decl) = self.notation.get(word) {
                if decl.is_none() {
                    occ.uncertainty_flags |= MACRO_UNEXPANDED;
                }
                continue;
            }
            match word {
                w if bibliography(w) => {
                    if citation(cmd).is_none() {
                        occ.uncertainty_flags |= UNRESOLVED_REF;
                    }
                }
                "ref" | "eqref" | "autoref" | "Autoref" | "cref" | "Cref" | "cpageref"
                | "Cpageref" | "pageref" => {
                    if let Some((_, labels, n)) = command(cmd) {
                        let must = proof.is_none()
                            && !informal
                            && !matches!(word, "cpageref" | "Cpageref" | "pageref")
                            && mandatory_ref(&text[..i], word, &cmd[n..]);
                        if labels.len() > 2048 || labels.split(',').count() > 32 {
                            occ.uncertainty_flags |= UNRESOLVED_REF;
                            continue;
                        }
                        for label in labels.split(',').map(str::trim) {
                            if !key(label) {
                                occ.uncertainty_flags |= UNRESOLVED_REF;
                                continue;
                            }
                            let label = Rc::<str>::from(label);
                            let kind = if must {
                                RefIntent::Inferred
                            } else {
                                RefIntent::Mention
                            };
                            if must
                                && theorem_env(&frame.env)
                                && (is_premise || explicit_requirement(&text[..i]))
                            {
                                frame.required_labels.push(label.clone());
                            }
                            self.refs.push((doc.occurrences.len(), label, kind));
                        }
                    } else {
                        occ.uncertainty_flags |= UNRESOLVED_REF;
                    }
                }
                "label" => {
                    if let Some((_, label, _)) = command(cmd) {
                        self.pending_labels.push((label.into(), formal_label));
                    }
                }
                "begin" | "end"
                    if command(cmd).is_some_and(|(_, env, _)| {
                        matches!(
                            env.trim_end_matches('*'),
                            "math"
                                | "displaymath"
                                | "equation"
                                | "align"
                                | "aligned"
                                | "split"
                                | "gather"
                                | "gathered"
                                | "multline"
                                | "cases"
                                | "array"
                                | "matrix"
                                | "pmatrix"
                                | "bmatrix"
                                | "Bmatrix"
                                | "vmatrix"
                                | "Vmatrix"
                                | "smallmatrix"
                        )
                    }) => {}
                "" if cmd.starts_with(r"\%") || cmd.starts_with(r"\\") => {}
                w if is_known_math_control(w) => {}
                _ => occ.uncertainty_flags |= MACRO_UNEXPANDED,
            }
        }

        let id = occ
            .identity(doc)
            .expect("scanner emitted a valid non-empty UTF-8 range");
        occ.occ_id = id;
        for (label, formal) in std::mem::take(&mut self.pending_labels) {
            self.labels.bind(label, vec![id], formal);
        }

        let mut link = |target, kind| {
            doc.edges.push(DependencyEdge {
                from_occ: id,
                to_occ: target,
                kind,
            });
        };
        for f in &self.scopes {
            for &target in &f.assumptions {
                link(target, Requires);
            }
            for &target in &f.definitions {
                link(target, Defines);
            }
            if let Some(case) = f.case {
                if occ.role != OccurrenceRole::CaseClause {
                    link(case, CaseOf);
                }
            }
        }

        if let Some(proof_owner) = proof {
            if let Some(owner) = proof_owner {
                link(owner, ProofLocal);
            }
        } else {
            let frame = self.scopes.last_mut().unwrap();
            if is_premise && !matches!(frame.env.as_str(), "remark" | "example") {
                frame.assumptions.push(id);
            }
            match occ.role {
                OccurrenceRole::Definition => frame.definitions.push(id),
                OccurrenceRole::CaseClause => {
                    if let Some(owner) = self.last_claim {
                        let exception = ["except ", "unless "]
                            .iter()
                            .any(|s| folded.to_lowercase().starts_with(s));
                        link(owner, if exception { ExceptionTo } else { CaseOf });
                    }
                    frame.case = Some(id);
                }
                r if !is_premise
                    && (r.is_formal_claim()
                        || matches!(
                            r,
                            OccurrenceRole::Prose | OccurrenceRole::ExperimentResult
                        )) =>
                {
                    self.last_claim = Some(id);
                }
                _ => {}
            }
        }

        check_graph(
            &doc.doc_id,
            doc.occurrences.len() + 1,
            doc.edges.len() + self.refs.len(),
        )?;
        doc.occurrences.push(occ);
        Ok(Some(id))
    }

    fn table(&mut self, doc: &mut ResearchDocIR, start: usize, end: usize) -> Result<(), String> {
        let line = &doc.extracted[start..end];
        if line.chars().all(|c| "| :-\t\r".contains(c)) {
            return Ok(());
        }
        let mut cells = Vec::new();
        let bars: Vec<_> = line.match_indices('|').map(|(k, _)| start + k).collect();
        for pair in bars.windows(2) {
            let cell = self.emit(doc, pair[0] + 1, pair[1], true)?;
            if let Some(id) = cell {
                for &target in self
                    .table_header
                    .get(cells.len())
                    .into_iter()
                    .chain(cells.first())
                    .flatten()
                {
                    doc.edges.push(DependencyEdge {
                        from_occ: id,
                        to_occ: target,
                        kind: DependencyKind::TableCondition,
                    });
                }
            }
            cells.push(cell);
        }
        if self.table_header.is_empty() {
            self.table_header = cells;
        }
        check_graph(
            &doc.doc_id,
            doc.occurrences.len(),
            doc.edges.len() + self.refs.len(),
        )
    }

    fn scan(
        &mut self,
        doc: &mut ResearchDocIR,
        directives: Vec<(usize, bool, String)>,
    ) -> Result<(), String> {
        self.scopes.push(Scope::default());
        let mut i = 0usize;
        let mut start = 0usize;
        let mut line_start = true;
        let mut postfix_target = None;

        while i < doc.extracted.len() {
            check_limit(&doc.doc_id, "scopes", self.scopes.len() as u64, 128)?;
            let s = &doc.extracted[i..];
            let c = s.chars().next().unwrap();

            if line_start && !matches!(c, ' ' | '\t' | '\r') {
                line_start = false;
                let hashes = s.bytes().take_while(|b| *b == b'#').count();
                let heading =
                    (1..=6).contains(&hashes) && s[hashes..].starts_with(char::is_whitespace);
                let table = s.starts_with('|')
                    && s.lines()
                        .next()
                        .is_some_and(|line| line.trim_end().ends_with('|'));
                if !table {
                    self.table_header.clear();
                }
                let s_no_emph = strip_markdown_emphasis(s);
                let structural = [
                    "Assume ",
                    "Assumption ",
                    "Assumption:",
                    "Hypothesis ",
                    "Hypothesis:",
                    "Suppose ",
                    "Throughout ",
                    "Theorem ",
                    "Theorem:",
                    "Definition ",
                    "Definition:",
                    "Lemma ",
                    "Lemma:",
                    "Proposition ",
                    "Proposition:",
                    "Corollary ",
                    "Corollary:",
                    "Case ",
                    "Proof.",
                    "Proof:",
                ]
                .iter()
                .any(|prefix| s_no_emph.starts_with(prefix));

                if structural
                    || heading
                    || table
                    || c == '\n'
                    || s.starts_with("- ")
                    || s.starts_with("* ")
                {
                    postfix_target = None;
                    let end = i + s.find('\n').unwrap_or(s.len());
                    self.emit(doc, start, i, false)?;
                    if heading {
                        let name = doc.extracted[i + hashes..end].to_owned();
                        self.heading(doc, hashes, &name);
                        i = end;
                    } else if table {
                        self.table(doc, i, end)?;
                        i = end;
                    }
                    start = i;
                    if heading || table {
                        continue;
                    }
                }
            }

            if c == '$' {
                if let Some(end) = find_inline_math_end_on_line(doc.extracted.as_bytes(), i) {
                    i = end;
                    continue;
                }
            }

            if c == '\\' {
                if let Some(n) = citation(&doc.extracted[i..]) {
                    i += n;
                    continue;
                }
                if let Some((word, arg, n)) = command(&doc.extracted[i..]) {
                    let level = match word {
                        "section" => 1,
                        "subsection" => 2,
                        "subsubsection" => 3,
                        _ => 0,
                    };
                    let env = arg.trim_end_matches('*');
                    let marker = matches!(word, "begin" | "end")
                        && (formal_env(env) || matches!(env, "proof" | "remark" | "example"));
                    if level > 0
                        || marker
                        || (word == "label" && doc.extracted[start..i].trim().is_empty())
                    {
                        let key_word = word.to_owned();
                        let name = if marker { env } else { arg }.to_owned();
                        self.emit(doc, start, i, false)?;
                        if key_word != "label" {
                            postfix_target = None;
                        }
                        if level > 0 {
                            self.heading(doc, level, &name);
                        } else if key_word == "begin" {
                            self.begin(doc, &name);
                        } else if key_word == "end" {
                            self.end(doc, &name);
                        } else if let Some(id) = postfix_target {
                            let formal = self
                                .scopes
                                .last()
                                .is_some_and(|f| formal_env(&f.env))
                                || doc
                                    .occurrences
                                    .last()
                                    .is_some_and(|o| o.role.is_formal_claim() || o.role.is_hypothesis());
                            self.labels.bind(name, vec![id], formal);
                        } else if self.scopes.last().is_some_and(|f| {
                            !f.env.is_empty()
                                && f.env != "proof"
                                && f.start == doc.occurrences.len()
                        }) {
                            let group = &mut self.scopes.last_mut().unwrap().group;
                            if group.len() >= 16 {
                                return Err("too many group labels".into());
                            }
                            group.push(name);
                        } else {
                            self.pending_labels.push((name, false));
                        }
                        i += n;
                        if key_word == "begin" {
                            let rest = doc.extracted[i..].trim_start();
                            if rest.starts_with('[') {
                                let skip = note(rest).ok_or("invalid run-in title")?;
                                i = doc.extracted.len() - rest.len() + skip;
                            }
                        }
                        start = i;
                        continue;
                    }
                }
            }

            let s = &doc.extracted[i..];
            if matches!(c, 'P' | 'p' | 'Q' | 'q' | '□' | '∎')
                && (i == start
                    || doc.extracted[..i].ends_with(char::is_whitespace)
                    || matches!(c, '□' | '∎'))
            {
                if let Some(m) = ["Proof.", "Proof:", "Q.E.D.", "QED.", "QED", "□", "∎"]
                    .into_iter()
                    .find(|m| {
                        s.get(..m.len()).is_some_and(|x| x.eq_ignore_ascii_case(m))
                            && (*m != "QED" || !s[m.len()..].starts_with(char::is_alphanumeric))
                    })
                {
                    let begin = m.starts_with('P');
                    if !begin
                        || doc.extracted[start..i].trim().is_empty()
                        || doc.extracted[..i]
                            .trim_end_matches([' ', '\t'])
                            .ends_with('\n')
                    {
                        self.emit(doc, start, i, false)?;
                        postfix_target = None;
                        if begin {
                            self.begin(doc, "proof");
                        } else {
                            self.end(doc, "proof");
                        }
                        i += m.len();
                        start = i;
                        continue;
                    }
                }
            }

            i += c.len_utf8();
            if c == '\n' {
                line_start = true;
            }
            if matches!(c, '.' | '?' | '!' | '。' | '．' | '！' | '？')
                && (i == doc.extracted.len()
                    || doc.extracted[i..].starts_with(char::is_whitespace)
                    || doc.extracted[i..].starts_with('\\')
                    || !c.is_ascii())
                && (c != '.' || !continues_after_period(&doc.extracted, start, i - 1))
            {
                postfix_target = self.emit(doc, start, i, false)?;
                start = i;
            }
        }

        self.emit(doc, start, i, false)?;
        if let Some(f) = self.scopes.iter().find(|s| !s.env.is_empty()) {
            Self::flag_from(doc, f.start);
        }

        for (pos, forward, label) in directives {
            let next = doc
                .occurrences
                .partition_point(|o| (o.byte_span.0 as usize) < pos);
            let idx = if forward {
                next
            } else {
                next.checked_sub(1).ok_or("orphan requires directive")?
            };
            if idx >= doc.occurrences.len() {
                return Err("orphan requires directive".into());
            }
            self.refs.push((idx, label.into(), RefIntent::Directive));
        }

        check_limit(&doc.doc_id, "scopes", self.scopes.len() as u64, 128)?;
        check_graph(
            &doc.doc_id,
            doc.occurrences.len(),
            doc.edges.len() + self.refs.len(),
        )
    }
}

fn note(s: &str) -> Option<usize> {
    note_at(s, 0)
}

fn note_at(s: &str, depth: u8) -> Option<usize> {
    if depth > 8 || !s.starts_with('[') {
        return None;
    }
    let (mut brace, mut in_math) = (0u8, false);
    let mut i = 1usize;
    while i < s.len() && i < 2048 {
        let rest = &s[i..];
        if rest.starts_with("\n\n")
            || rest.starts_with("\r\n\r\n")
            || rest.starts_with(r"\begin{")
            || rest.starts_with(r"\end{")
            || (in_math && rest.starts_with(r"\label{"))
        {
            return None;
        }
        let c = rest.chars().next()?;
        match c {
            '\\' => {
                if brace == 0 && !in_math && bibliography(control(&rest[1..]).0) {
                    let n = citation_at(rest, depth + 1)?;
                    if rest[..n].contains("\n\n") {
                        return None;
                    }
                    i += n;
                } else {
                    i += 1 + rest[1..].chars().next()?.len_utf8();
                }
                continue;
            }
            '{' if brace == 16 => return None,
            '{' => brace += 1,
            '}' => brace = brace.checked_sub(1)?,
            '$' if brace == 0 => in_math = !in_math,
            ']' if brace == 0 && !in_math => return Some(i + 1),
            _ => {}
        }
        i += c.len_utf8();
    }
    None
}

pub(crate) fn key(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b":-_./+*=()&@".contains(&c))
}

fn bibliography(word: &str) -> bool {
    matches!(
        word,
        "cite"
            | "citep"
            | "citet"
            | "citealp"
            | "citealt"
            | "citeauthor"
            | "citeyear"
            | "parencite"
            | "textcite"
            | "autocite"
    )
}

fn citation(s: &str) -> Option<usize> {
    citation_at(s, 0)
}

fn citation_at(s: &str, depth: u8) -> Option<usize> {
    let n = 1 + s
        .strip_prefix('\\')?
        .bytes()
        .take_while(u8::is_ascii_alphabetic)
        .count();
    if !bibliography(&s[1..n]) {
        return None;
    }
    let mut rest = s[n..].strip_prefix('*').unwrap_or(&s[n..]).trim_start();
    for _ in 0..2 {
        if rest.starts_with('[') {
            let j = note_at(rest, depth)?;
            rest = rest[j..].trim_start();
        }
    }
    let a = rest.strip_prefix('{')?;
    let end = a.find('}')?;
    let keys = &a[..end];
    (keys.len() <= 2048 && keys.split(',').all(|l| key(l.trim())))
        .then_some(s.len() - rest.len() + end + 2)
}

fn preceding_reference(s: &str) -> Option<&str> {
    let j = s.rfind('\\')?;
    let (word, _, n) = command(&s[j..])?;
    (j + n == s.len()
        && matches!(
            word,
            "ref" | "cref" | "Cref" | "autoref" | "Autoref" | "eqref"
        ))
    .then(|| s[..j].trim_end())
}

fn strip_item_label(p: &str) -> &str {
    let Some((label, rest)) = p.strip_prefix('(').and_then(|s| s.split_once(") ")) else {
        return p;
    };
    if (1..=4).contains(&label.len())
        && (label.bytes().all(|c| c.is_ascii_digit())
            || (label.len() == 1 && label.as_bytes()[0].is_ascii_alphabetic())
            || label.bytes().all(|c| b"ivx".contains(&c)))
    {
        rest
    } else {
        p
    }
}

fn strip_run_in(p: &str) -> &str {
    let p = strip_item_label(p);
    let Some(end) = p.find("} ").or_else(|| p.find(": ")) else {
        return p;
    };
    if end > 48 {
        return p;
    }
    let head = p[..=end].trim_end_matches(':');
    let title = if let Some(group) = head.strip_suffix('}') {
        let tags = [
            r"{\bf ",
            r"{\it ",
            r"{\em ",
            r"\textbf{",
            r"\textit{",
            r"\emph{",
        ];
        let Some(text) = tags.into_iter().find_map(|tag| group.strip_prefix(tag)) else {
            return p;
        };
        text.trim_end_matches(':')
    } else {
        head
    };
    if title.is_empty()
        || !title
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '.'))
        || title.split_whitespace().any(|w| {
            matches!(
                w,
                "we" | "is" | "are" | "holds" | "follows" | "implies" | "requires" | "fails"
            )
        })
    {
        return p;
    }
    strip_item_label(&p[end + 2..])
}

fn mandatory_ref(prefix: &str, word: &str, suffix: &str) -> bool {
    if prefix.len() > 4096 {
        return false;
    }
    let lo = prefix
        .trim()
        .replace("\\\\", " ").replace(['~', '\u{a0}'], " ")
        .to_ascii_lowercase();
    let x = lo.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut p = x.as_str();
    let mut typed = matches!(word, "cref" | "Cref" | "autoref" | "Autoref");

    loop {
        if let Some((stem, noun)) = p.rsplit_once(' ') {
            if prerequisite_noun(noun) {
                typed = true;
                p = stem;
            }
        }
        let Some(prev) = p.strip_suffix(" and").or_else(|| p.strip_suffix(',')) else {
            break;
        };
        let Some(stem) = preceding_reference(prev.trim_end_matches(',')) else {
            return false;
        };
        p = stem;
    }

    if p.split(|c: char| !c.is_alphabetic() && c != '\'').any(|w| {
        matches!(
            w,
            "no" | "not"
                | "never"
                | "without"
                | "unless"
                | "neither"
                | "nor"
                | "cannot"
                | "don't"
                | "doesn't"
                | "unlike"
                | "instead"
                | "contrary"
                | "whether"
                | "if"
                | "avoid"
                | "avoiding"
                | "drop"
                | "dropping"
                | "relax"
                | "relaxing"
        )
    }) {
        return false;
    }

    let post = suffix
        .trim_start_matches(|c: char| c.is_whitespace() || c == '~')
        .chars()
        .take(64)
        .collect::<String>()
        .to_ascii_lowercase();
    if [
        "does not",
        "do not",
        "fails",
        "fail ",
        "is false",
        "is not",
        "never ",
        "or ",
        "not ",
        "are not",
        "doesn't",
        "don't",
        "cannot",
        "isn't",
        "is invalid",
        "is violated",
    ]
    .iter()
    .any(|x| post.starts_with(x))
    {
        return false;
    }

    let verb = p
        .rsplit_once(" and ")
        .filter(|(prev, _)| preceding_reference(prev.trim_end_matches(',')).is_some())
        .map_or_else(|| strip_run_in(p), |(_, local)| local)
        .trim_end_matches(',');

    match verb {
        "under" | "given" | "assuming" | "assume" | "requires" | "we assume" => true,
        "suppose" => {
            post.starts_with("holds.")
                || post.starts_with("holds,")
                || post.starts_with("hold.")
                || post.starts_with("hold,")
        }
        "by" | "from" | "via" => typed,
        _ => {
            if verb.ends_with(" holds under")
                || verb.ends_with(" under")
                || verb.ends_with(" given")
                || verb.ends_with(" assuming")
                || verb.ends_with(" requires")
                || explicit_requirement(prefix)
            {
                true
            } else if verb.ends_with(" by") || verb.ends_with(" from") || verb.ends_with(" via") {
                typed
            } else {
                false
            }
        }
    }
}

fn control(s: &str) -> (&str, &str) {
    s.split_at(s.bytes().take_while(u8::is_ascii_alphabetic).count())
}

fn changes_meaning(word: &str) -> bool {
    matches!(
        word,
        "def"
            | "gdef"
            | "edef"
            | "xdef"
            | "let"
            | "futurelet"
            | "renewcommand"
            | "newcommand"
            | "providecommand"
            | "DeclareMathOperator"
            | "DeclareRobustCommand"
            | "NewDocumentCommand"
            | "RenewDocumentCommand"
            | "ProvideDocumentCommand"
            | "DeclareDocumentCommand"
            | "NewExpandableDocumentCommand"
            | "RenewExpandableDocumentCommand"
            | "ProvideExpandableDocumentCommand"
            | "DeclareExpandableDocumentCommand"
            | "csname"
            | "catcode"
            | "input"
            | "include"
            | "write"
    )
}

fn safe_notation(mut s: &str) -> bool {
    if s.len() > 128
        || s.trim().is_empty()
        || s.contains('#')
        || s.split(|c: char| !c.is_alphabetic())
            .any(|word| matches!(word.to_ascii_lowercase().as_str(), "not" | "never" | "no"))
    {
        return false;
    }
    let mut letters = String::new();
    while let Some(c) = s.chars().next() {
        s = &s[c.len_utf8()..];
        match c {
            '\\' if s.starts_with([',', ';', ':', '!']) => s = &s[1..],
            '\\' => {
                let (w, rest) = control(s);
                if !GREEK_CONTROLS.contains(&w.to_ascii_lowercase().as_str())
                    && !matches!(
                        w,
                        "mathbb"
                            | "mathcal"
                            | "mathbf"
                            | "mathrm"
                            | "mathsf"
                            | "mathtt"
                            | "mathfrak"
                            | "mathscr"
                            | "boldsymbol"
                            | "bm"
                            | "operatorname"
                            | "text"
                            | "textrm"
                            | "textit"
                            | "textbf"
                            | "hat"
                            | "widehat"
                            | "tilde"
                            | "widetilde"
                            | "bar"
                            | "overline"
                            | "underline"
                            | "vec"
                            | "dot"
                            | "ddot"
                            | "varepsilon"
                            | "vartheta"
                            | "varkappa"
                            | "varpi"
                            | "varrho"
                            | "varsigma"
                            | "varphi"
                            | "infty"
                            | "partial"
                            | "nabla"
                            | "ell"
                    )
                {
                    return false;
                }
                s = rest;
            }
            '{' | '}' => {}
            c if c.is_ascii_alphabetic() => letters.push(c.to_ascii_lowercase()),
            c if c.is_ascii_digit()
                || c.is_whitespace()
                || "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ_^-+*/().,'".contains(c) =>
            {
                letters.push(' ');
            }
            _ => return false,
        }
    }
    !letters
        .split_whitespace()
        .any(|w| matches!(w, "no" | "not" | "never"))
}

fn notation_body<'a>(name: &str, after_name: &'a str) -> Option<&'a str> {
    if is_known_math_control(name)
        || bibliography(name)
        || changes_meaning(name)
        || theorem_env(name)
        || matches!(
            name,
            "begin"
                | "end"
                | "label"
                | "section"
                | "subsection"
                | "subsubsection"
                | "ref"
                | "eqref"
                | "autoref"
                | "Autoref"
                | "cref"
                | "Cref"
                | "pageref"
                | "cpageref"
                | "Cpageref"
                | "no"
                | "never"
                | "proof"
                | "assumption"
                | "hypothesis"
                | "definition"
                | "remark"
                | "example"
        )
    {
        return None;
    }
    let body = after_name
        .trim_start()
        .strip_prefix('}')
        .and_then(|s| s.trim_start().strip_prefix('{'))?;
    let mut depth = 0usize;
    for (i, c) in body.char_indices().take(129) {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => return safe_notation(&body[..i]).then_some(&body[..i]),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

fn tex_body(
    text: &mut String,
    directives: &mut [(usize, bool, String)],
    notation: Option<&mut Notation>,
) {
    let Some((pre, raw)) = text.split_once(BEGIN_DOC) else {
        return;
    };
    let offset = pre.len() + BEGIN_DOC.len();
    let body = raw
        .trim_end()
        .strip_suffix(END_DOC)
        .unwrap_or(raw);
    if directives
        .iter()
        .any(|(pos, _, _)| *pos < offset || *pos > offset + body.len())
    {
        return;
    }
    for (pos, _, _) in directives {
        *pos -= offset;
    }
    if let Some(notation) = notation.filter(|_| {
        pre.len() <= MAX_PREAMBLE_BYTES && !raw.contains(BEGIN_DOC) && !text.contains("^^")
    }) {
        let dynamic = body.split('\\').skip(1).any(|s| {
            let w = control(s).0;
            changes_meaning(w) && !matches!(w, "input" | "include")
        });
        if !declarations(pre, true, notation) || dynamic {
            notation.values_mut().for_each(|v| *v = None);
        }
        revoke_shadowed_macros(notation);
    }
    *text = body.into();
}

fn revoke_shadowed_macros(notation: &mut Notation) {
    let shadowed: Vec<String> = notation
        .iter()
        .filter(|(_, decl)| {
            decl.as_deref()
                .is_some_and(|s| controls(s).any(|word| notation.contains_key(word)))
        })
        .map(|(name, _)| name.clone())
        .collect();
    for name in shadowed {
        notation.insert(name, None);
    }
}

fn declarations(pre: &str, preamble: bool, notation: &mut Notation) -> bool {
    let mut untrusted = pre.contains("^^");
    let mut depth = 0usize;
    let mut tail = pre;
    while let Some(c) = tail.chars().next() {
        tail = &tail[c.len_utf8()..];
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => untrusted = true,
            '}' => depth -= 1,
            '\\' => {
                let (word, rest) = control(tail);
                let had_star = rest.starts_with('*');
                tail = rest;
                if word.is_empty() {
                    if let Some(next) = tail.chars().next() {
                        tail = &tail[next.len_utf8()..];
                    }
                    continue;
                }
                if matches!(
                    word,
                    "expandafter" | "scantokens" | "endinput" | "makeatletter" | "write"
                ) || (preamble && depth == 0 && word.starts_with("if") && word != "iff")
                {
                    untrusted = true;
                }
                if !changes_meaning(word) {
                    continue;
                }
                if matches!(word, "input" | "include") {
                    continue;
                }
                if matches!(word, "catcode" | "csname" | "write") {
                    untrusted = true;
                    continue;
                }
                let arg = rest.strip_prefix('*').unwrap_or(rest).trim_start();
                let braced = arg.strip_prefix('{').map(str::trim_start);
                let Some(name_arg) = braced.unwrap_or(arg).strip_prefix('\\') else {
                    untrusted = true;
                    continue;
                };
                let (name, after_name) = control(name_arg);
                if name.is_empty() || name.len() > 32 {
                    continue;
                }
                let decl = if preamble
                    && depth == 0
                    && braced.is_some()
                    && matches!(word, "newcommand" | "providecommand" | "DeclareMathOperator")
                {
                    notation_body(name, after_name).map(|body| {
                        if word == "DeclareMathOperator" {
                            if had_star {
                                format!(r"\operatorname*{{{body}}}")
                            } else {
                                format!(r"\operatorname{{{body}}}")
                            }
                        } else {
                            body.to_string()
                        }
                    })
                } else {
                    None
                };
                notation
                    .entry(name.to_owned())
                    .and_modify(|v| *v = None)
                    .or_insert(decl);
            }
            _ => {}
        }
    }
    !untrusted && depth == 0
}

/// Public helper exposing deterministic single-pass zero-arg preamble symbol macro expansion
/// without arbitrary TeX execution. Returns `(expanded_body, macro_table)` where `None` entries in
/// `macro_table` denote parameterized, redefined, or unsafe macros left unexpanded.
pub fn expand_safe_preamble_macros(preamble: &str, body: &str) -> (String, Notation) {
    let (clean_pre, _) = tex_source(preamble, true);
    let mut notation = Notation::new();
    if clean_pre.len() <= MAX_PREAMBLE_BYTES && !clean_pre.contains("^^") {
        if !declarations(&clean_pre, true, &mut notation) {
            notation.values_mut().for_each(|v| *v = None);
        }
        revoke_shadowed_macros(&mut notation);
    }
    let safe_map: BTreeMap<&str, &str> = notation
        .iter()
        .filter_map(|(k, v)| Some((k.as_str(), v.as_deref()?)))
        .collect();
    let mut no_directives = Vec::new();
    let expanded = if safe_map.is_empty() {
        body.to_string()
    } else {
        expand_macros_preserving_directives(body, &mut no_directives, &safe_map)
    };
    (expanded, notation)
}

/// Expand safe zero-arg symbol macros in a single non-recursive pass while preserving exact
/// byte offsets of `% babelea:requires` directives and never altering `\label`/`\ref`/`\Cref`/`\begin`/`\end` arguments.
fn expand_macros_preserving_directives(
    body: &str,
    directives: &mut [(usize, bool, String)],
    macros: &BTreeMap<&str, &str>,
) -> String {
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 64);
    let mut dir_idx = 0usize;
    let mut i = 0usize;

    let flush_directives_up_to =
        |dir_idx: &mut usize, directives: &mut [(usize, bool, String)], in_pos: usize, out_len: usize| {
            while *dir_idx < directives.len() && directives[*dir_idx].0 <= in_pos {
                directives[*dir_idx].0 = out_len;
                *dir_idx += 1;
            }
        };

    while i < len {
        flush_directives_up_to(&mut dir_idx, directives, i, out.len());
        if bytes[i] == b'\\' {
            if i + 1 < len && !bytes[i + 1].is_ascii_alphabetic() {
                let next_ch_len = body[i + 1..].chars().next().map_or(1, char::len_utf8);
                let end = i + 1 + next_ch_len;
                while dir_idx < directives.len() && directives[dir_idx].0 < end {
                    directives[dir_idx].0 = out.len() + (directives[dir_idx].0 - i);
                    dir_idx += 1;
                }
                out.push_str(&body[i..end]);
                i = end;
                continue;
            }
            let (word, _) = control(&body[i + 1..]);
            let cmd_end = i + 1 + word.len();

            // Copy structural / reference commands (`\label{...}`, `\Cref{...}`, `\begin{...}`, etc.) verbatim.
            if matches!(
                word,
                "begin"
                    | "end"
                    | "label"
                    | "ref"
                    | "eqref"
                    | "autoref"
                    | "Autoref"
                    | "cref"
                    | "Cref"
                    | "pageref"
                    | "cpageref"
                    | "Cpageref"
            ) || bibliography(word)
            {
                if let Some((_, _, consumed)) = command(&body[i..]) {
                    let end = i + consumed;
                    while dir_idx < directives.len() && directives[dir_idx].0 < end {
                        directives[dir_idx].0 = out.len() + (directives[dir_idx].0 - i);
                        dir_idx += 1;
                    }
                    out.push_str(&body[i..end]);
                    i = end;
                    continue;
                }
            }

            if let Some(&replacement) = macros.get(word) {
                // Allow optional `{}` empty argument gobble right after zero-arg macro (`\R{}`).
                let final_end = if body[cmd_end..].starts_with("{}") {
                    cmd_end + 2
                } else {
                    cmd_end
                };
                flush_directives_up_to(&mut dir_idx, directives, final_end, out.len());
                out.push_str(replacement);
                i = final_end;
                continue;
            }

            while dir_idx < directives.len() && directives[dir_idx].0 < cmd_end {
                directives[dir_idx].0 = out.len() + (directives[dir_idx].0 - i);
                dir_idx += 1;
            }
            out.push_str(&body[i..cmd_end]);
            i = cmd_end;
            continue;
        }

        let run_s = i;
        i += 1;
        while i < len && bytes[i] != b'\\' {
            i += 1;
        }
        while dir_idx < directives.len() && directives[dir_idx].0 < i {
            directives[dir_idx].0 = out.len() + (directives[dir_idx].0 - run_s);
            dir_idx += 1;
        }
        out.push_str(&body[run_s..i]);
    }

    flush_directives_up_to(&mut dir_idx, directives, len, out.len());
    out
}

/// Remove standalone single-line `\input{...}` / `\include{...}` directives from multi-file
/// LaTeX member bodies while shifting `% babelea:requires` directive offsets cleanly.
fn strip_single_line_tex_imports(text: &mut String, directives: &mut [(usize, bool, String)]) {
    let mut out = String::with_capacity(text.len());
    let mut dir_idx = 0usize;
    let mut in_offset = 0usize;

    for line in text.split_inclusive('\n') {
        let line_len = line.len();
        let trimmed = line.trim();
        let is_import_line = command(trimmed).is_some_and(|(w, _, end)| {
            matches!(w, "input" | "include") && end == trimmed.len()
        });
        if is_import_line {
            while dir_idx < directives.len() && directives[dir_idx].0 <= in_offset + line_len {
                directives[dir_idx].0 = out.len();
                dir_idx += 1;
            }
            if line.ends_with('\n') {
                out.push('\n');
            }
        } else {
            while dir_idx < directives.len() && directives[dir_idx].0 < in_offset + line_len {
                directives[dir_idx].0 = out.len() + (directives[dir_idx].0 - in_offset);
                dir_idx += 1;
            }
            out.push_str(line);
        }
        in_offset += line_len;
    }
    while dir_idx < directives.len() {
        directives[dir_idx].0 = out.len();
        dir_idx += 1;
    }
    *text = out;
}

fn controls(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || loop {
        let (_, tail) = text.split_once('\\')?;
        let (word, rest) = control(tail);
        if !word.is_empty() {
            text = rest;
            return Some(word);
        }
        text = &rest[rest.chars().next()?.len_utf8()..];
    })
}

fn has_import_control(s: &str) -> bool {
    controls(s).any(|w| matches!(w, "input" | "include" | "includeonly"))
}

fn resolve_import_candidate(
    importer_id: &str,
    validated_rel: &str,
    inputs: &BTreeMap<String, String>,
) -> Option<String> {
    if inputs.contains_key(validated_rel) {
        return Some(validated_rel.to_string());
    }
    if let Some((dir, _)) = importer_id.rsplit_once('/') {
        let joined = format!("{dir}/{validated_rel}");
        if inputs.contains_key(&joined) {
            return Some(joined);
        }
    }
    None
}

#[derive(Default)]
struct LatexProjectPlan {
    members: BTreeSet<String>,
    notation: Notation,
}

#[allow(clippy::too_many_arguments)]
fn walk_tex_fragment(
    current_id: &str,
    source_slice: &str,
    preamble: bool,
    inputs: &BTreeMap<String, String>,
    active_stack: &mut Vec<String>,
    visited: &mut BTreeSet<String>,
    plan: &mut LatexProjectPlan,
    trusted: &mut bool,
    has_styles: bool,
) -> Result<(), String> {
    if active_stack.len() > MAX_IMPORT_DEPTH {
        return Err(format!(
            "{current_id}: LaTeX \\input/\\include nesting exceeds maximum depth {MAX_IMPORT_DEPTH}"
        ));
    }
    let mut local = String::new();
    let mut brace_depth = 0usize;

    for line in source_slice.lines() {
        let t = line.trim();
        if has_import_control(t) {
            let Some((word, arg, end)) = command(t) else {
                *trusted = false;
                continue;
            };
            if matches!(word, "input" | "include") {
                let rel = validate_tex_import_path(arg, ".tex")
                    .map_err(|e| format!("{current_id}: {e}"))?;
                if brace_depth != 0 || end != t.len() || t[1 + word.len()..].starts_with('*') {
                    *trusted = false;
                    continue;
                }
                let Some(target_id) = resolve_import_candidate(current_id, &rel, inputs) else {
                    *trusted = false;
                    continue;
                };
                if active_stack.contains(&target_id) {
                    return Err(format!(
                        "cyclic LaTeX \\input/\\include detected involving `{target_id}`"
                    ));
                }
                let raw_target = inputs.get(&target_id).unwrap();
                let (clean_target, _) = tex_source(raw_target, true);
                enforce_safe_tex_imports_in_buffer(&target_id, &clean_target)?;
                if clean_target.contains(BEGIN_DOC) {
                    return Err(format!(
                        "imported LaTeX file `{target_id}` must not contain \\begin{{document}}"
                    ));
                }
                if !preamble {
                    plan.members.insert(target_id.clone());
                }
                if visited.insert(target_id.clone()) {
                    active_stack.push(target_id.clone());
                    walk_tex_fragment(
                        &target_id,
                        &clean_target,
                        preamble,
                        inputs,
                        active_stack,
                        visited,
                        plan,
                        trusted,
                        has_styles,
                    )?;
                    active_stack.pop();
                }
                continue;
            }
        }

        if let Some(rest) = t
            .strip_prefix(r"\usepackage")
            .or_else(|| t.strip_prefix(r"\RequirePackage"))
        {
            *trusted &= brace_depth == 0;
            let rest = rest.trim_start();
            let options = rest.starts_with('[');
            let args = if options {
                match note(rest) {
                    Some(skip) => rest[skip..].trim_start(),
                    None => {
                        *trusted = false;
                        continue;
                    }
                }
            } else {
                rest
            };
            let Some(list) = args.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
                *trusted = false;
                continue;
            };
            for pkg in list.split(',') {
                let pkg_trimmed = pkg.trim();
                let sty_rel = validate_tex_import_path(pkg_trimmed, ".sty")
                    .map_err(|e| format!("{current_id}: {e}"))?;
                if let Some(sty_id) = resolve_import_candidate(current_id, &sty_rel, inputs) {
                    *trusted &= preamble && !options && !list.contains(',');
                    if visited.insert(sty_id.clone()) {
                        let (clean_sty, _) = tex_source(inputs.get(&sty_id).unwrap(), true);
                        enforce_safe_tex_imports_in_buffer(&sty_id, &clean_sty)?;
                        *trusted &= declarations(&clean_sty, true, &mut plan.notation);
                    }
                }
            }
            continue;
        }

        let mut chars = line.chars();
        while let Some(c) = chars.next() {
            match c {
                '\\' => {
                    chars.next();
                }
                '{' => brace_depth += 1,
                '}' => {
                    if let Some(next_d) = brace_depth.checked_sub(1) {
                        brace_depth = next_d;
                    } else {
                        *trusted = false;
                    }
                }
                _ => {}
            }
        }
        local.push_str(line);
        local.push('\n');
    }

    if brace_depth != 0 {
        *trusted = false;
    }
    if has_styles && controls(&local).any(|w| matches!(w, "usepackage" | "RequirePackage")) {
        *trusted = false;
    }
    *trusted &= declarations(&local, preamble, &mut plan.notation);
    Ok(())
}

fn discover_latex_project(
    inputs: &BTreeMap<String, String>,
) -> Result<Option<LatexProjectPlan>, String> {
    // First validate all `.tex`/`.latex`/`.sty` buffers against path traversal before planning.
    for (id, src) in inputs {
        let low = id.to_ascii_lowercase();
        if low.ends_with(".tex") || low.ends_with(".latex") || low.ends_with(".sty") {
            let (clean, _) = tex_source(src, true);
            enforce_safe_tex_imports_in_buffer(id, &clean)?;
        }
    }

    let drivers: Vec<(&String, String)> = inputs
        .iter()
        .filter_map(|(id, src)| {
            let low = id.to_ascii_lowercase();
            if (!low.ends_with(".tex") && !low.ends_with(".latex")) || !src.contains(BEGIN_DOC) {
                return None;
            }
            let (clean, _) = tex_source(src, true);
            clean.contains(BEGIN_DOC).then_some((id, clean))
        })
        .collect();

    if drivers.is_empty() {
        // Check if there are multiple fragment `.tex` files without `\begin{document}` that
        // cross-reference each other via `\label` / `\Cref` (or cyclic `\input`).
        let tex_ids: Vec<&String> = inputs
            .keys()
            .filter(|id| {
                let l = id.to_ascii_lowercase();
                l.ends_with(".tex") || l.ends_with(".latex")
            })
            .collect();
        if tex_ids.len() >= 2 {
            let mut plan = LatexProjectPlan::default();
            let mut trusted = true;
            let mut visited = BTreeSet::new();
            let mut active = Vec::new();
            for &tid in &tex_ids {
                plan.members.insert(tid.clone());
                if visited.insert(tid.clone()) {
                    let (clean, _) = tex_source(inputs.get(tid).unwrap(), true);
                    active.push(tid.clone());
                    walk_tex_fragment(
                        tid,
                        &clean,
                        false,
                        inputs,
                        &mut active,
                        &mut visited,
                        &mut plan,
                        &mut trusted,
                        false,
                    )?;
                    active.pop();
                }
            }
            plan.notation.clear();
            return Ok(Some(plan));
        }
        return Ok(None);
    }

    if drivers.len() > 1 {
        return Ok(None);
    }

    let (root_id, clean_root) = &drivers[0];
    let Some((pre, raw_body)) = clean_root.split_once(BEGIN_DOC) else {
        return Ok(None);
    };
    if pre.len() > MAX_PREAMBLE_BYTES || raw_body.contains(BEGIN_DOC) {
        return Ok(None);
    }
    let body = if let Some((b, trailing)) = raw_body.split_once(END_DOC) {
        if !trailing.trim().is_empty() {
            return Ok(None);
        }
        b
    } else {
        raw_body
    };

    let mut plan = LatexProjectPlan::default();
    plan.members.insert((*root_id).clone());
    let mut visited = BTreeSet::from([(*root_id).clone()]);
    let mut active = vec![(*root_id).clone()];
    let mut trusted = true;
    let has_styles = inputs
        .keys()
        .any(|id| id.to_ascii_lowercase().ends_with(".sty"));

    walk_tex_fragment(
        root_id,
        pre,
        true,
        inputs,
        &mut active,
        &mut visited,
        &mut plan,
        &mut trusted,
        has_styles,
    )?;
    walk_tex_fragment(
        root_id,
        body,
        false,
        inputs,
        &mut active,
        &mut visited,
        &mut plan,
        &mut trusted,
        has_styles,
    )?;

    if visited.len() < 2 {
        return Ok(None);
    }

    revoke_shadowed_macros(&mut plan.notation);
    if !trusted {
        plan.notation.values_mut().for_each(|v| *v = None);
    }
    Ok(Some(plan))
}

pub(crate) fn project_docs(inputs: BTreeMap<String, String>) -> Result<Vec<ResearchDocIR>, String> {
    let project = discover_latex_project(&inputs)?.unwrap_or_default();
    let mut shared_labels = Labels::default();
    let mut pending = Vec::new();
    let mut docs = Vec::new();

    let lean_files: Vec<(&str, &str)> = inputs
        .iter()
        .filter(|(id, _)| id.to_ascii_lowercase().ends_with(".lean"))
        .map(|(id, src)| (id.as_str(), src.as_str()))
        .collect();
    if !lean_files.is_empty() {
        for doc in super::lean::analyze_lean_project(&lean_files)? {
            check_graph(&doc.doc_id, doc.occurrences.len(), doc.edges.len())?;
            docs.push(doc);
        }
    }

    for (id, source) in inputs {
        let low = id.to_ascii_lowercase();
        if low.ends_with(".sty") || low.ends_with(".lean") {
            continue;
        }
        if project.members.contains(&id) {
            let (doc, adapter) = ResearchDocIR::scan(&id, &source, Some(&project.notation), true)?;
            for (key, binding) in adapter.labels.bindings {
                shared_labels.bind(key, binding.targets, binding.formal);
            }
            shared_labels.informal.extend(adapter.labels.informal);
            pending.push((docs.len(), adapter.refs));
            docs.push(doc);
        } else {
            docs.push(ResearchDocIR::parse(&id, &source)?);
        }
    }

    for (doc_idx, refs) in pending {
        shared_labels.resolve(&mut docs[doc_idx], refs)?;
        check_graph(
            &docs[doc_idx].doc_id,
            docs[doc_idx].occurrences.len(),
            docs[doc_idx].edges.len(),
        )?;
    }

    docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
    Ok(docs)
}
