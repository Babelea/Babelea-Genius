//! Issue #7: `ColdStartIndex` — 24-band MinHash LSH paraphrase suppression index.
//!
//! Detects and down-weights repetitive paraphrase citations of famous theorems/claims
//! so `top_k` and token budgets are not flooded by redundant restatements, while
//! strictly protecting occurrences whose:
//! - transitive premise sets differ,
//! - experimental/formal `scope` bindings differ (e.g. `run.dtype=fp16` vs `run.dtype=fp32`),
//! - inline conditional guards, mathematical relations, numeric constants/units,
//!   polarity/negation, or named method/variable identifiers differ.

use crate::fact::fnv1a;
use crate::genius_query::math_rel::{
    extract_relations, normalize_scripts, normalize_symbol, MathRelation,
};
use crate::genius_query::OccurrenceRole;
use crate::serve::bproof::Hasher256;
use crate::text_norm::content_stems;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Number of MinHash LSH bands (2 independent 16-bit minima packed per 32-bit band).
pub const MINHASH_BANDS: usize = 24;

/// Per-bucket representative cap to bound worst-case LSH collision checks to O(1).
pub const BUCKET_LIMIT: usize = 64;

/// Ranking-family input key combining an occurrence's role, normalized premise closure,
/// canonical scope bindings, and raw statement text.
#[derive(Debug, Clone, Ord, PartialOrd, Eq, PartialEq, Hash)]
pub struct CopyKey {
    pub role: OccurrenceRole,
    pub premise_conditions: Vec<String>,
    pub scope_bindings: Vec<String>,
    pub text: String,
}

impl CopyKey {
    pub fn new(
        role: OccurrenceRole,
        mut premise_conditions: Vec<String>,
        mut scope_bindings: Vec<String>,
        body: &str,
    ) -> Self {
        premise_conditions.sort();
        premise_conditions.dedup();
        scope_bindings.sort();
        scope_bindings.dedup();
        Self {
            role,
            premise_conditions,
            scope_bindings,
            text: normalize_citation_lead(body),
        }
    }
}

#[rustfmt::skip]
fn is_source_noun(word: &str) -> bool {
    matches!(
        word,
        "article" | "author" | "authors" | "benchmark" | "benchmarks" | "blog" | "blogs"
            | "book" | "bulletin" | "chapter" | "citation" | "comment" | "commentary"
            | "discussion" | "discussions" | "document" | "evaluators" | "experiment"
            | "experiments" | "literature" | "manuscript" | "monograph" | "note" | "notes"
            | "paper" | "papers" | "post" | "preprint" | "publication" | "reference"
            | "ref" | "report" | "reports" | "review" | "reviews" | "section" | "source"
            | "studies" | "study" | "summaries" | "summary" | "survey" | "surveys" | "work"
    )
}

#[rustfmt::skip]
fn is_reporting_verb(word: &str) -> bool {
    let lower = word
        .trim_matches(|c: char| !c.is_ascii_alphabetic())
        .to_ascii_lowercase();
    let base = lower.strip_suffix('s').unwrap_or(&lower);
    matches!(
        base,
        "agree" | "argue" | "assert" | "cite" | "claim" | "conclude" | "confirm"
            | "demonstrate" | "describe" | "emphasize" | "establish" | "find"
            | "highlight" | "indicate" | "maintain" | "mention" | "note" | "observe"
            | "prove" | "recall" | "reiterate" | "remark" | "report" | "restate"
            | "say" | "show" | "state" | "suggest" | "verify" | "write"
    )
}

#[rustfmt::skip]
fn is_measurement_unit(word: &str) -> bool {
    matches!(
        word,
        "s" | "ms" | "us" | "µs" | "ns" | "min" | "h" | "g" | "kg" | "mg" | "m"
            | "cm" | "mm" | "km" | "hz" | "khz" | "mhz" | "ghz" | "kb" | "gb" | "mb"
            | "tb" | "kib" | "mib" | "gib" | "w" | "kw" | "j" | "kj" | "db" | "bits"
            | "bytes" | "steps" | "epochs" | "samples" | "seconds" | "minutes" | "hours"
    )
}

fn is_bracketed_citation(token: &str) -> bool {
    let t = token.trim_end_matches([',', ':']);
    t.starts_with('[')
        && t.ends_with(']')
        && t.len() <= 24
        && t[1..t.len() - 1]
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ',' | ' ' | '-' | '_'))
}

/// Strip purely editorial citation prefixes (e.g. `"Paper #12 reports that ..."`,
/// `"Recent surveys state that ..."`, `"[14] shows that ..."`, `"As noted in Study 4, ..."`)
/// and generic trailing evaluation-setting boilerplate (`"in single-node trials"`,
/// `"under default schedules"`) while preserving substantive claim content.
pub fn normalize_citation_lead(body: &str) -> String {
    let trimmed = body.trim();
    let stripped_intro = strip_intro_attribution(trimmed);
    strip_editorial_tail(stripped_intro).trim().to_owned()
}

fn strip_intro_attribution(text: &str) -> &str {
    // Pattern 1: Short attribution lead ending in `<reporting_verb> that <claim>`
    if let Some((lead, rest)) = text.split_once(" that ") {
        let lead_words: Vec<&str> = lead.split_whitespace().collect();
        if (1..=8).contains(&lead_words.len()) {
            let last = lead_words[lead_words.len() - 1];
            let has_source_cue = lead_words.iter().any(|w| {
                let low = w
                    .trim_matches(|c: char| !c.is_ascii_alphabetic())
                    .to_ascii_lowercase();
                is_source_noun(&low) || is_bracketed_citation(w)
            });
            let all_prose_lead = lead_words.iter().all(|w| {
                is_bracketed_citation(w)
                    || w.trim_start_matches('#')
                        .trim_end_matches([',', ':'])
                        .chars()
                        .all(|c| {
                            c.is_ascii_alphanumeric() || matches!(c, '-' | '(' | ')' | '[' | ']')
                        })
            });
            if is_reporting_verb(last) && (has_source_cue || all_prose_lead) && !rest.is_empty() {
                return rest;
            }
        }
    }

    // Pattern 2: `"According to <source>, <claim>"` or `"As shown in <source>, <claim>"`
    if let Some((lead, rest)) = text.split_once(", ") {
        let low = lead.to_ascii_lowercase();
        if lead.split_whitespace().count() <= 6
            && (low.starts_with("according to ")
                || low.starts_with("as shown in ")
                || low.starts_with("as noted in ")
                || low.starts_with("as proved in ")
                || low.starts_with("as established in ")
                || low.starts_with("following "))
            && !rest.is_empty()
        {
            return rest;
        }
    }

    text
}

#[rustfmt::skip]
fn strip_editorial_tail(text: &str) -> &str {
    let no_dot = text.strip_suffix('.').unwrap_or(text);
    // Only discount generic evaluation-venue suffixes when the core claim is substantial.
    if no_dot.split_whitespace().count() < 10 {
        return text;
    }
    const GENERIC_TAILS: &[&str] = &[
        " in single-node trials",
        " under default schedules",
        " under default settings",
        " in follow-up experiments",
        " on well-known benchmarks",
        " on standard benchmarks",
        " across real-world evaluations",
        " during routine testing",
        " during routine experimentation",
        " across widely used datasets",
        " in empirical evaluations",
    ];
    for suffix in GENERIC_TAILS {
        if let Some(prefix) = no_dot.strip_suffix(suffix) {
            return prefix;
        }
    }
    text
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

/// Extract an explicit inline conditional guard (`if ...`, `unless ...`, `provided ...`,
/// `assuming ...`, `under ...`, `when ...`) when present.
pub fn extract_inline_guard(text: &str) -> Option<String> {
    let trimmed = text.trim().trim_end_matches('.');
    let lower = trimmed.to_lowercase();
    let leading = [
        "under ",
        "if ",
        "assuming ",
        "assume ",
        "suppose ",
        "provided ",
        "unless ",
        "in case ",
        "whenever ",
    ];
    if leading.iter().any(|p| lower.starts_with(p)) {
        let end = outer_comma(trimmed)
            .or_else(|| lower.find(" then "))
            .unwrap_or(trimmed.len());
        return Some(canonicalize_guard_clause(&trimmed[..end]));
    }

    for (i, c) in trimmed.char_indices() {
        if !c.is_whitespace() {
            continue;
        }
        let tail = trimmed[i..].trim_start();
        let Some(first) = tail.split_whitespace().next() else {
            continue;
        };
        if [
            "if", "unless", "under", "provided", "assuming", "whenever", "when",
        ]
        .iter()
        .any(|w| first.eq_ignore_ascii_case(w))
        {
            return Some(canonicalize_guard_clause(tail));
        }
    }
    None
}

fn canonicalize_guard_clause(raw: &str) -> String {
    let scripted = normalize_scripts(raw);
    let mut stems = content_stems(&scripted);
    stems.sort();
    stems.dedup();
    let rels = extract_relations(&scripted);
    format!("stems={:?}|rels={:?}", stems, rels)
}

/// Extract named identifier anchors (CamelCase, hyphenated/underscored model/method names,
/// alphanumeric identifiers) from text.
fn normalize_compound_token(raw: &str) -> String {
    let trimmed = raw.strip_prefix('\\').unwrap_or(raw);
    if trimmed.contains('_') {
        trimmed
            .split('_')
            .map(normalize_symbol)
            .collect::<Vec<_>>()
            .join("_")
    } else {
        normalize_symbol(raw)
    }
}

pub fn extract_named_anchors(text: &str) -> BTreeSet<String> {
    let scripted = normalize_scripts(text);
    scripted
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '-' | '_' | '‐' | '‑'))
        .map(|w| w.trim_matches(['-', '_']))
        .filter(|w| {
            w.len() > 1
                && w.contains(char::is_alphabetic)
                && (w.contains(char::is_uppercase)
                    || w.contains(['-', '_', '‐', '‑'])
                    || w.contains(char::is_numeric))
        })
        .filter(|w| {
            let low = w.to_lowercase();
            !is_source_noun(&low)
                && !matches!(
                    low.as_str(),
                    "the"
                        | "this"
                        | "that"
                        | "under"
                        | "assume"
                        | "assuming"
                        | "let"
                        | "suppose"
                        | "with"
                        | "without"
                        | "for"
                        | "every"
                        | "any"
                        | "all"
                        | "each"
                        | "some"
                        | "given"
                        | "where"
                        | "when"
                        | "whenever"
                        | "if"
                        | "by"
                        | "we"
                        | "on"
                        | "in"
                        | "at"
                        | "to"
                        | "of"
                        | "as"
                        | "from"
                        | "and"
                        | "then"
                        | "theorem"
                        | "lemma"
                        | "proposition"
                        | "corollary"
                        | "proof"
                        | "definition"
                        | "remark"
                        | "result"
                        | "experiment"
                        | "claim"
                        | "counterexample"
                        | "environment"
                        | "failure"
                        | "recent"
                        | "empirical"
                        | "published"
                        | "independent"
                        | "popular"
                        | "informal"
                        | "several"
                        | "online"
                        | "public"
                        | "early"
                        | "following"
                        | "according"
                )
        })
        .map(normalize_compound_token)
        .collect()
}

fn surface_tokens(text: &str) -> Vec<String> {
    let scripted = normalize_scripts(text);
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = scripted.as_bytes();
    for (i, c) in scripted.char_indices() {
        if c.is_alphanumeric() || c == '_' {
            continue;
        }
        // Keep leading backslash attached to LaTeX symbol token (e.g. `\rho_2`, `\alpha`).
        if c == '\\'
            && start == i
            && bytes.get(i + 1).is_some_and(u8::is_ascii_alphabetic)
        {
            continue;
        }
        if matches!(c, '-' | '‐' | '‑') {
            let left = &scripted[start..i];
            let right = &scripted[i + c.len_utf8()..];
            if !left.is_empty()
                && left.chars().all(char::is_alphabetic)
                && right.chars().next().is_some_and(char::is_alphanumeric)
            {
                continue;
            }
        }
        if start < i {
            out.push(normalize_compound_token(&scripted[start..i]));
        }
        start = i + c.len_utf8();
        if !c.is_whitespace() {
            out.push(normalize_compound_token(&scripted[i..start]));
        }
    }
    if start < scripted.len() {
        out.push(normalize_compound_token(&scripted[start..]));
    }
    out
}

#[rustfmt::skip]
fn scientific_qualifier_tag(lower: &str) -> Option<&'static str> {
    Some(match lower {
        "sparse" => "qual:sparse",
        "dense" => "qual:dense",
        "convex" => "qual:convex",
        "nonconvex" | "non-convex" => "qual:nonconvex",
        "linear" => "qual:linear",
        "nonlinear" | "non-linear" => "qual:nonlinear",
        "finite" => "qual:finite",
        "infinite" => "qual:infinite",
        "discrete" => "qual:discrete",
        "continuous" => "qual:continuous",
        "deterministic" => "qual:deterministic",
        "stochastic" => "qual:stochastic",
        "adaptive" => "qual:adaptive",
        "exceed" | "exceeds" | "exceeded" => "verb:exceed",
        "diverge" | "diverges" | "diverged" => "verb:diverge",
        _ => return None,
    })
}

/// Protected semantic fields that MUST match exactly before two occurrences
/// can ever share a paraphrase family.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Protected {
    role: OccurrenceRole,
    premise_conditions: Vec<String>,
    scope_bindings: Vec<String>,
    inline_guard: Option<String>,
    anchors: Vec<String>,
    numbers_and_units: Vec<String>,
    polarity_and_qualifiers: Vec<String>,
    relations: Vec<MathRelation>,
}

impl Protected {
    fn from_key(key: &CopyKey) -> Self {
        let text = key.text.as_str();
        let tokens = surface_tokens(text);
        let mut anchors = extract_named_anchors(text);
        let mut numbers_and_units = BTreeSet::new();
        let mut polarity = BTreeSet::new();

        for (i, tok) in tokens.iter().enumerate() {
            let lower = tok.to_lowercase();
            let prev = i.checked_sub(1).map(|k| tokens[k].as_str()).unwrap_or("");
            let next = tokens.get(i + 1).map(String::as_str).unwrap_or("");

            // Single-letter mathematical identifiers (excluding English article "a")
            if tok.chars().count() == 1
                && tok.chars().all(char::is_alphabetic)
                && lower != "a"
            {
                anchors.insert(tok.clone());
            }

            // Sentence-interior capitalized proper nouns (e.g. "Adam", "Lion", "Banach")
            let is_sentence_start = i == 0
                && tok.len() > 1
                && tok.as_bytes()[0].is_ascii_uppercase()
                && tok.as_bytes()[1..].iter().all(u8::is_ascii_lowercase)
                && !matches!(
                    next.to_ascii_lowercase().as_str(),
                    "reaches"
                        | "converges"
                        | "achieves"
                        | "diverges"
                        | "fails"
                        | "might"
                        | "method"
                        | "algorithm"
                        | "optimizer"
                        | "theorem"
                );
            if !is_sentence_start
                && tok.chars().any(char::is_uppercase)
                && !is_source_noun(&lower)
                && !matches!(
                    lower.as_str(),
                    "theorem" | "lemma" | "proposition" | "corollary" | "definition" | "assume"
                )
            {
                anchors.insert(tok.clone());
            }

            // Numeric literals and attached units (e.g. `16` + `ms` vs `17` + `ms` or `16` + `ns`)
            if tok.chars().any(|c| c.is_ascii_digit()) {
                numbers_and_units.insert(format!("num:{lower}"));
                let next_low = next.to_ascii_lowercase();
                if is_measurement_unit(&next_low) {
                    numbers_and_units.insert(format!("unit:{lower}:{next_low}"));
                }
            }
            if tok == "."
                && prev.ends_with(|c: char| c.is_ascii_digit())
                && next.starts_with(|c: char| c.is_ascii_digit())
            {
                numbers_and_units.insert(format!("dec:{prev}.{next}"));
            }

            // Polarity, negation, and modality classes
            match lower.as_str() {
                "not" | "no" | "never" | "neither" | "nor" | "none" | "cannot" | "non"
                | "fails" | "failed" | "failure" | "false" | "impossible" | "counterexample"
                | "refuted" | "refutes" | "violates" | "lacks" | "absent" => {
                    polarity.insert("pol:neg".to_owned());
                }
                "without" => {
                    polarity.insert("pol:without".to_owned());
                }
                "with" => {
                    polarity.insert("pol:with".to_owned());
                }
                "unless" | "except" | "excepting" | "excluding" => {
                    polarity.insert("pol:except".to_owned());
                }
                "only" => {
                    polarity.insert("pol:only".to_owned());
                }
                "might" | "may" | "could" | "conjecture" | "perhaps" | "possibly" => {
                    polarity.insert("pol:modal_hypothesis".to_owned());
                }
                _ => {}
            }

            if let Some(qtag) = scientific_qualifier_tag(&lower) {
                polarity.insert(qtag.to_owned());
            }
        }

        let mut relations = extract_relations(text);
        relations.sort();
        relations.dedup();

        // Remove anchors that already appear purely as variable operands inside `relations`
        // so flipped/greek-normalized formulas (`\rho_{2} <= \alpha` vs `α >= ρ₂`) have identical anchors.
        let rel_operands: BTreeSet<String> = relations
            .iter()
            .flat_map(|r| [r.lhs.clone(), r.rhs.clone()])
            .collect();
        anchors.retain(|a| !rel_operands.contains(a));

        Self {
            role: key.role,
            premise_conditions: key.premise_conditions.clone(),
            scope_bindings: key.scope_bindings.clone(),
            inline_guard: extract_inline_guard(text),
            anchors: anchors.into_iter().collect(),
            numbers_and_units: numbers_and_units.into_iter().collect(),
            polarity_and_qualifiers: polarity.into_iter().collect(),
            relations,
        }
    }

    /// 64-bit little-endian prefix of a domain-separated SHA-256 digest over all protected fields.
    fn signature(&self) -> u64 {
        fn put_str(h: &mut Hasher256, s: &str) {
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        let mut h = Hasher256::new();
        h.update(b"babelea.genius.protected.v1");
        h.update(&[self.role as u8]);
        for group in [
            &self.premise_conditions,
            &self.scope_bindings,
            &self.anchors,
            &self.numbers_and_units,
            &self.polarity_and_qualifiers,
        ] {
            h.update(&(group.len() as u64).to_le_bytes());
            for item in group {
                put_str(&mut h, item);
            }
        }
        match &self.inline_guard {
            Some(g) => {
                h.update(&[1]);
                put_str(&mut h, g);
            }
            None => h.update(&[0]),
        }
        h.update(&(self.relations.len() as u64).to_le_bytes());
        for r in &self.relations {
            put_str(&mut h, &r.lhs);
            h.update(&[r.op as u8, u8::from(r.negated)]);
            put_str(&mut h, &r.rhs);
        }
        let digest = h.finalize();
        u64::from_le_bytes(digest[..8].try_into().unwrap())
    }
}

#[rustfmt::skip]
fn is_copula_or_reporting_stem(stem: &str) -> bool {
    matches!(
        stem,
        "hold" | "satisfi" | "obey" | "follow" | "establish" | "prov" | "prove"
            | "show" | "stat" | "state" | "not" | "note" | "report" | "recal"
            | "recall" | "demonstr" | "confirm" | "indic" | "mention" | "observ"
            | "reiter" | "agre" | "maintain" | "claim" | "everi" | "ani"
    )
}

fn extract_shingles(text: &str, relations: &[MathRelation]) -> BTreeSet<String> {
    let normalized_surface = surface_tokens(text).join(" ");
    let mut core_stems: Vec<String> = content_stems(&normalized_surface)
        .into_iter()
        .map(|s| normalize_symbol(&s).to_lowercase())
        .filter(|s| !s.is_empty() && !is_copula_or_reporting_stem(s) && !is_source_noun(s))
        .collect();

    let mut shingles = BTreeSet::new();
    for s in &core_stems {
        shingles.insert(format!("w:{s}"));
    }
    core_stems.sort();
    core_stems.dedup();
    // Order-invariant adjacent sorted stem pairs provide rich 24-band LSH resolution
    // even when passive/active voice or clause order flips between citations.
    for pair in core_stems.windows(2) {
        shingles.insert(format!("p:{}:{}", pair[0], pair[1]));
    }
    for r in relations {
        shingles.insert(format!(
            "r:{}:{}:{}:{}",
            r.lhs,
            r.op as u8,
            r.rhs,
            u8::from(r.negated)
        ));
    }
    shingles
}

struct Features {
    protected: Protected,
    shingles: BTreeSet<String>,
}

impl Features {
    fn from_key(key: &CopyKey) -> Self {
        let protected = Protected::from_key(key);
        let shingles = extract_shingles(&key.text, &protected.relations);
        Self {
            protected,
            shingles,
        }
    }

    fn matches(&self, other: &Self) -> bool {
        if self.protected != other.protected {
            return false;
        }
        let overlap = self.shingles.intersection(&other.shingles).count();
        let union = self.shingles.len() + other.shingles.len() - overlap;
        // Require Jaccard >= 0.60 across normalized scientific stems + relation tokens
        // in addition to 100% Protected signature equality.
        overlap > 0 && 5 * overlap >= 3 * union
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Compute 24 MinHash band hashes (each packing two independent 16-bit MinHash minima).
pub fn minhash_bands_24(shingles: &BTreeSet<String>) -> [u32; MINHASH_BANDS] {
    let mut minima = [u64::MAX; MINHASH_BANDS * 2];
    for shingle in shingles {
        let base_hash = splitmix64(fnv1a(shingle.as_bytes()));
        for (idx, slot) in minima.iter_mut().enumerate() {
            let sample = splitmix64(base_hash ^ splitmix64(idx as u64));
            if sample < *slot {
                *slot = sample;
            }
        }
    }
    std::array::from_fn(|band| {
        let hi = (minima[2 * band] as u16) as u32;
        let lo = (minima[2 * band + 1] as u16) as u32;
        (hi << 16) | lo
    })
}

/// 24-band MinHash LSH paraphrase family index.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct ColdStartIndex {
    /// Mapping `occ_id -> canonical representative occ_id` of its paraphrase family.
    pub families: BTreeMap<u64, u64>,
    /// Count of occurrences grouped under each canonical representative `family_id`.
    pub family_sizes: BTreeMap<u64, usize>,
    /// Compact 16-byte sketch per `occ_id` (8-byte Protected SHA-256 prefix + 2 band hashes).
    pub sketches: BTreeMap<u64, [u8; 16]>,
    /// Diagnostic counter of LSH band buckets that reached [`BUCKET_LIMIT`].
    pub saturated_bands: u64,
}

impl ColdStartIndex {
    /// Build a deterministic 24-band MinHash LSH index over `(occ_id, CopyKey)` entries.
    pub fn build(entries: impl IntoIterator<Item = (u64, CopyKey)>) -> Self {
        let mut unique: BTreeMap<CopyKey, Vec<u64>> = BTreeMap::new();
        for (id, key) in entries {
            let list = unique.entry(key).or_default();
            list.push(id);
        }
        for ids in unique.values_mut() {
            ids.sort_unstable();
            ids.dedup();
        }

        let mut index = Self::default();
        let mut buckets: HashMap<(u64, usize, u32), Vec<usize>> = HashMap::new();
        let mut reps: Vec<(u64, Features)> = Vec::new();

        for (key, ids) in &unique {
            let features = Features::from_key(key);
            let signature = features.protected.signature();
            let hashes = minhash_bands_24(&features.shingles);

            let mut sketch = [0u8; 16];
            sketch[..8].copy_from_slice(&signature.to_le_bytes());
            sketch[8..12].copy_from_slice(&hashes[0].to_le_bytes());
            sketch[12..16].copy_from_slice(&hashes[1].to_le_bytes());

            let band_keys = || hashes.iter().enumerate().map(|(i, &h)| (signature, i, h));
            let candidate_reps: BTreeSet<usize> = band_keys()
                .filter_map(|k| buckets.get(&k))
                .flatten()
                .copied()
                .collect();

            let matched_rep = candidate_reps
                .into_iter()
                .find(|&r_idx| features.matches(&reps[r_idx].1));

            let family_id = if let Some(r_idx) = matched_rep {
                reps[r_idx].0
            } else {
                let rep_id = ids[0];
                if !features.shingles.is_empty() {
                    let rep_slot = reps.len();
                    for k in band_keys() {
                        let bucket = buckets.entry(k).or_default();
                        if bucket.len() < BUCKET_LIMIT {
                            bucket.push(rep_slot);
                        } else {
                            index.saturated_bands += 1;
                        }
                    }
                    reps.push((rep_id, features));
                }
                rep_id
            };

            *index.family_sizes.entry(family_id).or_insert(0) += ids.len();
            for &id in ids {
                index.families.insert(id, family_id);
                index.sketches.insert(id, sketch);
            }
        }

        index
    }

    /// Return the canonical paraphrase-family representative ID for `occ_id`.
    #[inline]
    pub fn family(&self, occ_id: u64) -> u64 {
        self.families.get(&occ_id).copied().unwrap_or(occ_id)
    }

    /// Return the total number of occurrences belonging to `occ_id`'s paraphrase family.
    #[inline]
    pub fn family_size(&self, occ_id: u64) -> usize {
        let fam = self.family(occ_id);
        self.family_sizes.get(&fam).copied().unwrap_or(1)
    }

    /// Harmonic paraphrase damping multiplier `1.0 / family_rank` (`1.0` for the first
    /// occurrence of a family, `0.5` for the 2nd, `0.333...` for the 3rd, etc.).
    #[inline]
    pub fn damping_multiplier(family_rank: usize) -> f64 {
        1.0 / (family_rank.max(1) as f64)
    }
}
