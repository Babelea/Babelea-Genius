//! Issue #8: 4-Mode Strict Budget Packer (`Explore`, `Proof`, `Counterexample`, `Ml`)
//! operating directly in `.bvocab` / [`Tokenizer`] token space.
//!
//! Hard invariants:
//! 1. **100% Strict Token Budget**: Every rendered token — header labels, `occ_id`, scope tags,
//!    mandatory transitive premises (`Requires`, `CaseOf`, `Defines`), evidence summaries, and
//!    newline delimiters — is accounted for via exact `tokenizer.encode_text(&trial).len()`
//!    verification before committing a bundle. `used_tokens <= budget_tokens` holds strictly
//!    (never exceeding `budget_tokens` by even 1 token).
//! 2. **Atomic Premise Closure**: Claims whose mandatory transitive premises do not fit within
//!    the remaining token budget are skipped cleanly as an atomic unit (never emitting an
//!    orphaned claim without its prerequisites), while allowing smaller self-contained claims
//!    to fill the remaining budget.
//! 3. **Mode-Specific Epistemic Gating & Ranking**:
//!    - `Proof`: strictly excludes tombstoned claims, claims/prerequisites with ANY uncertainty
//!      or taint flag (`OCR_AMBIGUOUS`, `UNRESOLVED_REF`, `PROOF_LOCAL`, `TRUNCATED_SPAN`,
//!      `MACRO_UNEXPANDED`, `TAINT_SORRY`, `TAINT_UNAUDITED_AXIOM`), vacuous premises, or
//!      refuted/challenged/unverified prerequisites.
//!    - `Counterexample`: prioritizes refuted, challenged, and negative-evidence claims.
//!    - `Ml`: prioritizes scoped experimental/reproducibility records (`run.dtype=fp32`, etc.).
//!    - `Explore`: applies `ColdStartIndex` 24-band MinHash paraphrase damping.

use crate::genius_query::cold_start::ColdStartIndex;
use crate::genius_query::context::transitive_premise_closure;
use crate::genius_query::math_rel::{
    extract_relations, normalize_scripts, normalize_symbol, number_len, parse_rel_operator,
    MathRelation,
};
use crate::genius_query::{
    ClaimScope, DependencyKind, EvidenceOutcome, EvidenceRecord, GeniusCorpus, OccurrenceRole,
    ScopeBinding,
};
use crate::text_norm::content_stems;
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

/// 4-mode research retrieval and packing strategy.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeniusQueryMode {
    #[default]
    Explore,
    Proof,
    Counterexample,
    Ml,
}

impl GeniusQueryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explore => "explore",
            Self::Proof => "proof",
            Self::Counterexample => "counterexample",
            Self::Ml => "ml",
        }
    }
}

impl fmt::Display for GeniusQueryMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for GeniusQueryMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "explore" => Ok(Self::Explore),
            "proof" => Ok(Self::Proof),
            "counterexample" | "counter-example" => Ok(Self::Counterexample),
            "ml" | "ml_experiment" | "mlexperiment" => Ok(Self::Ml),
            other => Err(format!("unknown GeniusQueryMode: {other:?}")),
        }
    }
}

/// Configuration for [`pack_genius_query`] / [`GeniusCorpus::pack_query`].
#[derive(Debug, Clone)]
pub struct GeniusPackOptions {
    pub mode: GeniusQueryMode,
    pub budget_tokens: usize,
    pub top_k: usize,
    pub required_scope: ClaimScope,
}

impl Default for GeniusPackOptions {
    fn default() -> Self {
        Self {
            mode: GeniusQueryMode::Explore,
            budget_tokens: 512,
            top_k: 32,
            required_scope: ClaimScope::default(),
        }
    }
}

impl GeniusPackOptions {
    pub fn new(mode: GeniusQueryMode, budget_tokens: usize) -> Self {
        Self {
            mode,
            budget_tokens,
            top_k: 32,
            required_scope: ClaimScope::default(),
        }
    }

    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    pub fn with_scope(mut self, scope: ClaimScope) -> Self {
        self.required_scope = scope;
        self
    }
}

/// Ranked candidate occurrence produced prior to token-budgeted bundle packing.
#[derive(Clone, Debug, PartialEq)]
pub struct GeniusCandidate {
    pub occ_id: u64,
    pub score: f64,
    pub family_id: u64,
    pub family_rank: usize,
}

/// Complete output of 4-mode strict token-budget packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeniusPackResult {
    pub mode: GeniusQueryMode,
    pub budget_tokens: usize,
    pub used_tokens: usize,
    /// Root candidate `occ_id`s whose complete premise closure was packed.
    pub selected_claim_ids: Vec<u64>,
    /// All occurrence IDs emitted in `rendered` (premises + selected claims in emission order).
    pub included_occ_ids: Vec<u64>,
    /// Candidate `occ_id`s skipped because their mandatory premise closure exceeded remaining budget.
    pub skipped_over_budget_ids: Vec<u64>,
    /// Exact serialized prompt context guaranteed to satisfy
    /// `tokenizer.encode_text(&rendered).len() == used_tokens <= budget_tokens`.
    pub rendered: String,
}

/// Extract normalized lexical + mathematical identifier terms from text or query.
pub fn extract_index_terms(s: &str) -> BTreeSet<String> {
    let normalized = normalize_scripts(s);
    let mut rest = normalized.as_ref();
    let mut words = BTreeSet::new();
    let mut prose = String::with_capacity(rest.len());
    let mut after_operator = false;
    let mut pending_single_var: Option<&str> = None;

    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            prose.push(' ');
            rest = rest.trim_start();
            continue;
        }
        if c.is_ascii_digit()
            || (c == '.' && rest.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        {
            let n = number_len(rest);
            if n > 0 && !rest[n..].starts_with(char::is_alphabetic) {
                rest = &rest[n..];
                prose.push(' ');
                after_operator = false;
                pending_single_var = None;
                continue;
            }
        }
        if c.is_alphanumeric() {
            let tail = rest.trim_start_matches(|ch: char| ch.is_alphanumeric() || ch == '_');
            let token = &rest[..rest.len() - tail.len()];
            pending_single_var = (token.len() == 1 && c.is_ascii_alphabetic()).then_some(token);
            if pending_single_var.is_some() && (after_operator || normalized.trim() == token) {
                words.insert(token.to_ascii_lowercase());
            }
            after_operator = false;
            if token.contains('_') && token.contains(char::is_alphabetic) {
                let parts: Vec<String> = token.split('_').map(normalize_symbol).collect();
                words.insert(parts.join("_").to_lowercase());
                for p in &parts {
                    if p.chars().any(char::is_alphabetic) && p.len() > 1 {
                        words.insert(p.to_lowercase());
                    }
                }
                prose.push_str(&parts.join(" "));
            } else {
                let sym = normalize_symbol(token);
                if sym != token && sym.chars().any(char::is_alphabetic) {
                    words.insert(sym.to_lowercase());
                }
                prose.push_str(&sym);
            }
            rest = tail;
        } else {
            let n = if c == '\\' {
                let alpha = rest[1..].bytes().take_while(u8::is_ascii_alphabetic).count();
                if alpha > 0 {
                    1 + alpha
                } else {
                    c.len_utf8()
                }
            } else if ["<=", ">=", "==", "!="].iter().any(|op| rest.starts_with(op)) {
                2
            } else {
                c.len_utf8()
            };
            let op_tok = &rest[..n];
            if op_tok.starts_with('\\') && op_tok.len() > 1 && parse_rel_operator(op_tok).is_none()
            {
                let sym = normalize_symbol(op_tok);
                if sym.chars().all(char::is_alphabetic) {
                    words.insert(sym.to_lowercase());
                    prose.push(' ');
                    prose.push_str(&sym);
                    rest = &rest[n..];
                    after_operator = false;
                    pending_single_var = None;
                    continue;
                }
            }
            after_operator = parse_rel_operator(op_tok).is_some()
                || matches!(op_tok, "+" | "-" | "*" | "/" | "^" | "$");
            if let Some(v) = pending_single_var.take().filter(|_| after_operator) {
                words.insert(v.to_ascii_lowercase());
            }
            prose.push(match c {
                '-' | '\'' | '’' | '\u{3099}' | '\u{309a}' => c,
                _ => ' ',
            });
            rest = &rest[if after_operator { n } else { c.len_utf8() }..];
        }
    }

    for stem in content_stems(&prose) {
        if stem.chars().any(char::is_alphabetic) {
            words.insert(normalize_symbol(&stem).to_lowercase());
        }
    }
    words
}

fn extract_query_scopes(query: &str, explicit: &ClaimScope) -> Vec<ScopeBinding> {
    let mut bindings: BTreeSet<ScopeBinding> = explicit.bindings().iter().cloned().collect();
    for raw_tok in query.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| {
            matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'')
        });
        if let Ok(sb) = cleaned.parse::<ScopeBinding>() {
            bindings.insert(sb);
        }
    }
    bindings.into_iter().collect()
}

fn has_negative_cue(text: &str) -> bool {
    let low = text.to_lowercase();
    [
        "counterexample",
        "counter-example",
        "refut",
        "falsif",
        "contradict",
        "environment failure",
        "env_fail",
        "failed",
        "failure",
        "overflow",
        "underflow",
        "crash",
        "out of memory",
        "diverg",
        "violat",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

#[derive(Default)]
struct QueryMatches {
    words: BTreeSet<String>,
    relations: BTreeSet<MathRelation>,
    scopes: Vec<ScopeBinding>,
}

impl QueryMatches {
    fn from_query(query: &str, required_scope: &ClaimScope) -> Self {
        let is_pure_number = |s: &str| {
            let s = s.trim_start_matches(['-', '+']);
            !s.is_empty() && number_len(s) == s.len()
        };
        Self {
            words: extract_index_terms(query),
            relations: extract_relations(query)
                .into_iter()
                .filter(|r| !is_pure_number(&r.lhs) || !is_pure_number(&r.rhs))
                .collect(),
            scopes: extract_query_scopes(query, required_scope),
        }
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone)]
enum BundleInfoUnit {
    Word(String),
    Relation(MathRelation),
    Scope(ScopeBinding),
}

struct PreparedBundle {
    candidate: GeniusCandidate,
    /// `(occ_id, rendered_block, standalone_token_estimate)` in topological emission order.
    entries: Vec<(u64, String, usize)>,
    info_units: BTreeSet<BundleInfoUnit>,
    has_active_evidence: bool,
}

fn format_evidence_line(ev: &EvidenceRecord) -> String {
    let mut line = format!("  | evidence: {}", ev.outcome.as_str());
    if !ev.scope.is_empty() {
        line.push_str(&format!(" scope={}", ev.scope));
    }
    if !ev.verifier.is_empty() {
        line.push_str(&format!(" verifier={}", ev.verifier));
    }
    if !ev.artifact.is_empty() {
        line.push_str(&format!(" artifact={}", ev.artifact));
    }
    if !ev.note.is_empty() {
        line.push_str(&format!(" note={:?}", ev.note));
    }
    line
}

fn render_occurrence_entry(
    corpus: &GeniusCorpus,
    occ_id: u64,
    is_root: bool,
    mode: GeniusQueryMode,
) -> Option<(String, bool)> {
    let occ = corpus.get_occurrence(occ_id)?;
    let tag = if is_root && mode == GeniusQueryMode::Proof {
        "VerifiedClaim"
    } else if !is_root && occ.role == OccurrenceRole::Claim {
        "Premise"
    } else {
        match occ.role {
            OccurrenceRole::StandingAssumption => "Assumption",
            OccurrenceRole::Definition => "Definition",
            OccurrenceRole::CaseClause => "Case",
            OccurrenceRole::TableCell => "Cell",
            OccurrenceRole::ExperimentResult => "Result",
            OccurrenceRole::ProofStep => "Step",
            OccurrenceRole::Claim => "Claim",
        }
    };

    let mut block = if occ.scope.is_empty() {
        format!("[{tag} occ={occ_id}] {}", occ.text.trim())
    } else {
        format!(
            "[{tag} occ={occ_id} scope={}] {}",
            occ.scope,
            occ.text.trim()
        )
    };

    let events = corpus.active_evidence_for(occ_id);
    let mut has_ev = false;
    for ev in events {
        has_ev = true;
        block.push('\n');
        block.push_str(&format_evidence_line(ev));
    }
    Some((block, has_ev))
}

fn expand_prerequisite_dependents(corpus: &GeniusCorpus, seed: u64) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    let mut stack = vec![seed];
    while let Some(id) = stack.pop() {
        if !out.insert(id) {
            continue;
        }
        let Some(occ) = corpus.get_occurrence(id) else {
            continue;
        };
        if matches!(
            occ.role,
            OccurrenceRole::StandingAssumption
                | OccurrenceRole::Definition
                | OccurrenceRole::CaseClause
                | OccurrenceRole::TableCell
        ) {
            for &dep_id in corpus.incoming_dependents(id) {
                stack.push(dep_id);
            }
        }
    }
    out
}

fn scope_relation(occ_scope: &ClaimScope, requested: &[ScopeBinding]) -> (usize, bool) {
    if requested.is_empty() {
        return (0, false);
    }
    let mut matched = 0usize;
    let mut conflicted = false;
    for req in requested {
        for b in occ_scope.bindings() {
            if b.slot == req.slot && b.dimension == req.dimension {
                if b.value == req.value {
                    matched += 1;
                } else {
                    conflicted = true;
                }
            }
        }
    }
    (matched, conflicted)
}

/// Rank candidate occurrences for `query` under `options` before token-budget truncation.
pub fn rank_genius_candidates(
    corpus: &GeniusCorpus,
    query: &str,
    options: &GeniusPackOptions,
) -> Vec<GeniusCandidate> {
    let req = QueryMatches::from_query(query, &options.required_scope);
    rank_with_requested(corpus, &req, options)
}

fn rank_with_requested(
    corpus: &GeniusCorpus,
    requested: &QueryMatches,
    options: &GeniusPackOptions,
) -> Vec<GeniusCandidate> {
    if options.top_k == 0 {
        return Vec::new();
    }

    #[derive(Default)]
    struct HitAcc {
        words: BTreeSet<String>,
        relations: BTreeSet<MathRelation>,
        scope_hits: usize,
    }

    let mut hit_map: HashMap<u64, HitAcc> = HashMap::new();
    let mut relation_operand_terms = BTreeSet::new();

    for rel in &requested.relations {
        relation_operand_terms.extend(extract_index_terms(&rel.lhs));
        relation_operand_terms.extend(extract_index_terms(&rel.rhs));
        for &seed in corpus.math_index().lookup(rel) {
            if corpus.is_tombstoned(seed) {
                continue;
            }
            for target_id in expand_prerequisite_dependents(corpus, seed) {
                hit_map
                    .entry(target_id)
                    .or_default()
                    .relations
                    .insert(rel.clone());
            }
        }
    }

    for word in &requested.words {
        for &seed in corpus.word_postings(word) {
            if corpus.is_tombstoned(seed) {
                continue;
            }
            if relation_operand_terms.contains(word) {
                hit_map
                    .entry(seed)
                    .or_default()
                    .words
                    .insert(word.clone());
                continue;
            }
            for target_id in expand_prerequisite_dependents(corpus, seed) {
                hit_map
                    .entry(target_id)
                    .or_default()
                    .words
                    .insert(word.clone());
            }
        }
    }

    if !requested.scopes.is_empty() {
        for id in corpus.occurrence_ids() {
            if corpus.is_tombstoned(id) {
                continue;
            }
            if let Some(occ) = corpus.get_occurrence(id) {
                let (m, conflict) = scope_relation(&occ.scope, &requested.scopes);
                if m > 0 && !conflict {
                    hit_map.entry(id).or_default().scope_hits = m;
                }
            }
        }
    }

    let mut candidates = Vec::new();
    for (id, hits) in hit_map {
        let Some(occ) = corpus.get_occurrence(id) else {
            continue;
        };
        if corpus.is_tombstoned(id)
            || occ.is_local()
            || occ.role == OccurrenceRole::StandingAssumption
        {
            continue;
        }

        let (_scope_matches, scope_conflict) =
            scope_relation(&occ.scope, options.required_scope.bindings());

        if options.mode == GeniusQueryMode::Proof {
            if scope_conflict || !corpus.is_proof_eligible(id) {
                continue;
            }
            if !options.required_scope.is_empty()
                && !options
                    .required_scope
                    .bindings()
                    .iter()
                    .all(|req| occ.scope.bindings().contains(req))
            {
                continue;
            }
        }

        let mut score = (hits.words.len() as f64)
            + 4.0 * (hits.relations.len() as f64)
            + 3.0 * (hits.scope_hits as f64);

        if !requested.relations.is_empty() && hits.relations.is_empty() {
            score *= 0.25;
        }

        match options.mode {
            GeniusQueryMode::Explore => {}
            GeniusQueryMode::Proof => {
                score *= 1.5;
            }
            GeniusQueryMode::Counterexample => {
                if corpus.has_outcome(id, EvidenceOutcome::CounterexampleFound) {
                    score *= 4.0;
                } else if corpus.has_outcome(id, EvidenceOutcome::Challenged) {
                    score *= 2.5;
                } else if corpus.has_outcome(id, EvidenceOutcome::EnvFailureRetryable) {
                    score *= 2.0;
                }
                if has_negative_cue(&occ.text) {
                    score *= 1.75;
                }
            }
            GeniusQueryMode::Ml => {
                let (q_scope_matches, q_scope_conflict) =
                    scope_relation(&occ.scope, &requested.scopes);
                if q_scope_conflict {
                    score *= 0.2;
                } else if q_scope_matches > 0 {
                    score *= 3.5;
                } else if !occ.scope.is_empty() {
                    score *= 1.6;
                }
                if corpus.has_outcome(id, EvidenceOutcome::ReproducedUnderScope)
                    || corpus.has_outcome(id, EvidenceOutcome::EnvFailureRetryable)
                {
                    score *= 3.0;
                }
                if matches!(
                    occ.role,
                    OccurrenceRole::ExperimentResult | OccurrenceRole::TableCell
                ) {
                    score *= 1.5;
                }
            }
        }

        let family_id = corpus.cold_start_index().family(id);
        candidates.push(GeniusCandidate {
            occ_id: id,
            score,
            family_id,
            family_rank: 1,
        });
    }

    let cmp_cand = |a: &GeniusCandidate, b: &GeniusCandidate| {
        b.score.total_cmp(&a.score).then(a.occ_id.cmp(&b.occ_id))
    };
    candidates.sort_by(cmp_cand);

    // Assign family_rank via 24-band MinHash ColdStartIndex and damp repetitive paraphrases.
    let mut family_counts: HashMap<u64, usize> = HashMap::new();
    for cand in &mut candidates {
        let rank = family_counts.entry(cand.family_id).or_insert(0);
        *rank += 1;
        cand.family_rank = *rank;
        if *rank > 1 {
            match options.mode {
                GeniusQueryMode::Explore => {
                    cand.score *= ColdStartIndex::damping_multiplier(*rank);
                }
                _ => {
                    // Mild harmonic tie-breaker while keeping distinct evidence/scopes protected.
                    cand.score *= 1.0 / ((*rank as f64).sqrt());
                }
            }
        }
    }

    candidates.sort_by(cmp_cand);
    candidates.truncate(options.top_k);
    candidates
}

fn build_bundle<T: Tokenizer>(
    corpus: &GeniusCorpus,
    cand: GeniusCandidate,
    mode: GeniusQueryMode,
    tokenizer: &T,
    line_token_cache: &mut HashMap<String, usize>,
) -> Option<PreparedBundle> {
    let mut closure_ids = transitive_premise_closure(corpus, cand.occ_id).ok()?;

    // Verify every mandatory prerequisite is live (and strictly proof-clean in Proof mode).
    for &nid in &closure_ids {
        let occ = corpus.get_occurrence(nid)?;
        if corpus.is_tombstoned(nid) || occ.is_local() {
            return None;
        }
        if mode == GeniusQueryMode::Proof && !corpus.is_node_clean_for_proof_closure(nid, nid == cand.occ_id) {
            return None;
        }
    }

    // Attach non-tombstoned TableCondition headers for TableCell items.
    let mut seen_ids: HashSet<u64> = closure_ids.iter().copied().collect();
    let mut cursor = 0usize;
    while cursor < closure_ids.len() {
        let curr = closure_ids[cursor];
        for edge in corpus.outgoing_edges(curr) {
            if edge.kind == DependencyKind::TableCondition
                && !corpus.is_tombstoned(edge.to_occ)
                && seen_ids.insert(edge.to_occ)
            {
                // Insert table header condition before the cell that references it.
                closure_ids.insert(cursor, edge.to_occ);
                cursor += 1;
            }
        }
        cursor += 1;
    }

    let mut entries = Vec::with_capacity(closure_ids.len());
    let mut info_units = BTreeSet::new();
    let mut has_active_evidence = false;

    for id in closure_ids {
        let occ = corpus.get_occurrence(id)?;
        let (rendered_block, has_ev) =
            render_occurrence_entry(corpus, id, id == cand.occ_id, mode)?;
        has_active_evidence |= has_ev;
        let est_tokens = *line_token_cache
            .entry(rendered_block.clone())
            .or_insert_with(|| tokenizer.encode_text(&rendered_block).len());
        entries.push((id, rendered_block, est_tokens));

        for w in extract_index_terms(&occ.text) {
            info_units.insert(BundleInfoUnit::Word(w));
        }
        for r in extract_relations(&occ.text) {
            info_units.insert(BundleInfoUnit::Relation(r));
        }
        for sb in occ.scope.bindings() {
            info_units.insert(BundleInfoUnit::Scope(sb.clone()));
        }
    }

    Some(PreparedBundle {
        candidate: cand,
        entries,
        info_units,
        has_active_evidence,
    })
}

/// Execute 4-mode retrieval and strict token-budget packing over `corpus` using `tokenizer`.
pub fn pack_genius_query<T: Tokenizer>(
    corpus: &GeniusCorpus,
    query: &str,
    options: &GeniusPackOptions,
    tokenizer: &T,
) -> GeniusPackResult {
    if options.budget_tokens == 0 || options.top_k == 0 {
        return GeniusPackResult {
            mode: options.mode,
            budget_tokens: options.budget_tokens,
            used_tokens: 0,
            selected_claim_ids: Vec::new(),
            included_occ_ids: Vec::new(),
            skipped_over_budget_ids: Vec::new(),
            rendered: String::new(),
        };
    }

    let requested = QueryMatches::from_query(query, &options.required_scope);
    let ranked = rank_with_requested(corpus, &requested, options);

    let mut line_token_cache: HashMap<String, usize> = HashMap::new();
    let mut pool: Vec<PreparedBundle> = ranked
        .into_iter()
        .filter_map(|c| build_bundle(corpus, c, options.mode, tokenizer, &mut line_token_cache))
        .collect();

    let mut rendered = String::new();
    let mut used_tokens = 0usize;
    let mut included_set: HashSet<u64> = HashSet::new();
    let mut included_occ_ids: Vec<u64> = Vec::new();
    let mut selected_claim_ids: Vec<u64> = Vec::new();
    let mut skipped_over_budget_ids: Vec<u64> = Vec::new();
    let mut covered_info: BTreeSet<BundleInfoUnit> = BTreeSet::new();
    let mut covered_families: HashSet<u64> = HashSet::new();

    while !pool.is_empty() {
        // Rank remaining candidate bundles by submodular marginal utility / sqrt(marginal_cost).
        let mut scored_indices: Vec<(usize, f64)> = Vec::with_capacity(pool.len());

        for (idx, b) in pool.iter().enumerate() {
            if included_set.contains(&b.candidate.occ_id) {
                continue;
            }
            let new_info_count = b.info_units.difference(&covered_info).count();
            // In Explore mode, suppress duplicate paraphrase restatements in an already-covered
            // ColdStartIndex family (which already separates distinct premises/scopes/counterexamples).
            if options.mode == GeniusQueryMode::Explore
                && covered_families.contains(&b.candidate.family_id)
                && !b.has_active_evidence
            {
                continue;
            }

            let est_marginal_tokens: usize = b
                .entries
                .iter()
                .filter(|(id, _, _)| !included_set.contains(id))
                .map(|(_, _, cost)| *cost)
                .sum();
            if est_marginal_tokens == 0 {
                continue;
            }

            let novelty_ratio =
                (new_info_count as f64) / (b.info_units.len().max(1) as f64);
            let novelty_factor = 0.35 + 0.65 * novelty_ratio;
            let utility =
                b.candidate.score * novelty_factor / (est_marginal_tokens.max(1) as f64).sqrt();
            scored_indices.push((idx, utility));
        }

        if scored_indices.is_empty() {
            break;
        }
        scored_indices.sort_by(|(i1, s1), (i2, s2)| {
            s2.total_cmp(s1)
                .then_with(|| pool[*i1].candidate.occ_id.cmp(&pool[*i2].candidate.occ_id))
        });

        let mut committed_one = false;
        let mut overflowed_indices: Vec<usize> = Vec::new();

        for (cand_idx, _) in scored_indices {
            let checkpoint_len = rendered.len();
            let mut newly_added_ids = Vec::new();

            for (occ_id, block, _) in &pool[cand_idx].entries {
                if !included_set.contains(occ_id) && !newly_added_ids.contains(occ_id) {
                    if !rendered.is_empty() {
                        rendered.push('\n');
                    }
                    rendered.push_str(block);
                    newly_added_ids.push(*occ_id);
                }
            }

            // Exact `.bvocab` / Tokenizer check across the entire serialized buffer
            // (including newline boundary merges, headers, occ_ids, premises, and evidence).
            let exact_tokens = tokenizer.encode_text(&rendered).len();
            if exact_tokens <= options.budget_tokens {
                used_tokens = exact_tokens;
                for id in newly_added_ids {
                    included_set.insert(id);
                    included_occ_ids.push(id);
                }
                let chosen = pool.remove(cand_idx);
                selected_claim_ids.push(chosen.candidate.occ_id);
                covered_families.insert(chosen.candidate.family_id);
                covered_info.extend(chosen.info_units);
                committed_one = true;
                break;
            } else {
                // Atomic rollback: never emit a partial premise chain or overflow by 1 token.
                rendered.truncate(checkpoint_len);
                skipped_over_budget_ids.push(pool[cand_idx].candidate.occ_id);
                overflowed_indices.push(cand_idx);
            }
        }

        if !overflowed_indices.is_empty() {
            // Remove any bundles we already proved exceed the current remaining budget
            // (since `rendered` only grows, an overflowing bundle with no shared premises
            // cannot fit; removing them in descending index order prevents re-tokenizing).
            // Note: if `committed_one` shifted indices after `cand_idx`, we only drop when
            // `!committed_one` (which breaks cleanly) or drop indices safely if no commit occurred.
            if !committed_one {
                break;
            }
            // Deduplicate `skipped_over_budget_ids` in case a bundle is retried after a shared
            // premise is added, or remove pure-unshared overflows.
            skipped_over_budget_ids.dedup();
        }

        if !committed_one {
            break;
        }
    }

    // Remove any ID from `skipped_over_budget_ids` if a later shared-premise commit made it fit!
    skipped_over_budget_ids.retain(|id| !selected_claim_ids.contains(id));

    debug_assert_eq!(used_tokens, tokenizer.encode_text(&rendered).len());
    debug_assert!(used_tokens <= options.budget_tokens);

    GeniusPackResult {
        mode: options.mode,
        budget_tokens: options.budget_tokens,
        used_tokens,
        selected_claim_ids,
        included_occ_ids,
        skipped_over_budget_ids,
        rendered,
    }
}
