//! Phase G2 (`#6`, `#7`, `#8`, `#9`): Babelea-Genius Academic Query, Math Relation Normalization,
//! 24-Band MinHash Paraphrase Suppression, Transitive Premise Closure (`context_sha256`),
//! 4-Mode Strict `.bvocab` Budget Packing, and Babelea Sigma MUC / Frontier Integration.

pub mod cold_start;
pub mod context;
pub mod math_rel;
pub mod packer;
pub mod sigma_bridge;

pub use cold_start::{ColdStartIndex, CopyKey, MINHASH_BANDS};
pub use context::{
    compute_claim_context_sha256, compute_context_sha256, format_context_sha256_hex,
    transitive_premise_closure, ContextClosureError,
};
pub use math_rel::{
    extract_relations, normalize_math_identifier, normalize_scripts, normalize_symbol,
    parse_rel_operator, MathRelIndex, MathRelOp, MathRelation,
};
pub use packer::{
    extract_index_terms, pack_genius_query, rank_genius_candidates, GeniusCandidate,
    GeniusPackOptions, GeniusPackResult, GeniusQueryMode,
};
pub use sigma_bridge::{
    analyze_frontier_dag, analyze_frontier_dag_selected, check_cross_paper_premises,
    compute_corpus_frontier, detect_vacuous_premises, diff_corpus_context_epistemic,
    is_claim_vacuous, parse_exact_decimal_scaled, CorpusContextDriftReport, FrontierActionItem,
    FrontierError, FrontierNodeImpact, FrontierNodeState, FrontierReport, PremiseCheckReport,
    PremiseCheckRequest, PremiseSatStatus, ScopedVar, SigmaBridgeError,
};

use crate::serve::bproof::{hash256, hex_encode_32};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

// ---------------------------------------------------------------------------
// Uncertainty & Formal Proof Taint Bitmasks (Issue #8)
// ---------------------------------------------------------------------------

pub const OCR_AMBIGUOUS: u16 = 1 << 0;
pub const UNRESOLVED_REF: u16 = 1 << 1;
pub const PROOF_LOCAL: u16 = 1 << 2;
pub const TRUNCATED_SPAN: u16 = 1 << 3;
pub const MACRO_UNEXPANDED: u16 = 1 << 4;
pub const TAINT_SORRY: u16 = 1 << 5;
pub const TAINT_UNAUDITED_AXIOM: u16 = 1 << 6;

/// Union of all uncertainty and formal-proof taint flags strictly excluded in `Proof` mode.
pub const ALL_PROOF_DISQUALIFYING_FLAGS: u16 = OCR_AMBIGUOUS
    | UNRESOLVED_REF
    | PROOF_LOCAL
    | TRUNCATED_SPAN
    | MACRO_UNEXPANDED
    | TAINT_SORRY
    | TAINT_UNAUDITED_AXIOM;

// ---------------------------------------------------------------------------
// Core Structural & Epistemic Types
// ---------------------------------------------------------------------------

/// Structural role of an extracted occurrence inside a paper or formal proof artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum OccurrenceRole {
    Claim = 0,
    StandingAssumption = 1,
    Definition = 2,
    CaseClause = 3,
    ProofStep = 4,
    TableCell = 5,
    ExperimentResult = 6,
}

/// Directed dependency relation `from_occ -> to_occ` (`from_occ` depends on `to_occ`).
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
    /// Returns `true` for mandatory premise-closure edges (`Requires`, `CaseOf`, `Defines`).
    #[inline]
    pub fn is_premise_closure(self) -> bool {
        matches!(self, Self::Requires | Self::CaseOf | Self::Defines)
    }
}

/// Directed dependency edge between two occurrence IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DependencyEdge {
    pub from_occ: u64,
    pub to_occ: u64,
    pub kind: DependencyKind,
}

impl DependencyEdge {
    pub const fn new(from_occ: u64, to_occ: u64, kind: DependencyKind) -> Self {
        Self {
            from_occ,
            to_occ,
            kind,
        }
    }
}

fn is_scope_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

/// Typed categorical experimental/formal scope binding `slot.dimension=value`
/// (e.g. `run.dtype=fp32`, `hw.gpu=a100`, `lean.kernel=v4`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScopeBinding {
    pub slot: String,
    pub dimension: String,
    pub value: String,
}

impl ScopeBinding {
    pub fn new(
        slot: impl AsRef<str>,
        dimension: impl AsRef<str>,
        value: impl AsRef<str>,
    ) -> Result<Self, String> {
        let slot = slot.as_ref().trim().to_ascii_lowercase();
        let dimension = dimension.as_ref().trim().to_ascii_lowercase();
        let value = value.as_ref().trim().to_ascii_lowercase();
        if !slot.starts_with(|c: char| c.is_ascii_alphabetic())
            || !dimension.starts_with(|c: char| c.is_ascii_alphabetic())
            || !is_scope_token(&slot)
            || !is_scope_token(&dimension)
            || !is_scope_token(&value)
        {
            return Err(format!(
                "invalid scope binding '{slot}.{dimension}={value}'"
            ));
        }
        Ok(Self {
            slot,
            dimension,
            value,
        })
    }
}

impl fmt::Display for ScopeBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}={}", self.slot, self.dimension, self.value)
    }
}

impl FromStr for ScopeBinding {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some(at_rest) = trimmed.strip_prefix('@') {
            let parts: Vec<&str> = at_rest.split('/').collect();
            if parts.len() == 3 {
                return Self::new(parts[0], parts[1], parts[2]);
            }
        }
        let (lhs, val) = trimmed
            .split_once('=')
            .ok_or_else(|| format!("missing '=' in scope binding {trimmed:?}"))?;
        let (slot, dim) = lhs
            .split_once('.')
            .ok_or_else(|| format!("missing '.' in scope binding {trimmed:?}"))?;
        Self::new(slot, dim, val)
    }
}

/// Canonical sorted set of non-conflicting [`ScopeBinding`]s attached to a claim or receipt.
#[derive(Clone, Default, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClaimScope {
    bindings: Vec<ScopeBinding>,
}

impl ClaimScope {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_bindings(bindings: impl IntoIterator<Item = ScopeBinding>) -> Result<Self, String> {
        let mut map: BTreeMap<(String, String), ScopeBinding> = BTreeMap::new();
        for b in bindings {
            let key = (b.slot.clone(), b.dimension.clone());
            if let Some(prev) = map.get(&key) {
                if prev.value != b.value {
                    return Err(format!(
                        "conflicting scope values for {}.{}: {:?} vs {:?}",
                        b.slot, b.dimension, prev.value, b.value
                    ));
                }
            } else {
                map.insert(key, b);
            }
        }
        Ok(Self {
            bindings: map.into_values().collect(),
        })
    }

    pub fn bindings(&self) -> &[ScopeBinding] {
        &self.bindings
    }

    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }
}

impl fmt::Display for ClaimScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (idx, b) in self.bindings.iter().enumerate() {
            if idx > 0 {
                f.write_str(",")?;
            }
            write!(f, "{b}")?;
        }
        Ok(())
    }
}

impl FromStr for ClaimScope {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(Self::empty());
        }
        let mut parsed = Vec::new();
        for part in trimmed.split([',', ';']) {
            for tok in part.split_whitespace() {
                if !tok.is_empty() {
                    parsed.push(tok.parse::<ScopeBinding>()?);
                }
            }
        }
        Self::from_bindings(parsed)
    }
}

/// Verification or refutation outcome recorded against an occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EvidenceOutcome {
    FormallyChecked,
    ReproducedUnderScope,
    CounterexampleFound,
    Challenged,
    EnvFailureRetryable,
    Inconclusive,
    Revoked,
}

impl EvidenceOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FormallyChecked => "FormallyChecked",
            Self::ReproducedUnderScope => "ReproducedUnderScope",
            Self::CounterexampleFound => "CounterexampleFound",
            Self::Challenged => "Challenged",
            Self::EnvFailureRetryable => "EnvFailureRetryable",
            Self::Inconclusive => "Inconclusive",
            Self::Revoked => "Revoked",
        }
    }
}

/// Verification receipt or negative evidence entry attached to an occurrence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceRecord {
    pub occ_id: u64,
    pub outcome: EvidenceOutcome,
    pub scope: ClaimScope,
    pub verifier: String,
    pub artifact: String,
    pub note: String,
    /// Optional `context_sha256` bound at verification time; automatically invalidated if
    /// the live premise closure drifts!
    pub context_sha256: Option<[u8; 32]>,
}

impl EvidenceRecord {
    pub fn new(occ_id: u64, outcome: EvidenceOutcome) -> Self {
        Self {
            occ_id,
            outcome,
            scope: ClaimScope::empty(),
            verifier: String::new(),
            artifact: String::new(),
            note: String::new(),
            context_sha256: None,
        }
    }

    pub fn with_verifier(
        mut self,
        verifier: impl Into<String>,
        artifact: impl Into<String>,
    ) -> Self {
        self.verifier = verifier.into();
        self.artifact = artifact.into();
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = note.into();
        self
    }

    pub fn with_scope(mut self, scope: ClaimScope) -> Self {
        self.scope = scope;
        self
    }

    pub fn with_context_sha256(mut self, digest: [u8; 32]) -> Self {
        self.context_sha256 = Some(digest);
        self
    }
}

/// Extracted academic statement, standing assumption, definition, table cell, or ML run result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeniusOccurrence {
    pub occ_id: u64,
    pub doc_id: String,
    pub role: OccurrenceRole,
    pub text: String,
    pub scope_path: Vec<String>,
    pub scope: ClaimScope,
    pub uncertainty_flags: u16,
    pub tombstoned: bool,
}

impl GeniusOccurrence {
    pub fn new(
        occ_id: u64,
        doc_id: impl Into<String>,
        role: OccurrenceRole,
        text: impl Into<String>,
    ) -> Self {
        Self {
            occ_id,
            doc_id: doc_id.into(),
            role,
            text: text.into(),
            scope_path: Vec::new(),
            scope: ClaimScope::empty(),
            uncertainty_flags: 0,
            tombstoned: false,
        }
    }

    pub fn with_flags(mut self, flags: u16) -> Self {
        self.uncertainty_flags = flags;
        self
    }

    pub fn with_scope(mut self, scope: ClaimScope) -> Self {
        self.scope = scope;
        self
    }

    pub fn with_scope_str(mut self, scope_spec: &str) -> Result<Self, String> {
        self.scope = scope_spec.parse()?;
        Ok(self)
    }

    pub fn with_scope_path(mut self, path: Vec<String>) -> Self {
        self.scope_path = path;
        self
    }

    pub fn with_tombstoned(mut self, tombstoned: bool) -> Self {
        self.tombstoned = tombstoned;
        self
    }

    #[inline]
    pub fn is_local(&self) -> bool {
        (self.uncertainty_flags & PROOF_LOCAL != 0) || self.role == OccurrenceRole::ProofStep
    }

    #[inline]
    pub fn is_hypothesis(&self) -> bool {
        matches!(
            self.role,
            OccurrenceRole::StandingAssumption
                | OccurrenceRole::Definition
                | OccurrenceRole::CaseClause
        )
    }
}

/// Self-contained Phase G2 indexed academic corpus unifying `MathRelIndex`, `ColdStartIndex`,
/// premise dependency DAGs, `context_sha256` verification bindings, 4-mode `.bvocab` packing,
/// and Babelea Sigma MUC / frontier analysis.
#[derive(Clone, Debug, Default)]
pub struct GeniusCorpus {
    occurrences: BTreeMap<u64, GeniusOccurrence>,
    outgoing: BTreeMap<u64, Vec<DependencyEdge>>,
    incoming: BTreeMap<u64, Vec<u64>>,
    evidence: BTreeMap<u64, Vec<EvidenceRecord>>,
    tombstoned_overlay: BTreeSet<u64>,
    math: MathRelIndex,
    words: BTreeMap<String, Vec<u64>>,
    cold_start: ColdStartIndex,
}

impl GeniusCorpus {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build and index a complete [`GeniusCorpus`] from occurrences, dependency edges, and evidence.
    pub fn build(
        occurrences: impl IntoIterator<Item = GeniusOccurrence>,
        edges: impl IntoIterator<Item = DependencyEdge>,
        evidence: impl IntoIterator<Item = EvidenceRecord>,
    ) -> Self {
        let mut corpus = Self::new();
        for occ in occurrences {
            corpus.occurrences.insert(occ.occ_id, occ);
        }
        for edge in edges {
            corpus.push_edge_raw(edge);
        }
        for ev in evidence {
            corpus.evidence.entry(ev.occ_id).or_default().push(ev);
        }
        corpus.rebuild_indices();
        corpus
    }

    fn push_edge_raw(&mut self, edge: DependencyEdge) {
        let out_list = self.outgoing.entry(edge.from_occ).or_default();
        if !out_list.contains(&edge) {
            out_list.push(edge);
            out_list.sort();
        }
        let in_list = self.incoming.entry(edge.to_occ).or_default();
        if let Err(pos) = in_list.binary_search(&edge.from_occ) {
            in_list.insert(pos, edge.from_occ);
        }
    }

    /// Insert or replace an occurrence and refresh derived indices.
    pub fn insert_occurrence(&mut self, occ: GeniusOccurrence) {
        self.occurrences.insert(occ.occ_id, occ);
        self.rebuild_indices();
    }

    /// Add a dependency edge `from_occ -> to_occ` (`from_occ` depends on `to_occ`) and refresh indices.
    pub fn add_edge(&mut self, from_occ: u64, to_occ: u64, kind: DependencyKind) {
        self.push_edge_raw(DependencyEdge::new(from_occ, to_occ, kind));
        self.rebuild_indices();
    }

    /// Record an evidence event against `ev.occ_id`.
    pub fn record_evidence(&mut self, ev: EvidenceRecord) {
        self.evidence.entry(ev.occ_id).or_default().push(ev);
    }

    /// Record a `FormallyChecked` verification receipt automatically anchored to the live
    /// transitive [`compute_claim_context_sha256`] digest of `occ_id`.
    pub fn record_formal_verification(
        &mut self,
        occ_id: u64,
        verifier: impl Into<String>,
        artifact: impl Into<String>,
    ) -> Result<[u8; 32], ContextClosureError> {
        let digest = compute_claim_context_sha256(self, occ_id)?;
        let scope = self
            .get_occurrence(occ_id)
            .map(|o| o.scope.clone())
            .unwrap_or_default();
        self.record_evidence(
            EvidenceRecord::new(occ_id, EvidenceOutcome::FormallyChecked)
                .with_scope(scope)
                .with_verifier(verifier, artifact)
                .with_context_sha256(digest),
        );
        Ok(digest)
    }

    /// Mark an occurrence as tombstoned in the live overlay.
    pub fn tombstone(&mut self, occ_id: u64) {
        self.tombstoned_overlay.insert(occ_id);
        self.rebuild_indices();
    }

    /// Rebuild `MathRelIndex`, lexical term postings, and 24-band MinHash `ColdStartIndex`.
    pub fn rebuild_indices(&mut self) {
        let mut math = MathRelIndex::new();
        let mut words: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        let mut copy_entries: Vec<(u64, CopyKey)> = Vec::with_capacity(self.occurrences.len());

        let ids: Vec<u64> = self.occurrences.keys().copied().collect();
        for id in ids {
            if self.is_tombstoned(id) {
                continue;
            }
            let occ = &self.occurrences[&id];
            math.index_text(id, &occ.text);
            for term in extract_index_terms(&occ.text) {
                let list = words.entry(term).or_default();
                if list.last() != Some(&id) {
                    list.push(id);
                }
            }

            // Build canonical transitive premise fingerprints so `ColdStartIndex` strictly
            // protects occurrences with distinct premise sets or distinct scope bindings!
            let premise_conditions = self.canonical_premise_fingerprints(id);
            let scope_bindings: Vec<String> = occ
                .scope
                .bindings()
                .iter()
                .map(ToString::to_string)
                .collect();
            copy_entries.push((
                id,
                CopyKey::new(occ.role, premise_conditions, scope_bindings, &occ.text),
            ));
        }

        self.math = math;
        self.words = words;
        self.cold_start = ColdStartIndex::build(copy_entries);
    }

    fn canonical_premise_fingerprints(&self, root_id: u64) -> Vec<String> {
        let prereq_ids: Vec<u64> = match transitive_premise_closure(self, root_id) {
            Ok(closure) => closure.into_iter().filter(|&n| n != root_id).collect(),
            Err(_) => self
                .outgoing_edges(root_id)
                .iter()
                .filter(|e| e.kind.is_premise_closure())
                .map(|e| e.to_occ)
                .collect(),
        };

        let mut fps = Vec::with_capacity(prereq_ids.len());
        for pid in prereq_ids {
            if let Some(p_occ) = self.get_occurrence(pid) {
                let rels = extract_relations(&p_occ.text);
                let terms: Vec<String> = extract_index_terms(&p_occ.text).into_iter().collect();
                let digest = hash256(
                    format!(
                        "role={}|scope={}|rels={:?}|terms={:?}",
                        p_occ.role as u8, p_occ.scope, rels, terms
                    )
                    .as_bytes(),
                );
                fps.push(hex_encode_32(&digest));
            } else {
                fps.push(format!("missing:{pid}"));
            }
        }
        fps.sort();
        fps.dedup();
        fps
    }

    #[inline]
    pub fn get_occurrence(&self, occ_id: u64) -> Option<&GeniusOccurrence> {
        self.occurrences.get(&occ_id)
    }

    pub fn occurrence_ids(&self) -> Vec<u64> {
        self.occurrences.keys().copied().collect()
    }

    pub fn document_ids(&self) -> BTreeSet<String> {
        self.occurrences
            .values()
            .map(|o| o.doc_id.clone())
            .collect()
    }

    pub fn outgoing_edges(&self, occ_id: u64) -> &[DependencyEdge] {
        self.outgoing
            .get(&occ_id)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    pub fn incoming_dependents(&self, occ_id: u64) -> &[u64] {
        self.incoming
            .get(&occ_id)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    #[inline]
    pub fn is_tombstoned(&self, occ_id: u64) -> bool {
        self.tombstoned_overlay.contains(&occ_id)
            || self.occurrences.get(&occ_id).is_none_or(|o| o.tombstoned)
    }

    #[inline]
    pub fn math_index(&self) -> &MathRelIndex {
        &self.math
    }

    #[inline]
    pub fn cold_start_index(&self) -> &ColdStartIndex {
        &self.cold_start
    }

    pub fn word_postings(&self, word: &str) -> &[u64] {
        self.words.get(word).map(Vec::as_slice).unwrap_or_default()
    }

    /// Return currently active evidence records for `occ_id`, filtering out revoked logs
    /// and any positive receipts (`FormallyChecked` / `ReproducedUnderScope`) whose bound
    /// `context_sha256` has been invalidated by transitive premise drift.
    pub fn active_evidence_for(&self, occ_id: u64) -> Vec<&EvidenceRecord> {
        let Some(records) = self.evidence.get(&occ_id) else {
            return Vec::new();
        };
        if records
            .last()
            .is_some_and(|r| r.outcome == EvidenceOutcome::Revoked)
        {
            return Vec::new();
        }
        let live_ctx = compute_claim_context_sha256(self, occ_id).ok();
        records
            .iter()
            .filter(|r| {
                if r.outcome == EvidenceOutcome::Revoked {
                    return false;
                }
                if matches!(
                    r.outcome,
                    EvidenceOutcome::FormallyChecked | EvidenceOutcome::ReproducedUnderScope
                ) {
                    if let Some(recorded_ctx) = r.context_sha256 {
                        return live_ctx == Some(recorded_ctx);
                    }
                }
                true
            })
            .collect()
    }

    pub fn has_outcome(&self, occ_id: u64, target: EvidenceOutcome) -> bool {
        self.active_evidence_for(occ_id)
            .into_iter()
            .any(|r| r.outcome == target)
    }

    pub fn is_verified_against_live_context(&self, occ_id: u64) -> bool {
        self.has_outcome(occ_id, EvidenceOutcome::FormallyChecked)
            || self.has_outcome(occ_id, EvidenceOutcome::ReproducedUnderScope)
    }

    pub fn is_formally_verified_fresh(&self, occ_id: u64) -> bool {
        !self.is_tombstoned(occ_id)
            && !self.has_outcome(occ_id, EvidenceOutcome::CounterexampleFound)
            && !self.has_outcome(occ_id, EvidenceOutcome::Challenged)
            && self.has_outcome(occ_id, EvidenceOutcome::FormallyChecked)
    }

    pub(crate) fn is_node_clean_for_proof_closure(&self, occ_id: u64, is_root: bool) -> bool {
        let Some(occ) = self.get_occurrence(occ_id) else {
            return false;
        };
        if self.is_tombstoned(occ_id)
            || occ.is_local()
            || (occ.uncertainty_flags & ALL_PROOF_DISQUALIFYING_FLAGS != 0)
            || self.has_outcome(occ_id, EvidenceOutcome::CounterexampleFound)
            || self.has_outcome(occ_id, EvidenceOutcome::Challenged)
        {
            return false;
        }
        if is_root || !occ.is_hypothesis() {
            self.is_formally_verified_fresh(occ_id)
        } else {
            true
        }
    }

    /// Strict `Proof`-mode eligibility gate for `occ_id` and its entire transitive prerequisite closure.
    pub fn is_proof_eligible(&self, occ_id: u64) -> bool {
        let Ok(closure) = transitive_premise_closure(self, occ_id) else {
            return false;
        };
        if is_claim_vacuous(self, occ_id) {
            return false;
        }
        closure
            .into_iter()
            .all(|nid| self.is_node_clean_for_proof_closure(nid, nid == occ_id))
    }

    /// Convenience wrapper for [`pack_genius_query`].
    pub fn pack_query<T: Tokenizer>(
        &self,
        query: &str,
        options: &GeniusPackOptions,
        tokenizer: &T,
    ) -> GeniusPackResult {
        pack_genius_query(self, query, options, tokenizer)
    }

    /// Convenience wrapper for [`rank_genius_candidates`].
    pub fn rank_query(&self, query: &str, options: &GeniusPackOptions) -> Vec<GeniusCandidate> {
        rank_genius_candidates(self, query, options)
    }

    /// Convenience wrapper for [`check_cross_paper_premises`].
    pub fn check_premises(
        &self,
        request: &PremiseCheckRequest,
    ) -> Result<PremiseCheckReport, SigmaBridgeError> {
        check_cross_paper_premises(self, request)
    }

    /// Convenience wrapper for [`compute_corpus_frontier`].
    pub fn frontier(
        &self,
        targets: &[u64],
        limit: usize,
    ) -> Result<FrontierReport, FrontierError> {
        compute_corpus_frontier(self, targets, limit)
    }
}
