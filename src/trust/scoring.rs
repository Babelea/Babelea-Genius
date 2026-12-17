//! Issue #12: 3-Tier Sybil-Resistant Trust Vector (`TrustSummary`) and
//! Transitive Dependency Demotion.
//!
//! Tiers:
//! 1. **Tier 1 ([`GeniusTrustTier::DeterministicProof`])**: Verified Lean 4 kernel
//!    receipts (`FormalPass`) and deterministic CI reproduction receipts (`Reproduced`),
//!    minus active `Refuted` receipts.
//! 2. **Tier 2 ([`GeniusTrustTier::BackedTrust`])**: OpenReview peer-review baseline +
//!    authenticated `BackedEndorsement` / `BackedDispute` carrying verifiable artifact
//!    hashes or counterexample spans, with per-principal deduplication (latest action
//!    wins) and organization-domain sublinear damping (`sqrt(count)` per `org_domain`).
//! 3. **Tier 3 ([`GeniusTrustTier::CommunityHype`])**: Idempotent per-principal
//!    `LightweightUpvote` counter with logarithmic scaling (`ln(1 + count)`) for trend
//!    sorting — **strictly isolated** so even 100,000+ Tier-3 upvotes never alter
//!    `proof_eligible`, `tier1_score`, or `tier2_score`.
//!
//! Transitive Dependency Demotion:
//! - Given any premise dependency map `occ_id -> &[premise_occ_id]`, if an upstream
//!   premise (e.g. `Theorem 3`) receives a `Refuted` receipt or an unresolved Tier-2
//!   `BackedDispute`, `Theorem 3` and every downstream claim/corollary transitively
//!   depending on it are automatically marked `disputed_or_refuted = true` and
//!   `proof_eligible = false`, while sibling theorems in the same paper remain
//!   completely unaffected.

use super::ledger::{
    ActorIdentity, DeterministicReceiptKind, OccId, TrustEventKind, TrustLedger, TrustTarget,
    DEFAULT_CLAIM_SCOPE,
};
use crate::serve::bproof::hex_encode_32;
use crate::serve::JsonVal;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Weight of a verified Lean 4 kernel receipt (`FormalPass`) in `tier1_score`.
pub const TIER1_FORMAL_PASS_WEIGHT: f64 = 2.0;

/// Weight of a deterministic CI reproduction receipt (`Reproduced`) in `tier1_score`.
pub const TIER1_REPRODUCED_WEIGHT: f64 = 1.0;

/// Penalty of an active refutation receipt (`Refuted`) in `tier1_score`.
pub const TIER1_REFUTED_PENALTY: f64 = 3.0;

/// The 3 strictly separated trust tiers in Babelea-Genius Phase G3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GeniusTrustTier {
    /// Tier 1: Deterministic machine verification (`FormalPass`, `Reproduced`).
    DeterministicProof = 1,
    /// Tier 2: OpenReview peer-review baseline + artifact/counterexample-backed votes.
    BackedTrust = 2,
    /// Tier 3: Lightweight community upvote hype/trend signal (isolated from proof/fact gates).
    CommunityHype = 3,
}

impl GeniusTrustTier {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::DeterministicProof),
            2 => Some(Self::BackedTrust),
            3 => Some(Self::CommunityHype),
            _ => None,
        }
    }

    pub fn as_u8(&self) -> u8 {
        *self as u8
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::DeterministicProof => "deterministic_proof",
            Self::BackedTrust => "backed_trust",
            Self::CommunityHype => "community_hype",
        }
    }
}

/// Trait abstracting over premise dependency maps `occ_id -> &[premise_occ_id]`.
pub trait PremiseDependencies {
    fn premises_of(&self, occ_id: OccId) -> &[OccId];
}

impl PremiseDependencies for () {
    fn premises_of(&self, _occ_id: OccId) -> &[OccId] {
        &[]
    }
}

impl PremiseDependencies for BTreeMap<OccId, Vec<OccId>> {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        self.get(&occ_id).map(Vec::as_slice).unwrap_or(&[])
    }
}

impl PremiseDependencies for BTreeMap<OccId, &[OccId]> {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        self.get(&occ_id).copied().unwrap_or(&[])
    }
}

impl PremiseDependencies for HashMap<OccId, Vec<OccId>> {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        self.get(&occ_id).map(Vec::as_slice).unwrap_or(&[])
    }
}

impl PremiseDependencies for HashMap<OccId, &[OccId]> {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        self.get(&occ_id).copied().unwrap_or(&[])
    }
}

impl PremiseDependencies for [(OccId, Vec<OccId>)] {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        for (k, v) in self {
            if *k == occ_id {
                return v.as_slice();
            }
        }
        &[]
    }
}

impl PremiseDependencies for [(OccId, &[OccId])] {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        for (k, v) in self {
            if *k == occ_id {
                return v;
            }
        }
        &[]
    }
}

impl<T: PremiseDependencies + ?Sized> PremiseDependencies for &T {
    fn premises_of(&self, occ_id: OccId) -> &[OccId] {
        (**self).premises_of(occ_id)
    }
}

/// Complete 3-tier Sybil-resistant trust evaluation summary for a claim (or paper).
#[derive(Clone, Debug, PartialEq)]
pub struct TrustSummary {
    pub occ_id: Option<OccId>,
    pub paper_id: Option<String>,
    pub scope: String,
    pub evaluated_context_sha256: Option<[u8; 32]>,

    // --- Tier 1: DeterministicProof ---
    pub formal_pass_count: usize,
    pub reproduced_count: usize,
    pub refuted_count: usize,
    pub check_failed_count: usize,
    pub tier1_score: f64,

    // --- Tier 2: BackedTrust (per-principal dedup + sqrt(org) damping) ---
    pub peer_review_count: usize,
    pub peer_review_score: f64,
    pub endorsement_count: usize,
    pub dispute_count: usize,
    pub distinct_endorsement_orgs: usize,
    pub distinct_dispute_orgs: usize,
    pub damped_endorsement_weight: f64,
    pub damped_dispute_weight: f64,
    pub tier2_score: f64,

    // --- Tier 3: CommunityHype (idempotent per-principal, log-scaled, strictly isolated) ---
    pub upvote_count: usize,
    pub tier3_score: f64,

    // --- Epistemic Status & Demotion Flags ---
    pub stale_context: bool,
    pub stale_event_count: usize,
    pub stale_dependencies: Vec<OccId>,
    pub directly_disputed_or_refuted: bool,
    pub tainted_by_dependencies: Vec<OccId>,
    pub disputed_or_refuted: bool,
    pub proof_eligible: bool,
    pub effective_tier: Option<GeniusTrustTier>,
}

impl TrustSummary {
    /// Whether this claim satisfies a minimum required trust tier (`1`, `2`, or `3`).
    /// Note: Tier `1` is highest (`DeterministicProof`), Tier `2` is `BackedTrust`,
    /// and Tier `3` is `CommunityHype`. Disputed, refuted, or stale claims return `false`.
    pub fn meets_min_tier(&self, min_tier: GeniusTrustTier) -> bool {
        if self.disputed_or_refuted || self.stale_context || !self.stale_dependencies.is_empty() {
            return false;
        }
        match self.effective_tier {
            Some(eff) => (eff as u8) <= (min_tier as u8),
            None => false,
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let mut m = BTreeMap::new();
        m.insert(
            "check_failed_count".to_string(),
            JsonVal::UInt(self.check_failed_count as u64),
        );
        m.insert(
            "damped_dispute_weight".to_string(),
            JsonVal::Num(round6(self.damped_dispute_weight)),
        );
        m.insert(
            "damped_endorsement_weight".to_string(),
            JsonVal::Num(round6(self.damped_endorsement_weight)),
        );
        m.insert(
            "directly_disputed_or_refuted".to_string(),
            JsonVal::Bool(self.directly_disputed_or_refuted),
        );
        m.insert(
            "dispute_count".to_string(),
            JsonVal::UInt(self.dispute_count as u64),
        );
        m.insert(
            "disputed_or_refuted".to_string(),
            JsonVal::Bool(self.disputed_or_refuted),
        );
        m.insert(
            "distinct_dispute_orgs".to_string(),
            JsonVal::UInt(self.distinct_dispute_orgs as u64),
        );
        m.insert(
            "distinct_endorsement_orgs".to_string(),
            JsonVal::UInt(self.distinct_endorsement_orgs as u64),
        );
        m.insert(
            "effective_tier".to_string(),
            match self.effective_tier {
                Some(t) => JsonVal::UInt(t.as_u8() as u64),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "effective_tier_label".to_string(),
            match self.effective_tier {
                Some(t) => JsonVal::Str(t.as_str().to_string()),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "endorsement_count".to_string(),
            JsonVal::UInt(self.endorsement_count as u64),
        );
        m.insert(
            "evaluated_context_sha256".to_string(),
            match &self.evaluated_context_sha256 {
                Some(ctx) => JsonVal::Str(hex_encode_32(ctx)),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "formal_pass_count".to_string(),
            JsonVal::UInt(self.formal_pass_count as u64),
        );
        m.insert(
            "occ_id".to_string(),
            match self.occ_id {
                Some(id) => JsonVal::UInt(id),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "paper_id".to_string(),
            match &self.paper_id {
                Some(p) => JsonVal::Str(p.clone()),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "peer_review_count".to_string(),
            JsonVal::UInt(self.peer_review_count as u64),
        );
        m.insert(
            "peer_review_score".to_string(),
            JsonVal::Num(round6(self.peer_review_score)),
        );
        m.insert(
            "proof_eligible".to_string(),
            JsonVal::Bool(self.proof_eligible),
        );
        m.insert(
            "refuted_count".to_string(),
            JsonVal::UInt(self.refuted_count as u64),
        );
        m.insert(
            "reproduced_count".to_string(),
            JsonVal::UInt(self.reproduced_count as u64),
        );
        m.insert("scope".to_string(), JsonVal::Str(self.scope.clone()));
        m.insert(
            "stale_context".to_string(),
            JsonVal::Bool(self.stale_context),
        );
        m.insert(
            "stale_dependencies".to_string(),
            JsonVal::Arr(
                self.stale_dependencies
                    .iter()
                    .map(|&d| JsonVal::UInt(d))
                    .collect(),
            ),
        );
        m.insert(
            "stale_event_count".to_string(),
            JsonVal::UInt(self.stale_event_count as u64),
        );
        m.insert(
            "tainted_by_dependencies".to_string(),
            JsonVal::Arr(
                self.tainted_by_dependencies
                    .iter()
                    .map(|&d| JsonVal::UInt(d))
                    .collect(),
            ),
        );
        m.insert("tier1_score".to_string(), JsonVal::Num(round6(self.tier1_score)));
        m.insert("tier2_score".to_string(), JsonVal::Num(round6(self.tier2_score)));
        m.insert("tier3_score".to_string(), JsonVal::Num(round6(self.tier3_score)));
        m.insert(
            "upvote_count".to_string(),
            JsonVal::UInt(self.upvote_count as u64),
        );
        JsonVal::Obj(m)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackedVoteSide {
    Endorse,
    Dispute,
}

#[inline]
fn round6(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 {
        0.0
    } else {
        let r = (v * 1_000_000.0).round() / 1_000_000.0;
        if r == 0.0 {
            0.0
        } else {
            r
        }
    }
}

/// Evaluate a single OpenReview `PeerReviewBaseline` into a bounded normalized score.
fn score_single_peer_review(rating: f64, confidence: f64, decision: &str) -> f64 {
    let conf_factor = (confidence.clamp(1.0, 5.0)) / 5.0;
    let rating_norm = ((rating - 5.0) / 5.0) * conf_factor;
    let dec_lower = decision.to_ascii_lowercase();
    let decision_bonus = if dec_lower.contains("reject") || dec_lower.contains("withdrawn") {
        -0.5
    } else if dec_lower.contains("accept")
        || dec_lower.contains("oral")
        || dec_lower.contains("spotlight")
        || dec_lower.contains("poster")
    {
        0.5
    } else {
        0.0
    };
    rating_norm + decision_bonus
}

/// Evaluate a single claim occurrence without external dependency edges.
pub fn evaluate_trust_summary(
    ledger: &TrustLedger,
    occ_id: OccId,
    scope: Option<&str>,
    current_context_sha256: Option<&[u8; 32]>,
) -> TrustSummary {
    evaluate_claim_with_deps(
        ledger,
        occ_id,
        scope,
        current_context_sha256,
        &(),
        None,
        None,
    )
}

/// Evaluate a claim occurrence with full transitive dependency demotion,
/// optional per-claim current context map, and optional enclosing `paper_id`.
pub fn evaluate_claim_with_deps<D: PremiseDependencies + ?Sized>(
    ledger: &TrustLedger,
    occ_id: OccId,
    scope: Option<&str>,
    current_context_sha256: Option<&[u8; 32]>,
    deps: &D,
    context_map: Option<&BTreeMap<OccId, [u8; 32]>>,
    paper_id: Option<&str>,
) -> TrustSummary {
    let resolved_ctx = current_context_sha256
        .copied()
        .or_else(|| context_map.and_then(|m| m.get(&occ_id).copied()));
    let mut base = evaluate_direct_claim(ledger, occ_id, scope, resolved_ctx.as_ref(), paper_id);

    // Traverse transitive upstream premise closure with cycle protection.
    let mut visited: BTreeSet<OccId> = BTreeSet::new();
    visited.insert(occ_id);
    let mut queue: VecDeque<OccId> = VecDeque::new();
    for &p in deps.premises_of(occ_id) {
        if visited.insert(p) {
            queue.push_back(p);
        }
    }

    let mut tainted_by = BTreeSet::new();
    let mut stale_deps = BTreeSet::new();
    while let Some(prem_id) = queue.pop_front() {
        let prem_ctx = context_map.and_then(|m| m.get(&prem_id));
        let prem_direct = evaluate_direct_claim(ledger, prem_id, None, prem_ctx, paper_id);
        if prem_direct.directly_disputed_or_refuted {
            tainted_by.insert(prem_id);
        }
        if prem_direct.stale_context {
            stale_deps.insert(prem_id);
        }
        for &up in deps.premises_of(prem_id) {
            if visited.insert(up) {
                queue.push_back(up);
            }
        }
    }

    if !tainted_by.is_empty() || !stale_deps.is_empty() {
        base.tainted_by_dependencies = tainted_by.into_iter().collect();
        base.stale_dependencies = stale_deps.into_iter().collect();
        if !base.tainted_by_dependencies.is_empty() {
            base.disputed_or_refuted = true;
        }
        base.proof_eligible = false;
        if base.disputed_or_refuted || !base.stale_dependencies.is_empty() {
            base.effective_tier = None;
        }
    }

    base
}

/// Batch-evaluate multiple claims in a paper or corpus under a shared dependency graph.
pub fn evaluate_batch_with_deps<D: PremiseDependencies + ?Sized>(
    ledger: &TrustLedger,
    occ_ids: &[OccId],
    scope: Option<&str>,
    context_map: Option<&BTreeMap<OccId, [u8; 32]>>,
    deps: &D,
    paper_id: Option<&str>,
) -> BTreeMap<OccId, TrustSummary> {
    let mut out = BTreeMap::new();
    for &occ_id in occ_ids {
        let summary = evaluate_claim_with_deps(
            ledger,
            occ_id,
            scope,
            context_map.and_then(|m| m.get(&occ_id)),
            deps,
            context_map,
            paper_id,
        );
        out.insert(occ_id, summary);
    }
    out
}

/// Evaluate direct (non-transitive) 3-tier trust state for a single `occ_id`.
fn evaluate_direct_claim(
    ledger: &TrustLedger,
    occ_id: OccId,
    scope_filter: Option<&str>,
    explicit_context_sha256: Option<&[u8; 32]>,
    paper_id: Option<&str>,
) -> TrustSummary {
    let norm_scope_filter = scope_filter
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "*");

    let mut matched_scope: Option<String> = norm_scope_filter.map(str::to_string);
    let mut latest_observed_ctx: Option<[u8; 32]> = None;

    for rec in ledger.records() {
        if let TrustTarget::ClaimOccurrences {
            occ_ids,
            scope,
            context_sha256,
        } = &rec.target
        {
            if let Some(req_scope) = norm_scope_filter {
                if scope != req_scope {
                    continue;
                }
            }
            if occ_ids.binary_search(&occ_id).is_ok() {
                if matched_scope.is_none() {
                    matched_scope = Some(scope.clone());
                }
                latest_observed_ctx = Some(*context_sha256);
            }
        }
    }

    let eval_ctx: Option<[u8; 32]> = explicit_context_sha256.copied().or(latest_observed_ctx);

    // Per-(principal, plan_sha256) latest Tier-1 receipt.
    let mut receipts_by_plan: BTreeMap<(String, [u8; 32]), DeterministicReceiptKind> =
        BTreeMap::new();
    // Per-principal latest OpenReview PeerReviewBaseline.
    let mut peer_reviews_by_principal: BTreeMap<String, f64> = BTreeMap::new();
    // Per-principal latest Tier-2 backed vote (endorsement vs dispute).
    let mut backed_votes_by_principal: BTreeMap<String, (ActorIdentity, BackedVoteSide)> =
        BTreeMap::new();
    // Idempotent per-principal Tier-3 upvotes (strictly isolated!).
    let mut upvote_principals: BTreeSet<String> = BTreeSet::new();

    let mut stale_event_count = 0usize;
    let mut has_stale_tier1 = false;
    let mut has_stale_tier2 = false;
    let mut has_active_tier1 = false;
    let mut has_active_tier2 = false;

    for rec in ledger.records() {
        let principal = rec.actor.canonical_principal_key();
        match &rec.target {
            TrustTarget::ClaimOccurrences {
                occ_ids,
                scope,
                context_sha256,
            } => {
                if let Some(req_scope) = norm_scope_filter {
                    if scope != req_scope {
                        continue;
                    }
                }
                if occ_ids.binary_search(&occ_id).is_err() {
                    continue;
                }
                if Some(*context_sha256) != eval_ctx {
                    stale_event_count += 1;
                    match &rec.kind {
                        TrustEventKind::DeterministicReceipt { .. } => has_stale_tier1 = true,
                        TrustEventKind::BackedEndorsement { .. }
                        | TrustEventKind::BackedDispute { .. }
                        | TrustEventKind::PeerReviewBaseline { .. } => has_stale_tier2 = true,
                        TrustEventKind::LightweightUpvote => {}
                    }
                    continue;
                }

                match &rec.kind {
                    TrustEventKind::DeterministicReceipt {
                        kind, plan_sha256, ..
                    } => {
                        has_active_tier1 = true;
                        receipts_by_plan.insert((principal, *plan_sha256), *kind);
                    }
                    TrustEventKind::PeerReviewBaseline {
                        rating,
                        confidence,
                        decision,
                        ..
                    } => {
                        has_active_tier2 = true;
                        peer_reviews_by_principal.insert(
                            principal,
                            score_single_peer_review(*rating, *confidence, decision),
                        );
                    }
                    TrustEventKind::BackedEndorsement { .. } => {
                        has_active_tier2 = true;
                        backed_votes_by_principal
                            .insert(principal, (rec.actor.clone(), BackedVoteSide::Endorse));
                    }
                    TrustEventKind::BackedDispute { .. } => {
                        has_active_tier2 = true;
                        backed_votes_by_principal
                            .insert(principal, (rec.actor.clone(), BackedVoteSide::Dispute));
                    }
                    TrustEventKind::LightweightUpvote => {
                        upvote_principals.insert(principal);
                    }
                }
            }
            TrustTarget::PaperId(pid) => {
                let Some(expected_pid) = paper_id else {
                    continue;
                };
                if pid != expected_pid {
                    continue;
                }
                match &rec.kind {
                    TrustEventKind::PeerReviewBaseline {
                        rating,
                        confidence,
                        decision,
                        ..
                    } => {
                        peer_reviews_by_principal.insert(
                            principal,
                            score_single_peer_review(*rating, *confidence, decision),
                        );
                    }
                    TrustEventKind::BackedEndorsement { .. } => {
                        // Paper-level endorsement applies only if principal hasn't voted specifically
                        // or updates their vote in epoch order.
                        backed_votes_by_principal
                            .entry(principal)
                            .or_insert_with(|| (rec.actor.clone(), BackedVoteSide::Endorse));
                    }
                    TrustEventKind::LightweightUpvote => {
                        upvote_principals.insert(principal);
                    }
                    // Paper-level receipts or disputes without claim binding do not override claim proof receipts.
                    TrustEventKind::DeterministicReceipt { .. }
                    | TrustEventKind::BackedDispute { .. } => {}
                }
            }
        }
    }

    // --- Tier 1 computation ---
    let mut formal_pass_count = 0usize;
    let mut reproduced_count = 0usize;
    let mut refuted_count = 0usize;
    let mut check_failed_count = 0usize;
    for kind in receipts_by_plan.values() {
        match kind {
            DeterministicReceiptKind::FormalPass => formal_pass_count += 1,
            DeterministicReceiptKind::Reproduced => reproduced_count += 1,
            DeterministicReceiptKind::Refuted => refuted_count += 1,
            DeterministicReceiptKind::CheckFailed => check_failed_count += 1,
        }
    }
    let tier1_score = TIER1_FORMAL_PASS_WEIGHT * (formal_pass_count as f64)
        + TIER1_REPRODUCED_WEIGHT * (reproduced_count as f64)
        - TIER1_REFUTED_PENALTY * (refuted_count as f64);

    // --- Tier 2 computation (OpenReview baseline + per-org sqrt(count) damping) ---
    let peer_review_count = peer_reviews_by_principal.len();
    let peer_review_score = if peer_review_count == 0 {
        0.0
    } else {
        peer_reviews_by_principal.values().sum::<f64>() / (peer_review_count as f64)
    };

    let mut endorse_orgs: BTreeMap<String, usize> = BTreeMap::new();
    let mut dispute_orgs: BTreeMap<String, usize> = BTreeMap::new();
    let mut endorsement_count = 0usize;
    let mut dispute_count = 0usize;

    for (actor, side) in backed_votes_by_principal.values() {
        let org_key = actor.canonical_org_bucket();
        match side {
            BackedVoteSide::Endorse => {
                endorsement_count += 1;
                *endorse_orgs.entry(org_key).or_insert(0) += 1;
            }
            BackedVoteSide::Dispute => {
                dispute_count += 1;
                *dispute_orgs.entry(org_key).or_insert(0) += 1;
            }
        }
    }

    let damped_endorsement_weight: f64 = endorse_orgs
        .values()
        .map(|&cnt| (cnt as f64).sqrt())
        .sum();
    let damped_dispute_weight: f64 = dispute_orgs
        .values()
        .map(|&cnt| (cnt as f64).sqrt())
        .sum();
    let tier2_score = peer_review_score + damped_endorsement_weight - damped_dispute_weight;

    // --- Tier 3 computation (strictly isolated!) ---
    let upvote_count = upvote_principals.len();
    let tier3_score = (upvote_count as f64).ln_1p();

    // --- Stale & Refutation / Dispute status ---
    let stale_context = (has_stale_tier1 && !has_active_tier1)
        || (has_stale_tier2 && !has_active_tier1 && !has_active_tier2);
    let directly_disputed_or_refuted = refuted_count > 0 || dispute_count > 0;
    let disputed_or_refuted = directly_disputed_or_refuted;

    let has_positive_tier1 = (formal_pass_count > 0 || reproduced_count > 0) && tier1_score > 0.0;
    let proof_eligible = has_positive_tier1 && !stale_context && !disputed_or_refuted;

    let effective_tier = if disputed_or_refuted || stale_context {
        None
    } else if proof_eligible {
        Some(GeniusTrustTier::DeterministicProof)
    } else if tier2_score > 0.0 {
        Some(GeniusTrustTier::BackedTrust)
    } else if upvote_count > 0 {
        Some(GeniusTrustTier::CommunityHype)
    } else {
        None
    };

    TrustSummary {
        occ_id: Some(occ_id),
        paper_id: paper_id.map(str::to_string),
        scope: matched_scope.unwrap_or_else(|| DEFAULT_CLAIM_SCOPE.to_string()),
        evaluated_context_sha256: eval_ctx,
        formal_pass_count,
        reproduced_count,
        refuted_count,
        check_failed_count,
        tier1_score,
        peer_review_count,
        peer_review_score,
        endorsement_count,
        dispute_count,
        distinct_endorsement_orgs: endorse_orgs.len(),
        distinct_dispute_orgs: dispute_orgs.len(),
        damped_endorsement_weight,
        damped_dispute_weight,
        tier2_score,
        upvote_count,
        tier3_score,
        stale_context,
        stale_event_count,
        stale_dependencies: Vec::new(),
        directly_disputed_or_refuted,
        tainted_by_dependencies: Vec::new(),
        disputed_or_refuted,
        proof_eligible,
        effective_tier,
    }
}
