//! Issue #21: Hosted Rate Limiting, Tamper-Evident Audit Log, Admin Receipts, and
//! Paper / Claim Trust & Shields.io Badge Aggregation (`src/hosted/api.rs`).

use crate::hosted::auth::ct_eq_32;
use crate::hosted::votes::{
    parse_nonzero_sha256, VotePayload, VoteStore, VoteTarget, VoteValidationError,
};
use crate::serve::bproof::{hash256, hex_encode_32, Hasher256};
use crate::serve::JsonVal;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Token-Bucket Rate Limiter
// ---------------------------------------------------------------------------

/// Configuration for per-principal / per-IP token-bucket rate limiting.
#[derive(Clone, Copy, Debug)]
pub struct RateLimitConfig {
    /// Maximum burst capacity in tokens (`>= 1`).
    pub capacity: u32,
    /// Continuous token replenishment rate per second (`>= 0.0`).
    pub refill_per_sec: f64,
    /// Upper bound on tracked keys before evicting the stalest bucket.
    pub max_buckets: usize,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            capacity: 60,
            refill_per_sec: 10.0,
            max_buckets: 65_536,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BucketEntry {
    tokens: f64,
    last_touch_secs: f64,
}

/// Outcome of a rate-limiter check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateLimitDecision {
    Allowed { remaining_tokens: f64 },
    Limited { retry_after_secs: u64 },
}

struct LimiterInner {
    buckets: BTreeMap<String, BucketEntry>,
    manual_offset_secs: f64,
}

/// Thread-safe token-bucket rate limiter keyed by authenticated principal or client IP.
pub struct TokenBucketRateLimiter {
    cfg: RateLimitConfig,
    epoch_instant: Instant,
    inner: Mutex<LimiterInner>,
}

impl TokenBucketRateLimiter {
    pub fn new(mut cfg: RateLimitConfig) -> Self {
        if cfg.capacity == 0 {
            cfg.capacity = 1;
        }
        if !cfg.refill_per_sec.is_finite() || cfg.refill_per_sec < 0.0 {
            cfg.refill_per_sec = 0.0;
        }
        if cfg.max_buckets == 0 {
            cfg.max_buckets = 1024;
        }
        Self {
            cfg,
            epoch_instant: Instant::now(),
            inner: Mutex::new(LimiterInner {
                buckets: BTreeMap::new(),
                manual_offset_secs: 0.0,
            }),
        }
    }

    pub fn config(&self) -> RateLimitConfig {
        self.cfg
    }

    /// Advance the limiter's virtual clock by `delta_secs` (for deterministic testing).
    pub fn advance_clock(&self, delta_secs: f64) {
        if delta_secs > 0.0 && delta_secs.is_finite() {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.manual_offset_secs += delta_secs;
        }
    }

    /// Attempt to consume `cost` tokens (typically `1.0`) from `key`'s bucket.
    pub fn check_and_consume(&self, key: &str, cost: f64) -> RateLimitDecision {
        let effective_cost = if cost.is_finite() && cost > 0.0 {
            cost
        } else {
            1.0
        };
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now_secs = self.epoch_instant.elapsed().as_secs_f64() + guard.manual_offset_secs;
        let cap = self.cfg.capacity as f64;

        if !guard.buckets.contains_key(key) && guard.buckets.len() >= self.cfg.max_buckets {
            if let Some(stalest_key) = guard
                .buckets
                .iter()
                .min_by(|a, b| a.1.last_touch_secs.total_cmp(&b.1.last_touch_secs))
                .map(|(k, _)| k.clone())
            {
                guard.buckets.remove(&stalest_key);
            }
        }

        let entry = guard
            .buckets
            .entry(key.to_string())
            .or_insert(BucketEntry {
                tokens: cap,
                last_touch_secs: now_secs,
            });

        let elapsed = (now_secs - entry.last_touch_secs).max(0.0);
        entry.tokens = (entry.tokens + elapsed * self.cfg.refill_per_sec).min(cap);
        entry.last_touch_secs = now_secs;

        if entry.tokens + 1e-12 >= effective_cost {
            entry.tokens = (entry.tokens - effective_cost).max(0.0);
            RateLimitDecision::Allowed {
                remaining_tokens: entry.tokens,
            }
        } else {
            let deficit = (effective_cost - entry.tokens).max(0.0);
            let retry_after_secs = if self.cfg.refill_per_sec > 0.0 {
                (deficit / self.cfg.refill_per_sec).ceil().max(1.0) as u64
            } else {
                60
            };
            RateLimitDecision::Limited { retry_after_secs }
        }
    }
}

// ---------------------------------------------------------------------------
// Tamper-Evident SHA-256 Hash-Chained Audit Log
// ---------------------------------------------------------------------------

const AUDIT_ENTRY_DOMAIN: &[u8] = b"BABELEA-GENIUS-AUDIT-ENTRY-V1\0";

/// Single immutable entry in the hosted tamper-evident SHA-256 hash chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditEntry {
    pub epoch: u64,
    pub prev_sha256: [u8; 32],
    pub timestamp: u64,
    pub actor: String,
    pub action: String,
    pub target: String,
    pub payload_sha256: [u8; 32],
    pub entry_sha256: [u8; 32],
}

impl AuditEntry {
    /// Deterministically compute the domain-separated SHA-256 digest of an audit entry.
    pub fn compute_sha256(
        epoch: u64,
        prev_sha256: &[u8; 32],
        timestamp: u64,
        actor: &str,
        action: &str,
        target: &str,
        payload_sha256: &[u8; 32],
    ) -> [u8; 32] {
        let mut h = Hasher256::new();
        h.update(AUDIT_ENTRY_DOMAIN);
        h.update(&epoch.to_le_bytes());
        h.update(prev_sha256);
        h.update(&timestamp.to_le_bytes());
        update_len_prefixed(&mut h, actor.as_bytes());
        update_len_prefixed(&mut h, action.as_bytes());
        update_len_prefixed(&mut h, target.as_bytes());
        h.update(payload_sha256);
        h.finalize()
    }

    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert("epoch".to_string(), JsonVal::UInt(self.epoch));
        map.insert(
            "prev_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.prev_sha256)),
        );
        map.insert("timestamp".to_string(), JsonVal::UInt(self.timestamp));
        map.insert("actor".to_string(), JsonVal::Str(self.actor.clone()));
        map.insert("action".to_string(), JsonVal::Str(self.action.clone()));
        map.insert("target".to_string(), JsonVal::Str(self.target.clone()));
        map.insert(
            "payload_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.payload_sha256)),
        );
        map.insert(
            "entry_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.entry_sha256)),
        );
        JsonVal::Obj(map)
    }
}

#[inline]
fn update_len_prefixed(h: &mut Hasher256, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Verification summary returned by [`verify_audit_chain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditVerifyReport {
    pub verified_entries: usize,
    pub latest_epoch: u64,
    pub head_sha256: [u8; 32],
}

/// Integrity violation detected when verifying an audit chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditChainError {
    NonSequentialEpoch {
        index: usize,
        expected_epoch: u64,
        actual_epoch: u64,
    },
    PrevHashMismatch {
        epoch: u64,
        expected_prev_hex: String,
        actual_prev_hex: String,
    },
    EntryHashTampered {
        epoch: u64,
        expected_hex: String,
        actual_hex: String,
    },
    HeadDigestMismatch {
        computed_hex: String,
        recorded_hex: String,
    },
}

impl fmt::Display for AuditChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuditChainError::NonSequentialEpoch {
                index,
                expected_epoch,
                actual_epoch,
            } => write!(
                f,
                "audit chain non-sequential epoch at index {index}: expected {expected_epoch}, got {actual_epoch}"
            ),
            AuditChainError::PrevHashMismatch {
                epoch,
                expected_prev_hex,
                actual_prev_hex,
            } => write!(
                f,
                "audit chain prev_sha256 mismatch at epoch {epoch}: expected {expected_prev_hex}, got {actual_prev_hex}"
            ),
            AuditChainError::EntryHashTampered {
                epoch,
                expected_hex,
                actual_hex,
            } => write!(
                f,
                "audit chain entry_sha256 tampered at epoch {epoch}: expected {expected_hex}, got {actual_hex}"
            ),
            AuditChainError::HeadDigestMismatch {
                computed_hex,
                recorded_hex,
            } => write!(
                f,
                "audit chain head digest mismatch: computed {computed_hex}, recorded {recorded_hex}"
            ),
        }
    }
}

impl std::error::Error for AuditChainError {}

/// Verify a sequence of [`AuditEntry`] records from genesis `[0u8; 32]`.
pub fn verify_audit_chain(entries: &[AuditEntry]) -> Result<AuditVerifyReport, AuditChainError> {
    let mut expected_prev = [0u8; 32];
    let mut latest_epoch = 0u64;
    for (idx, entry) in entries.iter().enumerate() {
        let expected_epoch = (idx as u64) + 1;
        if entry.epoch != expected_epoch {
            return Err(AuditChainError::NonSequentialEpoch {
                index: idx,
                expected_epoch,
                actual_epoch: entry.epoch,
            });
        }
        if !ct_eq_32(&entry.prev_sha256, &expected_prev) {
            return Err(AuditChainError::PrevHashMismatch {
                epoch: entry.epoch,
                expected_prev_hex: hex_encode_32(&expected_prev),
                actual_prev_hex: hex_encode_32(&entry.prev_sha256),
            });
        }
        let recomputed = AuditEntry::compute_sha256(
            entry.epoch,
            &entry.prev_sha256,
            entry.timestamp,
            &entry.actor,
            &entry.action,
            &entry.target,
            &entry.payload_sha256,
        );
        if !ct_eq_32(&recomputed, &entry.entry_sha256) {
            return Err(AuditChainError::EntryHashTampered {
                epoch: entry.epoch,
                expected_hex: hex_encode_32(&recomputed),
                actual_hex: hex_encode_32(&entry.entry_sha256),
            });
        }
        expected_prev = entry.entry_sha256;
        latest_epoch = entry.epoch;
    }

    Ok(AuditVerifyReport {
        verified_entries: entries.len(),
        latest_epoch,
        head_sha256: expected_prev,
    })
}

/// Append-only SHA-256 hash-chained audit ledger for all hosted state mutations.
#[derive(Clone, Debug, Default)]
pub struct AuditLog {
    entries: Vec<AuditEntry>,
    head_sha256: [u8; 32],
}

impl AuditLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn epoch(&self) -> u64 {
        self.entries.len() as u64
    }

    pub fn head_sha256(&self) -> [u8; 32] {
        self.head_sha256
    }

    pub fn entries(&self) -> &[AuditEntry] {
        &self.entries
    }

    pub fn append(
        &mut self,
        timestamp: u64,
        actor: impl Into<String>,
        action: impl Into<String>,
        target: impl Into<String>,
        payload_sha256: [u8; 32],
    ) -> AuditEntry {
        let epoch = (self.entries.len() as u64) + 1;
        let prev_sha256 = self.head_sha256;
        let actor = actor.into();
        let action = action.into();
        let target = target.into();
        let entry_sha256 = AuditEntry::compute_sha256(
            epoch,
            &prev_sha256,
            timestamp,
            &actor,
            &action,
            &target,
            &payload_sha256,
        );
        let entry = AuditEntry {
            epoch,
            prev_sha256,
            timestamp,
            actor,
            action,
            target,
            payload_sha256,
            entry_sha256,
        };
        self.head_sha256 = entry_sha256;
        self.entries.push(entry.clone());
        entry
    }

    pub fn verify_audit_chain(&self) -> Result<AuditVerifyReport, AuditChainError> {
        let rep = verify_audit_chain(&self.entries)?;
        if !ct_eq_32(&rep.head_sha256, &self.head_sha256) {
            return Err(AuditChainError::HeadDigestMismatch {
                computed_hex: hex_encode_32(&rep.head_sha256),
                recorded_hex: hex_encode_32(&self.head_sha256),
            });
        }
        Ok(rep)
    }
}

// ---------------------------------------------------------------------------
// Tier-1 Verification Receipts, OpenReview Peer Baseline, and Trust Badges
// ---------------------------------------------------------------------------

/// OpenReview / peer-review venue baseline associated with a paper.
#[derive(Clone, Debug, PartialEq)]
pub struct PeerReviewBaseline {
    pub venue: String,
    pub decision: String,
    pub mean_rating: f64,
    pub review_count: u32,
    pub forum_id: Option<String>,
}

impl PeerReviewBaseline {
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert("venue".to_string(), JsonVal::Str(self.venue.clone()));
        map.insert("decision".to_string(), JsonVal::Str(self.decision.clone()));
        map.insert(
            "mean_rating".to_string(),
            JsonVal::Num((self.mean_rating * 100.0).round() / 100.0),
        );
        map.insert(
            "review_count".to_string(),
            JsonVal::UInt(self.review_count as u64),
        );
        map.insert(
            "forum_id".to_string(),
            match &self.forum_id {
                Some(f) => JsonVal::Str(f.clone()),
                None => JsonVal::Null,
            },
        );
        JsonVal::Obj(map)
    }
}

/// Tier-1 machine-verified receipt (formal kernel proof or deterministic CI reproduction).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tier1ReceiptKind {
    FormalProof {
        verifier: String,
        axiom_clean: bool,
    },
    Reproduction {
        runner_ref: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tier1Receipt {
    pub target: VoteTarget,
    pub artifact_sha256: [u8; 32],
    pub kind: Tier1ReceiptKind,
    pub recorded_at_unix: u64,
}

impl Tier1Receipt {
    pub fn is_clean_formal(&self) -> bool {
        matches!(
            self.kind,
            Tier1ReceiptKind::FormalProof {
                axiom_clean: true,
                ..
            }
        )
    }

    pub fn is_reproduction(&self) -> bool {
        matches!(self.kind, Tier1ReceiptKind::Reproduction { .. })
    }

    pub fn digest_sha256(&self) -> [u8; 32] {
        let mut h = Hasher256::new();
        h.update(b"BABELEA-GENIUS-T1-RECEIPT-V1\0");
        h.update(self.target.canonical_key().as_bytes());
        h.update(b"\0");
        h.update(&self.artifact_sha256);
        match &self.kind {
            Tier1ReceiptKind::FormalProof {
                verifier,
                axiom_clean,
            } => {
                h.update(b"formal\0");
                h.update(verifier.as_bytes());
                h.update(&[u8::from(*axiom_clean)]);
            }
            Tier1ReceiptKind::Reproduction { runner_ref } => {
                h.update(b"repro\0");
                h.update(runner_ref.as_bytes());
            }
        }
        h.finalize()
    }
}

/// Admin mutation submitted to `POST /v1/admin/receipts`.
#[derive(Clone, Debug)]
pub enum AdminReceiptSubmission {
    Tier1 {
        target: VoteTarget,
        artifact_sha256: [u8; 32],
        kind: Tier1ReceiptKind,
    },
    PeerBaseline {
        paper_id: String,
        baseline: PeerReviewBaseline,
    },
}

impl AdminReceiptSubmission {
    pub fn audit_action(&self) -> &'static str {
        match self {
            AdminReceiptSubmission::Tier1 {
                kind: Tier1ReceiptKind::FormalProof { .. },
                ..
            } => "admin.receipt.formal_proof",
            AdminReceiptSubmission::Tier1 {
                kind: Tier1ReceiptKind::Reproduction { .. },
                ..
            } => "admin.receipt.reproduction",
            AdminReceiptSubmission::PeerBaseline { .. } => "admin.receipt.peer_baseline",
        }
    }

    pub fn canonical_target(&self) -> String {
        match self {
            AdminReceiptSubmission::Tier1 { target, .. } => target.canonical_key(),
            AdminReceiptSubmission::PeerBaseline { paper_id, .. } => format!("paper:{paper_id}"),
        }
    }

    pub fn payload_sha256(&self) -> [u8; 32] {
        match self {
            AdminReceiptSubmission::Tier1 {
                target,
                artifact_sha256,
                kind,
            } => Tier1Receipt {
                target: target.clone(),
                artifact_sha256: *artifact_sha256,
                kind: kind.clone(),
                recorded_at_unix: 0,
            }
            .digest_sha256(),
            AdminReceiptSubmission::PeerBaseline { paper_id, baseline } => {
                let canonical = format!("{paper_id}:{}", baseline.to_json().to_json_string());
                hash256(canonical.as_bytes())
            }
        }
    }

    pub fn from_json(body: &JsonVal) -> Result<Self, VoteValidationError> {
        let kind_raw = body
            .get("kind")
            .or_else(|| body.get("receipt_type"))
            .and_then(JsonVal::as_str)
            .ok_or(VoteValidationError::MissingField(
                "missing receipt 'kind' (expected formal_proof, reproduction, or peer_review)",
            ))?
            .trim();

        if kind_raw.eq_ignore_ascii_case("peer_review")
            || kind_raw.eq_ignore_ascii_case("PeerReview")
            || kind_raw.eq_ignore_ascii_case("openreview")
            || kind_raw.eq_ignore_ascii_case("peer_baseline")
        {
            let target = VoteTarget::from_json(body)?;
            let venue = body
                .get("venue")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or(VoteValidationError::MissingField(
                    "peer_review receipt requires non-empty 'venue'",
                ))?
                .to_string();
            let decision = body
                .get("decision")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or(VoteValidationError::MissingField(
                    "peer_review receipt requires non-empty 'decision'",
                ))?
                .to_string();
            let mean_rating = body
                .get("mean_rating")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.0);
            if !(0.0..=10.0).contains(&mean_rating) {
                return Err(VoteValidationError::InvalidTarget(
                    "'mean_rating' must be within 0.0..=10.0".to_string(),
                ));
            }
            let review_count = body
                .get("review_count")
                .and_then(JsonVal::as_u64)
                .unwrap_or(0)
                .min(u32::MAX as u64) as u32;
            let forum_id = body
                .get("forum_id")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            return Ok(AdminReceiptSubmission::PeerBaseline {
                paper_id: target.paper_id,
                baseline: PeerReviewBaseline {
                    venue,
                    decision,
                    mean_rating,
                    review_count,
                    forum_id,
                },
            });
        }

        let target = VoteTarget::from_json(body)?;
        let artifact_hex = body
            .get("artifact_sha256")
            .or_else(|| body.get("proof_sha256"))
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(VoteValidationError::MissingField(
                "Tier-1 receipt requires non-zero 64-hex 'artifact_sha256'",
            ))?;
        let artifact_sha256 = parse_nonzero_sha256(artifact_hex)?;

        if kind_raw.eq_ignore_ascii_case("formal_proof")
            || kind_raw.eq_ignore_ascii_case("FormalProof")
            || kind_raw.eq_ignore_ascii_case("formal")
        {
            let verifier = body
                .get("verifier")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("lean4-kernel")
                .to_string();
            let axiom_clean = match body.get("axiom_clean") {
                None | Some(JsonVal::Null) => true,
                Some(v) => v.as_bool().ok_or_else(|| {
                    VoteValidationError::InvalidTarget("'axiom_clean' must be boolean".to_string())
                })?,
            };
            Ok(AdminReceiptSubmission::Tier1 {
                target,
                artifact_sha256,
                kind: Tier1ReceiptKind::FormalProof {
                    verifier,
                    axiom_clean,
                },
            })
        } else if kind_raw.eq_ignore_ascii_case("reproduction")
            || kind_raw.eq_ignore_ascii_case("Reproduction")
            || kind_raw.eq_ignore_ascii_case("repro")
        {
            let runner_ref = body
                .get("runner_ref")
                .or_else(|| body.get("repo_or_log_ref"))
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or(VoteValidationError::MissingField(
                    "reproduction receipt requires non-empty 'runner_ref'",
                ))?
                .to_string();
            Ok(AdminReceiptSubmission::Tier1 {
                target,
                artifact_sha256,
                kind: Tier1ReceiptKind::Reproduction { runner_ref },
            })
        } else {
            Err(VoteValidationError::UnknownVoteKind(format!(
                "unsupported receipt kind '{kind_raw}'"
            )))
        }
    }
}

/// Shields.io Endpoint Badge payload (`GET /v1/claims/<occ_id>/badge`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShieldsBadge {
    pub schema_version: u8,
    pub label: String,
    pub message: String,
    pub color: String,
}

impl ShieldsBadge {
    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert(
            "schemaVersion".to_string(),
            JsonVal::UInt(self.schema_version as u64),
        );
        map.insert("label".to_string(), JsonVal::Str(self.label.clone()));
        map.insert("message".to_string(), JsonVal::Str(self.message.clone()));
        map.insert("color".to_string(), JsonVal::Str(self.color.clone()));
        JsonVal::Obj(map)
    }
}

/// In-memory registry of Tier-1 machine-verified receipts and OpenReview peer baselines.
#[derive(Clone, Debug, Default)]
pub struct TrustRegistry {
    peer_baselines: BTreeMap<String, PeerReviewBaseline>,
    receipts_by_paper: BTreeMap<String, Vec<Tier1Receipt>>,
    receipts_by_occ: BTreeMap<String, Vec<Tier1Receipt>>,
}

impl TrustRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_peer_baseline(&mut self, paper_id: impl Into<String>, baseline: PeerReviewBaseline) {
        self.peer_baselines.insert(paper_id.into(), baseline);
    }

    /// Record a Tier-1 receipt idempotently (deduplicated by `(target, artifact_sha256)`).
    pub fn record_tier1_receipt(&mut self, receipt: Tier1Receipt) -> bool {
        let paper_list = self
            .receipts_by_paper
            .entry(receipt.target.paper_id.clone())
            .or_default();
        if let Some(existing) = paper_list.iter_mut().find(|r| {
            r.target == receipt.target && r.artifact_sha256 == receipt.artifact_sha256
        }) {
            *existing = receipt.clone();
            if let Some(occ) = &receipt.target.occ_id {
                let occ_list = self.receipts_by_occ.entry(occ.clone()).or_default();
                if let Some(occ_ex) = occ_list.iter_mut().find(|r| {
                    r.target == receipt.target && r.artifact_sha256 == receipt.artifact_sha256
                }) {
                    *occ_ex = receipt;
                }
            }
            return false;
        }
        if let Some(occ) = &receipt.target.occ_id {
            self.receipts_by_occ
                .entry(occ.clone())
                .or_default()
                .push(receipt.clone());
        }
        paper_list.push(receipt);
        true
    }

    pub fn apply_admin_submission(
        &mut self,
        submission: AdminReceiptSubmission,
        now_unix: u64,
    ) -> bool {
        match submission {
            AdminReceiptSubmission::PeerBaseline { paper_id, baseline } => {
                let created = !self.peer_baselines.contains_key(&paper_id);
                self.peer_baselines.insert(paper_id, baseline);
                created
            }
            AdminReceiptSubmission::Tier1 {
                target,
                artifact_sha256,
                kind,
            } => self.record_tier1_receipt(Tier1Receipt {
                target,
                artifact_sha256,
                kind,
                recorded_at_unix: now_unix,
            }),
        }
    }

    /// Aggregate single-request paper trust report (`GET /v1/papers/<paper_id>/trust`).
    pub fn aggregate_paper_trust(
        &self,
        votes: &VoteStore,
        paper_id: &str,
        epoch: u64,
        shard_sha256: &[u8; 32],
        ledger_head_sha256: &[u8; 32],
    ) -> JsonVal {
        let baseline = self.peer_baselines.get(paper_id);
        let receipts = self
            .receipts_by_paper
            .get(paper_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let mut formal_verified_count = 0u64;
        let mut tainted_formal_count = 0u64;
        let mut repro_receipt_count = 0u64;
        for r in receipts {
            match &r.kind {
                Tier1ReceiptKind::FormalProof { axiom_clean, .. } => {
                    if *axiom_clean {
                        formal_verified_count += 1;
                    } else {
                        tainted_formal_count += 1;
                    }
                }
                Tier1ReceiptKind::Reproduction { .. } => {
                    repro_receipt_count += 1;
                }
            }
        }

        let paper_votes = votes.votes_for_paper(paper_id);
        let mut backed_endorsements = 0u64;
        let mut backed_disputes = 0u64;
        let mut tier3_upvotes = 0u64;

        // Per-claim dispute tracking: occ_id -> (count, latest_note, latest_span).
        let mut claim_disputes: BTreeMap<String, (u64, String, Option<String>)> = BTreeMap::new();
        let mut paper_level_dispute_notes: Vec<String> = Vec::new();

        for v in paper_votes {
            match &v.payload {
                VotePayload::BackedEndorsement { .. } => {
                    backed_endorsements += 1;
                }
                VotePayload::BackedDispute {
                    counterexample_note,
                    counterexample_span,
                    ..
                } => {
                    backed_disputes += 1;
                    if let Some(occ) = &v.target.occ_id {
                        let entry = claim_disputes.entry(occ.clone()).or_insert_with(|| {
                            (
                                0,
                                counterexample_note.clone(),
                                counterexample_span.clone(),
                            )
                        });
                        entry.0 += 1;
                        entry.1 = counterexample_note.clone();
                        if counterexample_span.is_some() {
                            entry.2 = counterexample_span.clone();
                        }
                    } else {
                        paper_level_dispute_notes.push(counterexample_note.clone());
                    }
                }
                VotePayload::Upvote => {
                    tier3_upvotes += 1;
                }
            }
        }

        let warnings_json: Vec<JsonVal> = claim_disputes
            .into_iter()
            .map(|(occ_id, (count, note, span))| {
                let mut m = BTreeMap::new();
                m.insert("occ_id".to_string(), JsonVal::Str(occ_id));
                m.insert("dispute_count".to_string(), JsonVal::UInt(count));
                m.insert("counterexample_note".to_string(), JsonVal::Str(note));
                m.insert(
                    "counterexample_span".to_string(),
                    match span {
                        Some(s) => JsonVal::Str(s),
                        None => JsonVal::Null,
                    },
                );
                JsonVal::Obj(m)
            })
            .collect();

        let disputed = backed_disputes > 0;
        let trust_status = if disputed {
            "disputed"
        } else if formal_verified_count > 0 {
            "formal_verified"
        } else if repro_receipt_count > 0 || backed_endorsements > 0 {
            "reproduced"
        } else if baseline.is_some() {
            "peer_reviewed"
        } else {
            "unverified"
        };

        // Sybil-resistant 3-tier composite score in [0.0, 1.0]:
        // Tier 1 dominates, Tier 2 backed endorsements/disputes adjust meaningfully,
        // and Tier 3 lightweight upvotes are logarithmically capped (<= 0.05) so
        // unverified upvotes can never outweigh backed evidence or mask disputes.
        let mut score: f64 = 0.0;
        if formal_verified_count > 0 {
            score += 0.60;
        }
        if repro_receipt_count > 0 {
            score += (0.20 + 0.05 * ((repro_receipt_count - 1) as f64)).min(0.30);
        }
        if let Some(b) = baseline {
            score += (b.mean_rating / 10.0) * 0.25;
        }
        if backed_endorsements > 0 {
            score += (0.15 * (backed_endorsements as f64).ln_1p() / 2.0_f64.ln()).min(0.30);
        }
        if tier3_upvotes > 0 {
            score += (0.01 * (tier3_upvotes as f64).ln_1p()).min(0.05);
        }
        if backed_disputes > 0 {
            score -= 0.45 * (backed_disputes as f64);
        }
        let clamped_score = ((score.clamp(0.0, 1.0)) * 1000.0).round() / 1000.0;

        let mut t1_map = BTreeMap::new();
        t1_map.insert(
            "formal_verified_count".to_string(),
            JsonVal::UInt(formal_verified_count),
        );
        t1_map.insert(
            "tainted_formal_count".to_string(),
            JsonVal::UInt(tainted_formal_count),
        );
        t1_map.insert(
            "repro_receipt_count".to_string(),
            JsonVal::UInt(repro_receipt_count),
        );
        t1_map.insert(
            "total".to_string(),
            JsonVal::UInt(formal_verified_count + repro_receipt_count),
        );

        let net_backed = (backed_endorsements as i64) - (backed_disputes as i64);
        let mut t2_map = BTreeMap::new();
        t2_map.insert(
            "backed_endorsements".to_string(),
            JsonVal::UInt(backed_endorsements),
        );
        t2_map.insert(
            "backed_disputes".to_string(),
            JsonVal::UInt(backed_disputes),
        );
        t2_map.insert(
            "net_backed_score".to_string(),
            JsonVal::Num(net_backed as f64),
        );

        let mut snap = BTreeMap::new();
        snap.insert("epoch".to_string(), JsonVal::UInt(epoch));
        snap.insert(
            "shard_sha256".to_string(),
            JsonVal::Str(hex_encode_32(shard_sha256)),
        );
        snap.insert(
            "ledger_head_sha256".to_string(),
            JsonVal::Str(hex_encode_32(ledger_head_sha256)),
        );

        let mut root = BTreeMap::new();
        root.insert("paper_id".to_string(), JsonVal::Str(paper_id.to_string()));
        root.insert(
            "trust_status".to_string(),
            JsonVal::Str(trust_status.to_string()),
        );
        root.insert("trust_score".to_string(), JsonVal::Num(clamped_score));
        root.insert("disputed".to_string(), JsonVal::Bool(disputed));
        root.insert(
            "peer_baseline".to_string(),
            match baseline {
                Some(b) => b.to_json(),
                None => JsonVal::Null,
            },
        );
        root.insert("tier1_receipts".to_string(), JsonVal::Obj(t1_map));
        root.insert("tier2_backed_votes".to_string(), JsonVal::Obj(t2_map));
        root.insert("tier3_upvotes".to_string(), JsonVal::UInt(tier3_upvotes));
        root.insert(
            "claim_dispute_warnings".to_string(),
            JsonVal::Arr(warnings_json),
        );
        root.insert(
            "paper_dispute_notes".to_string(),
            JsonVal::Arr(
                paper_level_dispute_notes
                    .into_iter()
                    .map(JsonVal::Str)
                    .collect(),
            ),
        );
        root.insert("snapshot".to_string(), JsonVal::Obj(snap));
        JsonVal::Obj(root)
    }

    /// Compute Shields.io-compatible claim badge (`GET /v1/claims/<occ_id>/badge`).
    pub fn compute_claim_badge(&self, votes: &VoteStore, occ_id: &str) -> ShieldsBadge {
        let occ_receipts = self
            .receipts_by_occ
            .get(occ_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let clean_formal = occ_receipts.iter().filter(|r| r.is_clean_formal()).count();
        let tier1_repro = occ_receipts.iter().filter(|r| r.is_reproduction()).count();

        let occ_votes = votes.votes_for_occ(occ_id);
        let mut backed_endorsements = 0usize;
        let mut backed_disputes = 0usize;
        for v in occ_votes {
            match v.payload {
                VotePayload::BackedEndorsement { .. } => backed_endorsements += 1,
                VotePayload::BackedDispute { .. } => backed_disputes += 1,
                VotePayload::Upvote => {}
            }
        }

        let repro_total = tier1_repro + backed_endorsements;
        let (message, color) = if backed_disputes > 0 {
            ("disputed".to_string(), "red".to_string())
        } else if clean_formal > 0 {
            ("formal verified".to_string(), "brightgreen".to_string())
        } else if repro_total > 0 {
            (format!("reproduced ({repro_total})"), "green".to_string())
        } else {
            ("unverified".to_string(), "lightgrey".to_string())
        };

        ShieldsBadge {
            schema_version: 1,
            label: "Babelea-Genius".to_string(),
            message,
            color,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bucket_rate_limiter_enforces_burst_and_refills() {
        let limiter = TokenBucketRateLimiter::new(RateLimitConfig {
            capacity: 2,
            refill_per_sec: 0.5, // 1 token per 2 seconds
            max_buckets: 128,
        });
        assert!(matches!(
            limiter.check_and_consume("ip:127.0.0.1", 1.0),
            RateLimitDecision::Allowed { .. }
        ));
        assert!(matches!(
            limiter.check_and_consume("ip:127.0.0.1", 1.0),
            RateLimitDecision::Allowed { .. }
        ));
        match limiter.check_and_consume("ip:127.0.0.1", 1.0) {
            RateLimitDecision::Limited { retry_after_secs } => {
                assert!(retry_after_secs >= 1);
            }
            other => panic!("expected Limited, got {other:?}"),
        }

        // Advance virtual clock by 2.1 seconds -> refills 1 token.
        limiter.advance_clock(2.1);
        assert!(matches!(
            limiter.check_and_consume("ip:127.0.0.1", 1.0),
            RateLimitDecision::Allowed { .. }
        ));
    }

    #[test]
    fn audit_log_chain_detects_any_mutation() {
        let mut log = AuditLog::new();
        let e1 = log.append(
            1_700_000_010,
            "github:gh_1",
            "vote.upvote",
            "paper:arXiv:2503.12345v2",
            hash256(b"p1"),
        );
        let e2 = log.append(
            1_700_000_020,
            "orcid:0000-0002-1825-0097",
            "vote.backed_endorsement",
            "claim:arXiv:2503.12345v2#thm:1",
            hash256(b"p2"),
        );
        assert_eq!(e1.epoch, 1);
        assert_eq!(e2.epoch, 2);
        assert_eq!(e2.prev_sha256, e1.entry_sha256);

        let rep = log.verify_audit_chain().unwrap();
        assert_eq!(rep.verified_entries, 2);
        assert_eq!(rep.head_sha256, e2.entry_sha256);

        let mut tampered = log.entries().to_vec();
        tampered[0].actor = "github:mallory".to_string();
        assert!(matches!(
            verify_audit_chain(&tampered),
            Err(AuditChainError::EntryHashTampered { epoch: 1, .. })
        ));
    }
}
