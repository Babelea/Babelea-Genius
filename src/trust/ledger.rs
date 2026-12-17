//! Issue #11: Append-only, canonical JSONL SHA-256 hash-chained `TrustLedger`
//! reusing hardware SHA-NI accelerated [`crate::serve::bproof::Hasher256`].
//!
//! Security & integrity invariants:
//! - Every record is bound to a monotonic `epoch` (`1..=N`), `previous_sha256`
//!   (`[0u8; 32]` at genesis `epoch == 1`, `records[k - 2].record_sha256` for `k > 1`),
//!   a canonical [`TrustTarget`], an [`ActorIdentity`], and a [`TrustEventKind`].
//! - `record_sha256` commits to `TRUST_RECORD_DOMAIN || canonical_payload_json`
//!   using [`Hasher256`].
//! - `verify_chain()` executes in $O(N)$ time and fails closed on any single-byte
//!   modification, non-canonical JSONL encoding, deleted or reordered epoch,
//!   zeroed `plan_sha256` / `artifact_sha256` digest on deterministic receipts
//!   (or zeroed backing digest on Tier-2 endorsements/disputes), or broken
//!   `previous_sha256` chain link.
//! - `evaluate_claim_state(occ_id, scope, current_context_sha256)` automatically
//!   flags `stale_context = true` and revokes `proof_eligible` whenever the
//!   current premise closure `context_sha256` diverges from the receipt's bound
//!   `context_sha256`.

use crate::serve::bproof::{hash256, hex_decode_32, hex_encode_32, Hasher256};
use crate::serve::{parse_json, JsonVal};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Claim occurrence identifier (1-to-1 aligned with `.bpack` `FactId`).
pub type OccId = u64;

/// Canonical wire format version for [`TrustRecord`].
pub const TRUST_LEDGER_VERSION: u32 = 1;

/// Genesis `previous_sha256` link for `epoch == 1`.
pub const GENESIS_PREV_SHA256: [u8; 32] = [0u8; 32];

/// All-zero 256-bit digest constant used to reject unbacked/zeroed receipt digests.
pub const ZERO_SHA256: [u8; 32] = [0u8; 32];

/// Default scope label when `--scope` / `"scope"` is not specified by a caller.
pub const DEFAULT_CLAIM_SCOPE: &str = "claim";

/// Domain-separation prefix for every `TrustRecord` SHA-256 commitment.
const TRUST_RECORD_DOMAIN: &[u8] = b"BABELEA-GENIUS-TRUST-LEDGER-V1\0";

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrustLedgerError {
    Io(String),
    JsonParse {
        line: usize,
        message: String,
    },
    SchemaError {
        line: usize,
        message: String,
    },
    NonCanonicalJsonl {
        line: usize,
    },
    UnsupportedVersion {
        epoch: u64,
        version: u32,
    },
    EpochSequenceMismatch {
        index: usize,
        expected: u64,
        actual: u64,
    },
    BrokenPreviousHashLink {
        epoch: u64,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    RecordHashMismatch {
        epoch: u64,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ZeroDigest {
        epoch: u64,
        field: &'static str,
    },
    UnbackedDispute {
        epoch: u64,
    },
    InvalidCounterexampleSpan {
        epoch: u64,
        start: u64,
        end: u64,
    },
    EmptyTarget {
        epoch: u64,
    },
    UnsortedOrDuplicateOccurrences {
        epoch: u64,
    },
    InvalidActor {
        message: String,
    },
    InvalidPeerReviewScore {
        epoch: u64,
        message: String,
    },
    ForbiddenMcpReceiptForgery {
        attempted: String,
    },
}

impl fmt::Display for TrustLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "ledger I/O error: {msg}"),
            Self::JsonParse { line, message } => {
                write!(f, "JSONL parse error at line {line}: {message}")
            }
            Self::SchemaError { line, message } => {
                write!(f, "ledger schema error at line {line}: {message}")
            }
            Self::NonCanonicalJsonl { line } => {
                write!(
                    f,
                    "non-canonical JSONL encoding or byte tampering detected at line {line}"
                )
            }
            Self::UnsupportedVersion { epoch, version } => {
                write!(
                    f,
                    "unsupported ledger record version {version} at epoch {epoch} (expected {TRUST_LEDGER_VERSION})"
                )
            }
            Self::EpochSequenceMismatch {
                index,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "epoch sequence mismatch at record index {index}: expected epoch {expected}, got {actual}"
                )
            }
            Self::BrokenPreviousHashLink {
                epoch,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "broken previous_sha256 link at epoch {epoch}: expected {}, got {}",
                    hex_encode_32(expected),
                    hex_encode_32(actual)
                )
            }
            Self::RecordHashMismatch {
                epoch,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "record_sha256 mismatch at epoch {epoch}: expected {}, got {}",
                    hex_encode_32(expected),
                    hex_encode_32(actual)
                )
            }
            Self::ZeroDigest { epoch, field } => {
                write!(
                    f,
                    "rejected zeroed SHA-256 digest in field '{field}' at epoch {epoch}"
                )
            }
            Self::UnbackedDispute { epoch } => {
                write!(
                    f,
                    "backed dispute at epoch {epoch} requires a non-zero artifact_sha256 or a valid counterexample_span"
                )
            }
            Self::InvalidCounterexampleSpan { epoch, start, end } => {
                write!(
                    f,
                    "invalid counterexample_span ({start}..{end}) at epoch {epoch}: expected start < end"
                )
            }
            Self::EmptyTarget { epoch } => {
                write!(f, "empty target (occ_ids/scope/paper_id) at epoch {epoch}")
            }
            Self::UnsortedOrDuplicateOccurrences { epoch } => {
                write!(
                    f,
                    "occ_ids must be strictly ascending without duplicates at epoch {epoch}"
                )
            }
            Self::InvalidActor { message } => write!(f, "invalid actor identity: {message}"),
            Self::InvalidPeerReviewScore { epoch, message } => {
                write!(f, "invalid peer-review baseline at epoch {epoch}: {message}")
            }
            Self::ForbiddenMcpReceiptForgery { attempted } => {
                write!(
                    f,
                    "security violation: MCP callers are strictly forbidden from forging Tier-1 deterministic receipts ({attempted})"
                )
            }
        }
    }
}

impl std::error::Error for TrustLedgerError {}

// ---------------------------------------------------------------------------
// Core domain types: Target, Actor, EventKind, Record
// ---------------------------------------------------------------------------

/// Scope-bound target of a [`TrustRecord`]: either one or more specific claim
/// occurrences bound to a premise closure `context_sha256`, or a whole paper ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrustTarget {
    ClaimOccurrences {
        occ_ids: Vec<OccId>,
        scope: String,
        context_sha256: [u8; 32],
    },
    PaperId(String),
}

impl TrustTarget {
    /// Construct a normalized [`TrustTarget::ClaimOccurrences`] with sorted,
    /// deduplicated `occ_ids` and trimmed `scope`.
    pub fn claim_occurrences(
        mut occ_ids: Vec<OccId>,
        scope: impl Into<String>,
        context_sha256: [u8; 32],
    ) -> Result<Self, TrustLedgerError> {
        occ_ids.sort_unstable();
        occ_ids.dedup();
        let scope_str = scope.into().trim().to_string();
        if occ_ids.is_empty() || scope_str.is_empty() {
            return Err(TrustLedgerError::EmptyTarget { epoch: 0 });
        }
        Ok(Self::ClaimOccurrences {
            occ_ids,
            scope: scope_str,
            context_sha256,
        })
    }

    /// Construct a normalized [`TrustTarget::PaperId`].
    pub fn paper(paper_id: impl Into<String>) -> Result<Self, TrustLedgerError> {
        let trimmed = paper_id.into().trim().to_string();
        if trimmed.is_empty() {
            return Err(TrustLedgerError::EmptyTarget { epoch: 0 });
        }
        Ok(Self::PaperId(trimmed))
    }

    fn validate(&self, epoch: u64) -> Result<(), TrustLedgerError> {
        match self {
            Self::ClaimOccurrences {
                occ_ids,
                scope,
                context_sha256: _,
            } => {
                if occ_ids.is_empty() || scope.trim().is_empty() || scope != scope.trim() {
                    return Err(TrustLedgerError::EmptyTarget { epoch });
                }
                for pair in occ_ids.windows(2) {
                    if pair[0] >= pair[1] {
                        return Err(TrustLedgerError::UnsortedOrDuplicateOccurrences { epoch });
                    }
                }
                Ok(())
            }
            Self::PaperId(pid) => {
                if pid.trim().is_empty() || pid != pid.trim() {
                    return Err(TrustLedgerError::EmptyTarget { epoch });
                }
                Ok(())
            }
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let mut m = BTreeMap::new();
        match self {
            Self::ClaimOccurrences {
                occ_ids,
                scope,
                context_sha256,
            } => {
                m.insert(
                    "context_sha256".to_string(),
                    JsonVal::Str(hex_encode_32(context_sha256)),
                );
                m.insert(
                    "occ_ids".to_string(),
                    JsonVal::Arr(occ_ids.iter().map(|&id| JsonVal::UInt(id)).collect()),
                );
                m.insert("scope".to_string(), JsonVal::Str(scope.clone()));
                m.insert(
                    "type".to_string(),
                    JsonVal::Str("claim_occurrences".to_string()),
                );
            }
            Self::PaperId(pid) => {
                m.insert("paper_id".to_string(), JsonVal::Str(pid.clone()));
                m.insert("type".to_string(), JsonVal::Str("paper_id".to_string()));
            }
        }
        JsonVal::Obj(m)
    }

    pub fn from_json(val: &JsonVal, line: usize) -> Result<Self, TrustLedgerError> {
        let map = val.as_obj().ok_or_else(|| TrustLedgerError::SchemaError {
            line,
            message: "target must be a JSON object".to_string(),
        })?;
        let t = map
            .get("type")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "target missing string 'type'".to_string(),
            })?;
        match t {
            "claim_occurrences" => {
                check_exact_keys(
                    map,
                    &["context_sha256", "occ_ids", "scope", "type"],
                    line,
                    "target.claim_occurrences",
                )?;
                let occ_arr = map
                    .get("occ_ids")
                    .and_then(JsonVal::as_arr)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "target.occ_ids must be an array".to_string(),
                    })?;
                let mut occ_ids = Vec::with_capacity(occ_arr.len());
                for item in occ_arr {
                    let id = match item {
                        JsonVal::UInt(u) => *u,
                        _ => {
                            return Err(TrustLedgerError::SchemaError {
                                line,
                                message: "target.occ_ids elements must be unsigned integers"
                                    .to_string(),
                            })
                        }
                    };
                    occ_ids.push(id);
                }
                let scope = map
                    .get("scope")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "target.scope must be a string".to_string(),
                    })?
                    .to_string();
                let ctx_hex = map
                    .get("context_sha256")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "target.context_sha256 must be a hex string".to_string(),
                    })?;
                let context_sha256 = parse_strict_lower_hex32(ctx_hex, line, "target.context_sha256")?;
                Ok(Self::ClaimOccurrences {
                    occ_ids,
                    scope,
                    context_sha256,
                })
            }
            "paper_id" => {
                check_exact_keys(map, &["paper_id", "type"], line, "target.paper_id")?;
                let pid = map
                    .get("paper_id")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "target.paper_id must be a string".to_string(),
                    })?
                    .to_string();
                Ok(Self::PaperId(pid))
            }
            other => Err(TrustLedgerError::SchemaError {
                line,
                message: format!("unknown target.type '{other}'"),
            }),
        }
    }
}

/// Role classification of an [`ActorIdentity`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActorRole {
    HostVerifier,
    PeerReviewer,
    Researcher,
    #[default]
    Community,
}

impl ActorRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HostVerifier => "host_verifier",
            Self::PeerReviewer => "peer_reviewer",
            Self::Researcher => "researcher",
            Self::Community => "community",
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "host_verifier" | "hostverifier" | "host" | "verifier" => Some(Self::HostVerifier),
            "peer_reviewer" | "peerreviewer" | "reviewer" => Some(Self::PeerReviewer),
            "researcher" | "author" => Some(Self::Researcher),
            "community" | "user" | "member" => Some(Self::Community),
            _ => None,
        }
    }
}

/// Authenticated or declared actor recorded on a [`TrustRecord`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActorIdentity {
    pub provider: String,
    pub principal_id: String,
    pub org_domain: Option<String>,
    pub role: ActorRole,
}

impl ActorIdentity {
    pub fn new(
        provider: impl Into<String>,
        principal_id: impl Into<String>,
        org_domain: Option<String>,
        role: ActorRole,
    ) -> Result<Self, TrustLedgerError> {
        let prov = provider.into().trim().to_ascii_lowercase();
        let pid = principal_id.into().trim().to_string();
        if prov.is_empty() || pid.is_empty() {
            return Err(TrustLedgerError::InvalidActor {
                message: "provider and principal_id must be non-empty".to_string(),
            });
        }
        let norm_org = org_domain
            .map(|d| d.trim().to_ascii_lowercase())
            .filter(|d| !d.is_empty());
        Ok(Self {
            provider: prov,
            principal_id: pid,
            org_domain: norm_org,
            role,
        })
    }

    /// Trusted local host verifier identity used by `genius-verify-receipt`.
    pub fn host_verifier() -> Self {
        Self {
            provider: "host".to_string(),
            principal_id: "babelea-verifier".to_string(),
            org_domain: None,
            role: ActorRole::HostVerifier,
        }
    }

    /// Parse CLI/MCP `--actor <provider:id[:org[:role]]>` shorthand.
    pub fn parse_spec(spec: &str, default_role: ActorRole) -> Result<Self, TrustLedgerError> {
        let trimmed = spec.trim();
        let parts: Vec<&str> = trimmed.split(':').collect();
        if parts.len() < 2 || parts.len() > 4 {
            return Err(TrustLedgerError::InvalidActor {
                message: format!(
                    "expected '<provider>:<id>[:<org>[:<role>]]', got '{trimmed}'"
                ),
            });
        }
        let role = if parts.len() == 4 && !parts[3].trim().is_empty() {
            ActorRole::parse_str(parts[3]).ok_or_else(|| TrustLedgerError::InvalidActor {
                message: format!("unknown actor role '{}'", parts[3]),
            })?
        } else {
            default_role
        };
        let org = if parts.len() >= 3 {
            Some(parts[2].to_string())
        } else {
            None
        };
        Self::new(parts[0], parts[1], org, role)
    }

    /// Canonical per-principal deduplication key (`"<provider>:<principal_id>"`).
    pub fn canonical_principal_key(&self) -> String {
        format!(
            "{}:{}",
            self.provider.trim().to_ascii_lowercase(),
            self.principal_id.trim()
        )
    }

    /// Canonical organization bucket for `sqrt(count)` Sybil damping.
    /// Principals without an `org_domain` share a single `"__unaffiliated__"` bucket
    /// so omitting `org_domain` can never bypass organization-domain damping.
    pub fn canonical_org_bucket(&self) -> String {
        match &self.org_domain {
            Some(dom) if !dom.trim().is_empty() => dom.trim().to_ascii_lowercase(),
            _ => "__unaffiliated__".to_string(),
        }
    }

    fn validate(&self) -> Result<(), TrustLedgerError> {
        if self.provider.trim().is_empty()
            || self.provider != self.provider.trim()
            || self.principal_id.trim().is_empty()
            || self.principal_id != self.principal_id.trim()
        {
            return Err(TrustLedgerError::InvalidActor {
                message: "actor provider and principal_id must be non-empty trimmed strings"
                    .to_string(),
            });
        }
        if let Some(org) = &self.org_domain {
            if org.trim().is_empty() || org != org.trim() {
                return Err(TrustLedgerError::InvalidActor {
                    message: "actor org_domain, when present, must be non-empty and trimmed"
                        .to_string(),
                });
            }
        }
        Ok(())
    }

    pub fn to_json(&self) -> JsonVal {
        let mut m = BTreeMap::new();
        m.insert(
            "org_domain".to_string(),
            match &self.org_domain {
                Some(d) => JsonVal::Str(d.clone()),
                None => JsonVal::Null,
            },
        );
        m.insert(
            "principal_id".to_string(),
            JsonVal::Str(self.principal_id.clone()),
        );
        m.insert("provider".to_string(), JsonVal::Str(self.provider.clone()));
        m.insert(
            "role".to_string(),
            JsonVal::Str(self.role.as_str().to_string()),
        );
        JsonVal::Obj(m)
    }

    pub fn from_json(val: &JsonVal, line: usize) -> Result<Self, TrustLedgerError> {
        let map = val.as_obj().ok_or_else(|| TrustLedgerError::SchemaError {
            line,
            message: "actor must be a JSON object".to_string(),
        })?;
        check_exact_keys(
            map,
            &["org_domain", "principal_id", "provider", "role"],
            line,
            "actor",
        )?;
        let provider = map
            .get("provider")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "actor.provider must be a string".to_string(),
            })?
            .to_string();
        let principal_id = map
            .get("principal_id")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "actor.principal_id must be a string".to_string(),
            })?
            .to_string();
        let org_domain = match map.get("org_domain") {
            Some(JsonVal::Null) => None,
            Some(JsonVal::Str(s)) => Some(s.clone()),
            _ => {
                return Err(TrustLedgerError::SchemaError {
                    line,
                    message: "actor.org_domain must be string or null".to_string(),
                })
            }
        };
        let role_str = map
            .get("role")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "actor.role must be a string".to_string(),
            })?;
        let role = ActorRole::parse_str(role_str).ok_or_else(|| TrustLedgerError::SchemaError {
            line,
            message: format!("unknown actor.role '{role_str}'"),
        })?;
        if role.as_str() != role_str {
            return Err(TrustLedgerError::NonCanonicalJsonl { line });
        }
        Ok(Self {
            provider,
            principal_id,
            org_domain,
            role,
        })
    }
}

/// Outcome kind for a Tier-1 host [`TrustEventKind::DeterministicReceipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeterministicReceiptKind {
    FormalPass,
    Reproduced,
    Refuted,
    CheckFailed,
}

impl DeterministicReceiptKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FormalPass => "formal_pass",
            Self::Reproduced => "reproduced",
            Self::Refuted => "refuted",
            Self::CheckFailed => "check_failed",
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "formal_pass" | "formalpass" => Some(Self::FormalPass),
            "reproduced" => Some(Self::Reproduced),
            "refuted" => Some(Self::Refuted),
            "check_failed" | "checkfailed" => Some(Self::CheckFailed),
            _ => None,
        }
    }
}

/// Event payload recorded in a [`TrustRecord`].
#[derive(Clone, Debug, PartialEq)]
pub enum TrustEventKind {
    DeterministicReceipt {
        kind: DeterministicReceiptKind,
        plan_sha256: [u8; 32],
        artifact_sha256: [u8; 32],
    },
    PeerReviewBaseline {
        venue: String,
        rating: f64,
        confidence: f64,
        decision: String,
        review_url: Option<String>,
    },
    BackedEndorsement {
        artifact_sha256: [u8; 32],
        repo_commit: Option<String>,
        note: Option<String>,
    },
    BackedDispute {
        counterexample_span: Option<(u64, u64)>,
        artifact_sha256: Option<[u8; 32]>,
        note: Option<String>,
    },
    LightweightUpvote,
}

impl TrustEventKind {
    fn validate(&self, epoch: u64) -> Result<(), TrustLedgerError> {
        match self {
            Self::DeterministicReceipt {
                kind: _,
                plan_sha256,
                artifact_sha256,
            } => {
                if *plan_sha256 == ZERO_SHA256 {
                    return Err(TrustLedgerError::ZeroDigest {
                        epoch,
                        field: "plan_sha256",
                    });
                }
                if *artifact_sha256 == ZERO_SHA256 {
                    return Err(TrustLedgerError::ZeroDigest {
                        epoch,
                        field: "artifact_sha256",
                    });
                }
                Ok(())
            }
            Self::PeerReviewBaseline {
                venue,
                rating,
                confidence,
                decision,
                review_url,
            } => {
                if venue.trim().is_empty() || decision.trim().is_empty() {
                    return Err(TrustLedgerError::InvalidPeerReviewScore {
                        epoch,
                        message: "venue and decision must be non-empty".to_string(),
                    });
                }
                if !rating.is_finite() || *rating < 0.0 || *rating > 100.0 {
                    return Err(TrustLedgerError::InvalidPeerReviewScore {
                        epoch,
                        message: "rating must be finite in 0.0..=100.0".to_string(),
                    });
                }
                if !confidence.is_finite() || *confidence < 0.0 || *confidence > 100.0 {
                    return Err(TrustLedgerError::InvalidPeerReviewScore {
                        epoch,
                        message: "confidence must be finite in 0.0..=100.0".to_string(),
                    });
                }
                if let Some(url) = review_url {
                    if url.trim().is_empty() {
                        return Err(TrustLedgerError::InvalidPeerReviewScore {
                            epoch,
                            message: "review_url, when present, must be non-empty".to_string(),
                        });
                    }
                }
                Ok(())
            }
            Self::BackedEndorsement {
                artifact_sha256,
                repo_commit,
                note: _,
            } => {
                if *artifact_sha256 == ZERO_SHA256 {
                    return Err(TrustLedgerError::ZeroDigest {
                        epoch,
                        field: "artifact_sha256",
                    });
                }
                if let Some(rc) = repo_commit {
                    if rc.trim().is_empty() {
                        return Err(TrustLedgerError::SchemaError {
                            line: epoch as usize,
                            message: "repo_commit, when present, must be non-empty".to_string(),
                        });
                    }
                }
                Ok(())
            }
            Self::BackedDispute {
                counterexample_span,
                artifact_sha256,
                note: _,
            } => {
                if let Some(digest) = artifact_sha256 {
                    if *digest == ZERO_SHA256 {
                        return Err(TrustLedgerError::ZeroDigest {
                            epoch,
                            field: "artifact_sha256",
                        });
                    }
                }
                if let Some((start, end)) = counterexample_span {
                    if start >= end {
                        return Err(TrustLedgerError::InvalidCounterexampleSpan {
                            epoch,
                            start: *start,
                            end: *end,
                        });
                    }
                }
                if counterexample_span.is_none() && artifact_sha256.is_none() {
                    return Err(TrustLedgerError::UnbackedDispute { epoch });
                }
                Ok(())
            }
            Self::LightweightUpvote => Ok(()),
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let mut m = BTreeMap::new();
        match self {
            Self::DeterministicReceipt {
                kind,
                plan_sha256,
                artifact_sha256,
            } => {
                m.insert(
                    "artifact_sha256".to_string(),
                    JsonVal::Str(hex_encode_32(artifact_sha256)),
                );
                m.insert("kind".to_string(), JsonVal::Str(kind.as_str().to_string()));
                m.insert(
                    "plan_sha256".to_string(),
                    JsonVal::Str(hex_encode_32(plan_sha256)),
                );
                m.insert(
                    "type".to_string(),
                    JsonVal::Str("deterministic_receipt".to_string()),
                );
            }
            Self::PeerReviewBaseline {
                venue,
                rating,
                confidence,
                decision,
                review_url,
            } => {
                let norm_conf = if *confidence == 0.0 { 0.0 } else { *confidence };
                let norm_rating = if *rating == 0.0 { 0.0 } else { *rating };
                m.insert("confidence".to_string(), JsonVal::Num(norm_conf));
                m.insert("decision".to_string(), JsonVal::Str(decision.clone()));
                m.insert("rating".to_string(), JsonVal::Num(norm_rating));
                m.insert(
                    "review_url".to_string(),
                    match review_url {
                        Some(u) => JsonVal::Str(u.clone()),
                        None => JsonVal::Null,
                    },
                );
                m.insert(
                    "type".to_string(),
                    JsonVal::Str("peer_review_baseline".to_string()),
                );
                m.insert("venue".to_string(), JsonVal::Str(venue.clone()));
            }
            Self::BackedEndorsement {
                artifact_sha256,
                repo_commit,
                note,
            } => {
                m.insert(
                    "artifact_sha256".to_string(),
                    JsonVal::Str(hex_encode_32(artifact_sha256)),
                );
                m.insert(
                    "note".to_string(),
                    match note {
                        Some(n) => JsonVal::Str(n.clone()),
                        None => JsonVal::Null,
                    },
                );
                m.insert(
                    "repo_commit".to_string(),
                    match repo_commit {
                        Some(c) => JsonVal::Str(c.clone()),
                        None => JsonVal::Null,
                    },
                );
                m.insert(
                    "type".to_string(),
                    JsonVal::Str("backed_endorsement".to_string()),
                );
            }
            Self::BackedDispute {
                counterexample_span,
                artifact_sha256,
                note,
            } => {
                m.insert(
                    "artifact_sha256".to_string(),
                    match artifact_sha256 {
                        Some(d) => JsonVal::Str(hex_encode_32(d)),
                        None => JsonVal::Null,
                    },
                );
                m.insert(
                    "counterexample_span".to_string(),
                    match counterexample_span {
                        Some((s, e)) => JsonVal::Arr(vec![JsonVal::UInt(*s), JsonVal::UInt(*e)]),
                        None => JsonVal::Null,
                    },
                );
                m.insert(
                    "note".to_string(),
                    match note {
                        Some(n) => JsonVal::Str(n.clone()),
                        None => JsonVal::Null,
                    },
                );
                m.insert(
                    "type".to_string(),
                    JsonVal::Str("backed_dispute".to_string()),
                );
            }
            Self::LightweightUpvote => {
                m.insert(
                    "type".to_string(),
                    JsonVal::Str("lightweight_upvote".to_string()),
                );
            }
        }
        JsonVal::Obj(m)
    }

    pub fn from_json(val: &JsonVal, line: usize) -> Result<Self, TrustLedgerError> {
        let map = val.as_obj().ok_or_else(|| TrustLedgerError::SchemaError {
            line,
            message: "kind must be a JSON object".to_string(),
        })?;
        let t = map
            .get("type")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "kind missing string 'type'".to_string(),
            })?;
        match t {
            "deterministic_receipt" => {
                check_exact_keys(
                    map,
                    &["artifact_sha256", "kind", "plan_sha256", "type"],
                    line,
                    "kind.deterministic_receipt",
                )?;
                let k_str = map
                    .get("kind")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "deterministic_receipt.kind must be a string".to_string(),
                    })?;
                let kind = DeterministicReceiptKind::parse_str(k_str).ok_or_else(|| {
                    TrustLedgerError::SchemaError {
                        line,
                        message: format!("unknown deterministic_receipt.kind '{k_str}'"),
                    }
                })?;
                if kind.as_str() != k_str {
                    return Err(TrustLedgerError::NonCanonicalJsonl { line });
                }
                let plan_hex = map
                    .get("plan_sha256")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "plan_sha256 must be a hex string".to_string(),
                    })?;
                let art_hex = map
                    .get("artifact_sha256")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "artifact_sha256 must be a hex string".to_string(),
                    })?;
                let plan_sha256 = parse_strict_lower_hex32(plan_hex, line, "plan_sha256")?;
                let artifact_sha256 = parse_strict_lower_hex32(art_hex, line, "artifact_sha256")?;
                Ok(Self::DeterministicReceipt {
                    kind,
                    plan_sha256,
                    artifact_sha256,
                })
            }
            "peer_review_baseline" => {
                check_exact_keys(
                    map,
                    &[
                        "confidence",
                        "decision",
                        "rating",
                        "review_url",
                        "type",
                        "venue",
                    ],
                    line,
                    "kind.peer_review_baseline",
                )?;
                let venue = map
                    .get("venue")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "venue must be a string".to_string(),
                    })?
                    .to_string();
                let rating = parse_strict_json_number(map.get("rating"), line, "rating")?;
                let confidence =
                    parse_strict_json_number(map.get("confidence"), line, "confidence")?;
                let decision = map
                    .get("decision")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "decision must be a string".to_string(),
                    })?
                    .to_string();
                let review_url = parse_optional_string(map.get("review_url"), line, "review_url")?;
                Ok(Self::PeerReviewBaseline {
                    venue,
                    rating,
                    confidence,
                    decision,
                    review_url,
                })
            }
            "backed_endorsement" => {
                check_exact_keys(
                    map,
                    &["artifact_sha256", "note", "repo_commit", "type"],
                    line,
                    "kind.backed_endorsement",
                )?;
                let art_hex = map
                    .get("artifact_sha256")
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| TrustLedgerError::SchemaError {
                        line,
                        message: "artifact_sha256 must be a hex string".to_string(),
                    })?;
                let artifact_sha256 = parse_strict_lower_hex32(art_hex, line, "artifact_sha256")?;
                let repo_commit =
                    parse_optional_string(map.get("repo_commit"), line, "repo_commit")?;
                let note = parse_optional_string(map.get("note"), line, "note")?;
                Ok(Self::BackedEndorsement {
                    artifact_sha256,
                    repo_commit,
                    note,
                })
            }
            "backed_dispute" => {
                check_exact_keys(
                    map,
                    &["artifact_sha256", "counterexample_span", "note", "type"],
                    line,
                    "kind.backed_dispute",
                )?;
                let artifact_sha256 = match map.get("artifact_sha256") {
                    Some(JsonVal::Null) => None,
                    Some(JsonVal::Str(s)) => {
                        Some(parse_strict_lower_hex32(s, line, "artifact_sha256")?)
                    }
                    _ => {
                        return Err(TrustLedgerError::SchemaError {
                            line,
                            message: "artifact_sha256 must be hex string or null".to_string(),
                        })
                    }
                };
                let counterexample_span = match map.get("counterexample_span") {
                    Some(JsonVal::Null) => None,
                    Some(JsonVal::Arr(arr)) if arr.len() == 2 => {
                        let (JsonVal::UInt(s), JsonVal::UInt(e)) = (&arr[0], &arr[1]) else {
                            return Err(TrustLedgerError::SchemaError {
                                line,
                                message: "counterexample_span elements must be unsigned integers"
                                    .to_string(),
                            });
                        };
                        Some((*s, *e))
                    }
                    _ => {
                        return Err(TrustLedgerError::SchemaError {
                            line,
                            message: "counterexample_span must be [start, end] or null".to_string(),
                        })
                    }
                };
                let note = parse_optional_string(map.get("note"), line, "note")?;
                Ok(Self::BackedDispute {
                    counterexample_span,
                    artifact_sha256,
                    note,
                })
            }
            "lightweight_upvote" => {
                check_exact_keys(map, &["type"], line, "kind.lightweight_upvote")?;
                Ok(Self::LightweightUpvote)
            }
            other => Err(TrustLedgerError::SchemaError {
                line,
                message: format!("unknown kind.type '{other}'"),
            }),
        }
    }
}

/// One immutable hash-chained record in [`TrustLedger`].
#[derive(Clone, Debug, PartialEq)]
pub struct TrustRecord {
    pub version: u32,
    pub epoch: u64,
    pub previous_sha256: [u8; 32],
    pub target: TrustTarget,
    pub actor: ActorIdentity,
    pub kind: TrustEventKind,
    pub record_sha256: [u8; 32],
}

impl TrustRecord {
    /// Create and seal a new [`TrustRecord`] at `epoch` chaining from `previous_sha256`.
    pub fn seal(
        epoch: u64,
        previous_sha256: [u8; 32],
        target: TrustTarget,
        actor: ActorIdentity,
        kind: TrustEventKind,
    ) -> Result<Self, TrustLedgerError> {
        if epoch == 0 {
            return Err(TrustLedgerError::EpochSequenceMismatch {
                index: 0,
                expected: 1,
                actual: 0,
            });
        }
        target.validate(epoch)?;
        actor.validate()?;
        kind.validate(epoch)?;

        let mut rec = Self {
            version: TRUST_LEDGER_VERSION,
            epoch,
            previous_sha256,
            target,
            actor,
            kind,
            record_sha256: ZERO_SHA256,
        };
        rec.record_sha256 = rec.compute_record_sha256();
        Ok(rec)
    }

    fn payload_map(&self) -> BTreeMap<String, JsonVal> {
        let mut m = BTreeMap::new();
        m.insert("actor".to_string(), self.actor.to_json());
        m.insert("epoch".to_string(), JsonVal::UInt(self.epoch));
        m.insert("kind".to_string(), self.kind.to_json());
        m.insert(
            "previous_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.previous_sha256)),
        );
        m.insert("target".to_string(), self.target.to_json());
        m.insert("version".to_string(), JsonVal::UInt(self.version as u64));
        m
    }

    /// Canonical UTF-8 payload string (excluding `record_sha256`) hashed by `compute_record_sha256`.
    pub fn canonical_payload_string(&self) -> String {
        JsonVal::Obj(self.payload_map()).to_json_string()
    }

    /// Recompute the domain-separated 256-bit SHA-256 record digest via hardware-accelerated [`Hasher256`].
    pub fn compute_record_sha256(&self) -> [u8; 32] {
        let payload = self.canonical_payload_string();
        let mut hasher = Hasher256::new();
        hasher.update(TRUST_RECORD_DOMAIN);
        hasher.update(payload.as_bytes());
        hasher.finalize()
    }

    /// Serialize this record to a single deterministic, whitespace-free canonical JSONL line (no trailing `\n`).
    pub fn to_canonical_jsonl_line(&self) -> String {
        let mut m = self.payload_map();
        m.insert(
            "record_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.record_sha256)),
        );
        JsonVal::Obj(m).to_json_string()
    }

    pub fn to_json(&self) -> JsonVal {
        let mut m = self.payload_map();
        m.insert(
            "record_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.record_sha256)),
        );
        JsonVal::Obj(m)
    }

    pub fn from_json(val: &JsonVal, line: usize) -> Result<Self, TrustLedgerError> {
        let map = val.as_obj().ok_or_else(|| TrustLedgerError::SchemaError {
            line,
            message: "record must be a JSON object".to_string(),
        })?;
        check_exact_keys(
            map,
            &[
                "actor",
                "epoch",
                "kind",
                "previous_sha256",
                "record_sha256",
                "target",
                "version",
            ],
            line,
            "record",
        )?;

        let version_u64 = match map.get("version") {
            Some(JsonVal::UInt(u)) => *u,
            _ => {
                return Err(TrustLedgerError::SchemaError {
                    line,
                    message: "record.version must be an unsigned integer".to_string(),
                })
            }
        };
        let version = u32::try_from(version_u64).map_err(|_| TrustLedgerError::SchemaError {
            line,
            message: "record.version exceeds u32".to_string(),
        })?;
        let epoch = match map.get("epoch") {
            Some(JsonVal::UInt(u)) => *u,
            _ => {
                return Err(TrustLedgerError::SchemaError {
                    line,
                    message: "record.epoch must be an unsigned integer".to_string(),
                })
            }
        };
        let prev_hex = map
            .get("previous_sha256")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "record.previous_sha256 must be a hex string".to_string(),
            })?;
        let previous_sha256 = parse_strict_lower_hex32(prev_hex, line, "previous_sha256")?;

        let rec_hex = map
            .get("record_sha256")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| TrustLedgerError::SchemaError {
                line,
                message: "record.record_sha256 must be a hex string".to_string(),
            })?;
        let record_sha256 = parse_strict_lower_hex32(rec_hex, line, "record_sha256")?;

        let target = TrustTarget::from_json(
            map.get("target")
                .ok_or_else(|| TrustLedgerError::SchemaError {
                    line,
                    message: "missing target".to_string(),
                })?,
            line,
        )?;
        let actor = ActorIdentity::from_json(
            map.get("actor")
                .ok_or_else(|| TrustLedgerError::SchemaError {
                    line,
                    message: "missing actor".to_string(),
                })?,
            line,
        )?;
        let kind = TrustEventKind::from_json(
            map.get("kind")
                .ok_or_else(|| TrustLedgerError::SchemaError {
                    line,
                    message: "missing kind".to_string(),
                })?,
            line,
        )?;

        Ok(Self {
            version,
            epoch,
            previous_sha256,
            target,
            actor,
            kind,
            record_sha256,
        })
    }
}

// ---------------------------------------------------------------------------
// Claim verification state (`evaluate_claim_state`)
// ---------------------------------------------------------------------------

/// Point-in-time verification state of `(occ_id, scope)` evaluated against
/// `current_context_sha256`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimVerificationState {
    pub occ_id: OccId,
    pub scope: String,
    pub current_context_sha256: [u8; 32],
    /// Latest deterministic receipt matching `current_context_sha256`, if any.
    pub active_receipt: Option<DeterministicReceiptKind>,
    /// True if historical verification/endorsement events exist for an older
    /// `context_sha256 != current_context_sha256` without fresh verification on
    /// `current_context_sha256`.
    pub stale_context: bool,
    /// Number of matching records bound to a different `context_sha256`.
    pub stale_record_count: usize,
    /// Number of matching records bound to `current_context_sha256`.
    pub active_record_count: usize,
    /// True if an active `Refuted` receipt or unresolved Tier-2 `BackedDispute`
    /// is bound to `current_context_sha256`.
    pub refuted_or_disputed: bool,
    /// True iff `current_context_sha256` has an active positive Tier-1 receipt
    /// (`FormalPass` or `Reproduced`), `!stale_context`, and `!refuted_or_disputed`.
    pub proof_eligible: bool,
}

// ---------------------------------------------------------------------------
// Append-only TrustLedger
// ---------------------------------------------------------------------------

/// Append-only, canonical JSONL hash-chained ledger of research verification
/// receipts, peer-review baselines, backed endorsements/disputes, and upvotes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrustLedger {
    records: Vec<TrustRecord>,
}

impl TrustLedger {
    /// Construct an empty genesis [`TrustLedger`].
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    /// Construct a [`TrustLedger`] from raw records without skipping verification:
    /// runs full $O(N)$ [`Self::verify_chain`] before returning.
    pub fn from_records(records: Vec<TrustRecord>) -> Result<Self, TrustLedgerError> {
        let ledger = Self { records };
        ledger.verify_chain()?;
        Ok(ledger)
    }

    /// Construct an unverified [`TrustLedger`] from raw records (for tamper-detection testing).
    pub fn from_records_unchecked(records: Vec<TrustRecord>) -> Self {
        Self { records }
    }

    /// Immutable slice of all records in epoch order (`1..=N`).
    pub fn records(&self) -> &[TrustRecord] {
        &self.records
    }

    /// Mutable access to records (intended for adversarial unit/integration tamper tests;
    /// any mutation invalidates [`Self::verify_chain`]).
    pub fn records_mut(&mut self) -> &mut [TrustRecord] {
        &mut self.records
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Latest epoch (`0` if empty, `N` otherwise).
    pub fn head_epoch(&self) -> u64 {
        self.records.last().map(|r| r.epoch).unwrap_or(0)
    }

    /// Cryptographic chain tip digest (`[0u8; 32]` if empty, `records.last().record_sha256` otherwise).
    pub fn head_sha256(&self) -> [u8; 32] {
        self.records
            .last()
            .map(|r| r.record_sha256)
            .unwrap_or(GENESIS_PREV_SHA256)
    }

    /// Append a new event to the ledger, chaining from the current verified tip.
    pub fn append(
        &mut self,
        target: TrustTarget,
        actor: ActorIdentity,
        kind: TrustEventKind,
    ) -> Result<&TrustRecord, TrustLedgerError> {
        let next_epoch = (self.records.len() as u64) + 1;
        let prev_hash = self.head_sha256();
        let rec = TrustRecord::seal(next_epoch, prev_hash, target, actor, kind)?;
        self.records.push(rec);
        Ok(self.records.last().expect("just pushed"))
    }

    /// Execute a full $O(N)$ cryptographic and structural audit of the hash chain.
    /// Fails closed on any byte modification, deleted/reordered epoch, zeroed
    /// receipt/endorsement digest, or broken `previous_sha256` link.
    pub fn verify_chain(&self) -> Result<(), TrustLedgerError> {
        let mut expected_prev = GENESIS_PREV_SHA256;
        for (idx, rec) in self.records.iter().enumerate() {
            let expected_epoch = (idx as u64) + 1;
            if rec.epoch != expected_epoch {
                return Err(TrustLedgerError::EpochSequenceMismatch {
                    index: idx,
                    expected: expected_epoch,
                    actual: rec.epoch,
                });
            }
            if rec.version != TRUST_LEDGER_VERSION {
                return Err(TrustLedgerError::UnsupportedVersion {
                    epoch: rec.epoch,
                    version: rec.version,
                });
            }
            if rec.previous_sha256 != expected_prev {
                return Err(TrustLedgerError::BrokenPreviousHashLink {
                    epoch: rec.epoch,
                    expected: expected_prev,
                    actual: rec.previous_sha256,
                });
            }
            rec.target.validate(rec.epoch)?;
            rec.actor.validate()?;
            rec.kind.validate(rec.epoch)?;

            let computed = rec.compute_record_sha256();
            if computed != rec.record_sha256 {
                return Err(TrustLedgerError::RecordHashMismatch {
                    epoch: rec.epoch,
                    expected: computed,
                    actual: rec.record_sha256,
                });
            }
            expected_prev = rec.record_sha256;
        }
        Ok(())
    }

    /// Parse a canonical JSONL string and run full $O(N)$ chain + canonical-byte verification.
    /// Every line must be exact canonical JSONL (rejecting blank interior lines,
    /// injected whitespace, unknown fields, and any single-byte modification).
    pub fn from_jsonl_str(raw: &str) -> Result<Self, TrustLedgerError> {
        if raw.is_empty() {
            return Ok(Self::new());
        }
        let stripped = raw.strip_suffix('\n').unwrap_or(raw);
        if stripped.is_empty() {
            return Err(TrustLedgerError::NonCanonicalJsonl { line: 1 });
        }
        let mut records = Vec::new();
        for (idx, raw_line) in stripped.split('\n').enumerate() {
            let line_no = idx + 1;
            if raw_line.is_empty() || raw_line.ends_with('\r') {
                return Err(TrustLedgerError::NonCanonicalJsonl { line: line_no });
            }
            let line = raw_line;
            let val = parse_json(line).map_err(|e| TrustLedgerError::JsonParse {
                line: line_no,
                message: e,
            })?;
            let rec = TrustRecord::from_json(&val, line_no)?;
            records.push((line_no, line, rec));
        }

        let only_records: Vec<TrustRecord> = records.iter().map(|(_, _, r)| r.clone()).collect();
        let ledger = Self {
            records: only_records,
        };
        // Verify epoch sequence, previous_sha256 links, zero-digest rules, and record_sha256 first,
        // then enforce byte-exact canonical JSONL line representation.
        ledger.verify_chain()?;
        for (line_no, raw_line, rec) in &records {
            if *raw_line != rec.to_canonical_jsonl_line() {
                return Err(TrustLedgerError::NonCanonicalJsonl { line: *line_no });
            }
        }
        Ok(ledger)
    }

    /// Serialize the entire verified ledger to canonical newline-delimited JSONL.
    pub fn to_jsonl_string(&self) -> String {
        let mut out = String::with_capacity(self.records.len() * 256);
        for rec in &self.records {
            out.push_str(&rec.to_canonical_jsonl_line());
            out.push('\n');
        }
        out
    }

    /// Open and verify an existing `.jsonl` ledger file on disk (fail-closed).
    pub fn open_jsonl(path: &Path) -> Result<Self, TrustLedgerError> {
        let raw = fs::read_to_string(path).map_err(|e| TrustLedgerError::Io(e.to_string()))?;
        Self::from_jsonl_str(&raw)
    }

    /// Open and verify an existing `.jsonl` ledger file, or return an empty
    /// genesis ledger if `path` does not exist yet.
    pub fn open_or_create_jsonl(path: &Path) -> Result<Self, TrustLedgerError> {
        if path.exists() {
            Self::open_jsonl(path)
        } else {
            Ok(Self::new())
        }
    }

    /// Verify chain integrity and atomically persist canonical JSONL to `path`.
    pub fn write_jsonl_atomic(&self, path: &Path) -> Result<(), TrustLedgerError> {
        self.verify_chain()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| TrustLedgerError::Io(e.to_string()))?;
            }
        }
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ledger.jsonl");
        static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_name = format!(".{file_name}.tmp.{}.{nanos}.{seq}", std::process::id());
        let tmp_path = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(tmp_name),
            _ => std::path::PathBuf::from(tmp_name),
        };

        let payload = self.to_jsonl_string();
        let write_res = (|| -> std::io::Result<()> {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(payload.as_bytes())?;
            f.sync_all()?;
            drop(f);
            let mut ren_attempt = 0u32;
            loop {
                match fs::rename(&tmp_path, path) {
                    Ok(()) => break,
                    Err(e) if cfg!(windows) && e.kind() == std::io::ErrorKind::PermissionDenied && ren_attempt < 25 => {
                        ren_attempt += 1;
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(TrustLedgerError::Io(err.to_string()));
        }
        Ok(())
    }

    /// Evaluate the verification state of `(occ_id, scope)` against `current_context_sha256`.
    ///
    /// Automatically flags `stale_context = true` and revokes active `proof_eligible`
    /// whenever historical receipts/endorsements exist on an older `context_sha256`
    /// that differs from `current_context_sha256` without fresh verification on
    /// `current_context_sha256`.
    ///
    /// Passing `""` or `"*"` for `scope` matches any scope recorded for `occ_id`.
    pub fn evaluate_claim_state(
        &self,
        occ_id: OccId,
        scope: &str,
        current_context_sha256: &[u8; 32],
    ) -> ClaimVerificationState {
        let wildcard_scope = scope.is_empty() || scope == "*";
        let mut resolved_scope = if wildcard_scope {
            DEFAULT_CLAIM_SCOPE.to_string()
        } else {
            scope.to_string()
        };

        let mut stale_record_count = 0usize;
        let mut active_record_count = 0usize;
        let mut has_stale_tier1 = false;
        let mut has_stale_tier2 = false;
        let mut has_active_tier1 = false;
        let mut has_active_tier2 = false;

        // Dedup active Tier-1 receipts by (principal, plan_sha256): latest wins.
        let mut active_receipts_by_plan: BTreeMap<(String, [u8; 32]), DeterministicReceiptKind> =
            BTreeMap::new();
        let mut latest_active_receipt: Option<DeterministicReceiptKind> = None;

        // Dedup active Tier-2 votes by principal: latest wins (`true` = dispute, `false` = endorse).
        let mut active_tier2_disputes: BTreeMap<String, bool> = BTreeMap::new();

        for rec in &self.records {
            let TrustTarget::ClaimOccurrences {
                occ_ids,
                scope: rec_scope,
                context_sha256,
            } = &rec.target
            else {
                continue;
            };
            if !wildcard_scope && rec_scope != scope {
                continue;
            }
            if occ_ids.binary_search(&occ_id).is_err() {
                continue;
            }
            if wildcard_scope {
                resolved_scope = rec_scope.clone();
            }

            if context_sha256 != current_context_sha256 {
                stale_record_count += 1;
                match &rec.kind {
                    TrustEventKind::DeterministicReceipt { .. } => has_stale_tier1 = true,
                    TrustEventKind::BackedEndorsement { .. }
                    | TrustEventKind::BackedDispute { .. }
                    | TrustEventKind::PeerReviewBaseline { .. } => has_stale_tier2 = true,
                    TrustEventKind::LightweightUpvote => {}
                }
                continue;
            }

            active_record_count += 1;
            let principal = rec.actor.canonical_principal_key();
            match &rec.kind {
                TrustEventKind::DeterministicReceipt {
                    kind, plan_sha256, ..
                } => {
                    has_active_tier1 = true;
                    latest_active_receipt = Some(*kind);
                    active_receipts_by_plan.insert((principal, *plan_sha256), *kind);
                }
                TrustEventKind::BackedEndorsement { .. } => {
                    has_active_tier2 = true;
                    active_tier2_disputes.insert(principal, false);
                }
                TrustEventKind::BackedDispute { .. } => {
                    has_active_tier2 = true;
                    active_tier2_disputes.insert(principal, true);
                }
                TrustEventKind::PeerReviewBaseline { .. } => {
                    has_active_tier2 = true;
                }
                TrustEventKind::LightweightUpvote => {}
            }
        }

        let stale_context = (has_stale_tier1 && !has_active_tier1)
            || (has_stale_tier2 && !has_active_tier1 && !has_active_tier2);

        let mut has_positive_receipt = false;
        let mut has_refuted_receipt = false;
        for kind in active_receipts_by_plan.values() {
            match kind {
                DeterministicReceiptKind::FormalPass | DeterministicReceiptKind::Reproduced => {
                    has_positive_receipt = true;
                }
                DeterministicReceiptKind::Refuted => {
                    has_refuted_receipt = true;
                }
                DeterministicReceiptKind::CheckFailed => {}
            }
        }
        let has_unresolved_dispute = active_tier2_disputes.values().any(|&is_disp| is_disp);
        let refuted_or_disputed = has_refuted_receipt || has_unresolved_dispute;
        let proof_eligible = has_positive_receipt && !stale_context && !refuted_or_disputed;

        ClaimVerificationState {
            occ_id,
            scope: resolved_scope,
            current_context_sha256: *current_context_sha256,
            active_receipt: latest_active_receipt,
            stale_context,
            stale_record_count,
            active_record_count,
            refuted_or_disputed,
            proof_eligible,
        }
    }
}

/// Deterministic helper computing a premise-closure `context_sha256` from
/// ordered `(occ_id, statement_or_digest)` pairs using hardware SHA-NI [`Hasher256`].
pub fn compute_premise_closure_sha256(premises: &[(OccId, &str)]) -> [u8; 32] {
    if premises.is_empty() {
        return hash256(b"BABELEA-GENIUS-PREMISE-CLOSURE-V1\0EMPTY");
    }
    let mut sorted: Vec<(OccId, &str)> = premises.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    let mut h = Hasher256::new();
    h.update(b"BABELEA-GENIUS-PREMISE-CLOSURE-V1\0");
    for (occ_id, text) in sorted {
        h.update(&occ_id.to_le_bytes());
        h.update(&(text.len() as u64).to_le_bytes());
        h.update(text.as_bytes());
    }
    h.finalize()
}

// ---------------------------------------------------------------------------
// Internal canonical JSON schema helpers
// ---------------------------------------------------------------------------

fn check_exact_keys(
    map: &BTreeMap<String, JsonVal>,
    expected_sorted: &[&str],
    line: usize,
    ctx: &str,
) -> Result<(), TrustLedgerError> {
    if map.len() != expected_sorted.len() {
        return Err(TrustLedgerError::SchemaError {
            line,
            message: format!(
                "{ctx} expected {} fields ({:?}), got {} fields",
                expected_sorted.len(),
                expected_sorted,
                map.len()
            ),
        });
    }
    for (actual, expected) in map.keys().zip(expected_sorted.iter()) {
        if actual != expected {
            return Err(TrustLedgerError::SchemaError {
                line,
                message: format!("{ctx} unexpected or missing field: got '{actual}', expected '{expected}'"),
            });
        }
    }
    Ok(())
}

fn parse_strict_lower_hex32(
    hex: &str,
    line: usize,
    field: &str,
) -> Result<[u8; 32], TrustLedgerError> {
    if hex.len() != 64
        || !hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(TrustLedgerError::SchemaError {
            line,
            message: format!("{field} must be 64 lowercase hex characters"),
        });
    }
    hex_decode_32(hex).map_err(|e| TrustLedgerError::SchemaError {
        line,
        message: format!("invalid {field}: {e}"),
    })
}

fn parse_strict_json_number(
    val: Option<&JsonVal>,
    line: usize,
    field: &str,
) -> Result<f64, TrustLedgerError> {
    match val {
        Some(JsonVal::UInt(u)) => Ok(*u as f64),
        Some(JsonVal::Num(n)) if n.is_finite() => Ok(*n),
        _ => Err(TrustLedgerError::SchemaError {
            line,
            message: format!("{field} must be a finite JSON number"),
        }),
    }
}

fn parse_optional_string(
    val: Option<&JsonVal>,
    line: usize,
    field: &str,
) -> Result<Option<String>, TrustLedgerError> {
    match val {
        Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Str(s)) => Ok(Some(s.clone())),
        _ => Err(TrustLedgerError::SchemaError {
            line,
            message: format!("{field} must be string or null"),
        }),
    }
}


/// Exclusive advisory lockfile guard serializing concurrent multi-process appends to a `.jsonl` ledger.
pub struct LedgerFileLock {
    lock_path: std::path::PathBuf,
}

impl LedgerFileLock {
    pub fn acquire(ledger_path: &Path) -> Result<Self, TrustLedgerError> {
        if let Some(parent) = ledger_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| TrustLedgerError::Io(e.to_string()))?;
            }
        }
        let fname = ledger_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("ledger.jsonl");
        let lock_name = format!(".{fname}.lock");
        let lock_path = match ledger_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(lock_name),
            _ => std::path::PathBuf::from(lock_name),
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(mut f) => {
                    let _ = write!(f, "{}", std::process::id());
                    return Ok(Self { lock_path });
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::AlreadyExists
                        || (cfg!(windows) && e.kind() == std::io::ErrorKind::PermissionDenied) =>
                {
                    if std::time::Instant::now() >= deadline {
                        return Err(TrustLedgerError::Io(format!(
                            "timed out acquiring exclusive ledger lock {}",
                            lock_path.display()
                        )));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Err(e) => return Err(TrustLedgerError::Io(e.to_string())),
            }
        }
    }
}

impl Drop for LedgerFileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}
