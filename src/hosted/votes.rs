//! Issue #20: Verification-Backed Upvote & Dispute Submission Store (`src/hosted/votes.rs`).
//!
//! Enforces strict structural requirements for academic verification signals:
//! - [`VotePayload::BackedEndorsement`]: requires non-zero 64-hex `artifact_sha256` AND
//!   non-empty `repo_or_log_ref`.
//! - [`VotePayload::BackedDispute`]: requires non-empty `counterexample_note` (plus optional
//!   `counterexample_span` and non-zero `artifact_sha256`).
//! - [`VotePayload::Upvote`]: lightweight Tier-3 bookmark / community trend signal.
//!
//! Guarantees strict **idempotency per `(provider, principal_id, target)`**: updating a vote
//! replaces the researcher's prior vote on the same target rather than double-counting, and
//! `DELETE /v1/votes` revokes it cleanly.

use crate::hosted::auth::{ActorClaims, AuthProvider};
use crate::serve::bproof::{hex_decode_32, hex_encode_32, Hasher256};
use crate::serve::JsonVal;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Maximum identifier length for `paper_id` and `occ_id`.
pub const MAX_TARGET_ID_BYTES: usize = 256;

/// Maximum length for notes, repository references, and span descriptors.
pub const MAX_VOTE_TEXT_BYTES: usize = 4096;

/// Target of a verification vote: either a whole paper (`arXiv:2503.12345v2`) or a specific
/// claim/theorem/table occurrence (`(paper_id, occ_id)`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VoteTarget {
    pub paper_id: String,
    pub occ_id: Option<String>,
}

impl VoteTarget {
    pub fn paper(paper_id: impl Into<String>) -> Result<Self, VoteValidationError> {
        Self::new(paper_id.into(), None)
    }

    pub fn claim(
        paper_id: impl Into<String>,
        occ_id: impl Into<String>,
    ) -> Result<Self, VoteValidationError> {
        Self::new(paper_id.into(), Some(occ_id.into()))
    }

    pub fn new(paper_id: String, occ_id: Option<String>) -> Result<Self, VoteValidationError> {
        let p = paper_id.trim();
        if p.is_empty() || p.len() > MAX_TARGET_ID_BYTES || p.chars().any(char::is_control) {
            return Err(VoteValidationError::InvalidTarget(
                "paper_id must be non-empty (<=256 bytes) without control characters".to_string(),
            ));
        }
        let norm_occ = match occ_id {
            None => None,
            Some(raw_o) => {
                let o = raw_o.trim();
                if o.is_empty() {
                    None
                } else if o.len() > MAX_TARGET_ID_BYTES || o.chars().any(char::is_control) {
                    return Err(VoteValidationError::InvalidTarget(
                        "occ_id must be <=256 bytes without control characters".to_string(),
                    ));
                } else {
                    Some(o.to_string())
                }
            }
        };
        Ok(Self {
            paper_id: p.to_string(),
            occ_id: norm_occ,
        })
    }

    /// Canonical audit-log target representation (`"paper:<id>"` or `"claim:<paper_id>#<occ_id>"`).
    pub fn canonical_key(&self) -> String {
        match &self.occ_id {
            Some(occ) => format!("claim:{}#{occ}", self.paper_id),
            None => format!("paper:{}", self.paper_id),
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert(
            "paper_id".to_string(),
            JsonVal::Str(self.paper_id.clone()),
        );
        map.insert(
            "occ_id".to_string(),
            match &self.occ_id {
                Some(o) => JsonVal::Str(o.clone()),
                None => JsonVal::Null,
            },
        );
        JsonVal::Obj(map)
    }

    pub fn from_json(body: &JsonVal) -> Result<Self, VoteValidationError> {
        // Support either top-level `{ "paper_id": ..., "occ_id": ... }` or nested `"target": { ... }`.
        let container = body.get("target").unwrap_or(body);
        let paper_id = container
            .get("paper_id")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| {
                VoteValidationError::InvalidTarget(
                    "missing required string 'paper_id'".to_string(),
                )
            })?
            .to_string();
        let occ_id = match container.get("occ_id") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Str(s)) => Some(s.clone()),
            Some(_) => {
                return Err(VoteValidationError::InvalidTarget(
                    "'occ_id' must be a string or null".to_string(),
                ))
            }
        };
        Self::new(paper_id, occ_id)
    }
}

/// Discriminant of the 3 hosted verification vote classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoteKind {
    BackedEndorsement,
    BackedDispute,
    Upvote,
}

impl VoteKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            VoteKind::BackedEndorsement => "BackedEndorsement",
            VoteKind::BackedDispute => "BackedDispute",
            VoteKind::Upvote => "Upvote",
        }
    }

    pub fn audit_action(&self) -> &'static str {
        match self {
            VoteKind::BackedEndorsement => "vote.backed_endorsement",
            VoteKind::BackedDispute => "vote.backed_dispute",
            VoteKind::Upvote => "vote.upvote",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("BackedEndorsement")
            || s.eq_ignore_ascii_case("backed_endorsement")
            || s.eq_ignore_ascii_case("endorsement")
        {
            Some(VoteKind::BackedEndorsement)
        } else if s.eq_ignore_ascii_case("BackedDispute")
            || s.eq_ignore_ascii_case("backed_dispute")
            || s.eq_ignore_ascii_case("dispute")
        {
            Some(VoteKind::BackedDispute)
        } else if s.eq_ignore_ascii_case("Upvote") || s.eq_ignore_ascii_case("upvote") {
            Some(VoteKind::Upvote)
        } else {
            None
        }
    }
}

/// Validated verification-backed vote payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VotePayload {
    BackedEndorsement {
        artifact_sha256: [u8; 32],
        repo_or_log_ref: String,
        note: Option<String>,
    },
    BackedDispute {
        counterexample_note: String,
        counterexample_span: Option<String>,
        artifact_sha256: Option<[u8; 32]>,
    },
    Upvote,
}

impl VotePayload {
    pub fn kind(&self) -> VoteKind {
        match self {
            VotePayload::BackedEndorsement { .. } => VoteKind::BackedEndorsement,
            VotePayload::BackedDispute { .. } => VoteKind::BackedDispute,
            VotePayload::Upvote => VoteKind::Upvote,
        }
    }

    pub fn from_json(body: &JsonVal) -> Result<Self, VoteValidationError> {
        let kind_raw = body
            .get("kind")
            .or_else(|| body.get("vote_type"))
            .or_else(|| body.get("type"))
            .and_then(JsonVal::as_str)
            .ok_or(VoteValidationError::MissingField(
                "missing vote 'kind' (expected BackedEndorsement, BackedDispute, or Upvote)",
            ))?;
        let Some(kind) = VoteKind::parse(kind_raw) else {
            return Err(VoteValidationError::UnknownVoteKind(kind_raw.to_string()));
        };

        match kind {
            VoteKind::BackedEndorsement => {
                let artifact_hex = body
                    .get("artifact_sha256")
                    .and_then(JsonVal::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or(VoteValidationError::MissingField(
                        "BackedEndorsement requires non-zero 64-hex 'artifact_sha256'",
                    ))?;
                let artifact_sha256 = parse_nonzero_sha256(artifact_hex)?;

                let repo_ref = body
                    .get("repo_or_log_ref")
                    .and_then(JsonVal::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or(VoteValidationError::MissingField(
                        "BackedEndorsement requires non-empty 'repo_or_log_ref'",
                    ))?;
                validate_text_len(repo_ref, "repo_or_log_ref")?;

                let note = parse_optional_text(body, "note")?;
                Ok(VotePayload::BackedEndorsement {
                    artifact_sha256,
                    repo_or_log_ref: repo_ref.to_string(),
                    note,
                })
            }
            VoteKind::BackedDispute => {
                let note = body
                    .get("counterexample_note")
                    .and_then(JsonVal::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or(VoteValidationError::MissingField(
                        "BackedDispute requires non-empty 'counterexample_note'",
                    ))?;
                validate_text_len(note, "counterexample_note")?;

                let counterexample_span = match body.get("counterexample_span") {
                    None | Some(JsonVal::Null) => None,
                    Some(JsonVal::Str(s)) => {
                        let t = s.trim();
                        if t.is_empty() {
                            None
                        } else {
                            validate_text_len(t, "counterexample_span")?;
                            Some(t.to_string())
                        }
                    }
                    Some(obj @ JsonVal::Obj(_)) => {
                        let start = obj.get("start").and_then(JsonVal::as_u64);
                        let end = obj.get("end").and_then(JsonVal::as_u64);
                        match (start, end) {
                            (Some(s), Some(e)) if e >= s => Some(format!("{s}..{e}")),
                            _ => {
                                return Err(VoteValidationError::InvalidSpan(
                                    "counterexample_span object requires valid integer start <= end"
                                        .to_string(),
                                ))
                            }
                        }
                    }
                    Some(_) => {
                        return Err(VoteValidationError::InvalidSpan(
                            "counterexample_span must be string, {start,end} object, or null"
                                .to_string(),
                        ))
                    }
                };

                let artifact_sha256 = match body.get("artifact_sha256") {
                    None | Some(JsonVal::Null) => None,
                    Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
                    Some(JsonVal::Str(s)) => Some(parse_nonzero_sha256(s.trim())?),
                    Some(_) => {
                        return Err(VoteValidationError::InvalidArtifactHash(
                            "artifact_sha256 must be a 64-hex string".to_string(),
                        ))
                    }
                };

                Ok(VotePayload::BackedDispute {
                    counterexample_note: note.to_string(),
                    counterexample_span,
                    artifact_sha256,
                })
            }
            VoteKind::Upvote => Ok(VotePayload::Upvote),
        }
    }

    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert(
            "kind".to_string(),
            JsonVal::Str(self.kind().as_str().to_string()),
        );
        match self {
            VotePayload::BackedEndorsement {
                artifact_sha256,
                repo_or_log_ref,
                note,
            } => {
                map.insert(
                    "artifact_sha256".to_string(),
                    JsonVal::Str(hex_encode_32(artifact_sha256)),
                );
                map.insert(
                    "repo_or_log_ref".to_string(),
                    JsonVal::Str(repo_or_log_ref.clone()),
                );
                if let Some(n) = note {
                    map.insert("note".to_string(), JsonVal::Str(n.clone()));
                }
            }
            VotePayload::BackedDispute {
                counterexample_note,
                counterexample_span,
                artifact_sha256,
            } => {
                map.insert(
                    "counterexample_note".to_string(),
                    JsonVal::Str(counterexample_note.clone()),
                );
                map.insert(
                    "counterexample_span".to_string(),
                    match counterexample_span {
                        Some(sp) => JsonVal::Str(sp.clone()),
                        None => JsonVal::Null,
                    },
                );
                map.insert(
                    "artifact_sha256".to_string(),
                    match artifact_sha256 {
                        Some(h) => JsonVal::Str(hex_encode_32(h)),
                        None => JsonVal::Null,
                    },
                );
            }
            VotePayload::Upvote => {}
        }
        JsonVal::Obj(map)
    }
}

pub fn parse_nonzero_sha256(hex_str: &str) -> Result<[u8; 32], VoteValidationError> {
    let decoded = hex_decode_32(hex_str).map_err(|_| {
        VoteValidationError::InvalidArtifactHash(
            "expected 64-character hexadecimal SHA-256 digest".to_string(),
        )
    })?;
    if decoded == [0u8; 32] {
        return Err(VoteValidationError::InvalidArtifactHash(
            "artifact_sha256 must be non-zero".to_string(),
        ));
    }
    Ok(decoded)
}

fn validate_text_len(val: &str, field: &'static str) -> Result<(), VoteValidationError> {
    if val.len() > MAX_VOTE_TEXT_BYTES || val.contains('\0') {
        return Err(VoteValidationError::TextTooLong(field));
    }
    Ok(())
}

fn parse_optional_text(
    body: &JsonVal,
    field: &'static str,
) -> Result<Option<String>, VoteValidationError> {
    match body.get(field) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Str(s)) => {
            let t = s.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                validate_text_len(t, field)?;
                Ok(Some(t.to_string()))
            }
        }
        Some(_) => Err(VoteValidationError::InvalidTarget(format!(
            "field '{field}' must be string or null"
        ))),
    }
}

/// Validation errors returned as `400 Bad Request`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoteValidationError {
    MissingField(&'static str),
    UnknownVoteKind(String),
    InvalidTarget(String),
    InvalidArtifactHash(String),
    InvalidSpan(String),
    TextTooLong(&'static str),
}

impl fmt::Display for VoteValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VoteValidationError::MissingField(msg) => write!(f, "{msg}"),
            VoteValidationError::UnknownVoteKind(k) => write!(f, "unknown vote kind '{k}'"),
            VoteValidationError::InvalidTarget(msg) => write!(f, "invalid vote target: {msg}"),
            VoteValidationError::InvalidArtifactHash(msg) => {
                write!(f, "invalid artifact_sha256: {msg}")
            }
            VoteValidationError::InvalidSpan(msg) => write!(f, "invalid span: {msg}"),
            VoteValidationError::TextTooLong(field) => {
                write!(f, "field '{field}' exceeds maximum allowed length")
            }
        }
    }
}

impl std::error::Error for VoteValidationError {}

/// Canonical stored vote bound to an authenticated researcher and target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredVote {
    pub provider: AuthProvider,
    pub principal_id: String,
    pub display_handle: String,
    pub verified_org: Option<String>,
    pub target: VoteTarget,
    pub payload: VotePayload,
    pub updated_at_unix: u64,
}

impl StoredVote {
    pub fn canonical_actor(&self) -> String {
        format!("{}:{}", self.provider.as_str(), self.principal_id)
    }

    /// Domain-separated SHA-256 digest of this vote record for audit chaining.
    pub fn record_sha256(&self) -> [u8; 32] {
        let mut h = Hasher256::new();
        h.update(b"BABELEA-GENIUS-VOTE-V1\0");
        h.update(self.provider.as_str().as_bytes());
        h.update(b"\0");
        h.update(self.principal_id.as_bytes());
        h.update(b"\0");
        h.update(self.target.canonical_key().as_bytes());
        h.update(b"\0");
        h.update(&self.updated_at_unix.to_le_bytes());
        h.update(self.payload.to_json().to_json_string().as_bytes());
        h.finalize()
    }

    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
        map.insert("actor".to_string(), JsonVal::Str(self.canonical_actor()));
        map.insert(
            "provider".to_string(),
            JsonVal::Str(self.provider.as_str().to_string()),
        );
        map.insert(
            "principal_id".to_string(),
            JsonVal::Str(self.principal_id.clone()),
        );
        map.insert(
            "display_handle".to_string(),
            JsonVal::Str(self.display_handle.clone()),
        );
        map.insert(
            "verified_org".to_string(),
            match &self.verified_org {
                Some(org) => JsonVal::Str(org.clone()),
                None => JsonVal::Null,
            },
        );
        map.insert("target".to_string(), self.target.to_json());
        map.insert("vote".to_string(), self.payload.to_json());
        map.insert(
            "updated_at_unix".to_string(),
            JsonVal::UInt(self.updated_at_unix),
        );
        map.insert(
            "record_sha256".to_string(),
            JsonVal::Str(hex_encode_32(&self.record_sha256())),
        );
        JsonVal::Obj(map)
    }
}

/// Composite primary key enforcing 1 active vote per `(provider, principal_id, target)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VoteKey {
    pub provider: AuthProvider,
    pub principal_id: String,
    pub target: VoteTarget,
}

/// Outcome of an idempotent vote submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoteUpsertOutcome {
    pub created: bool,
    pub replaced_previous: Option<VoteKind>,
    pub vote: StoredVote,
}

/// Indexed, idempotent in-memory store of verification-backed researcher votes.
#[derive(Clone, Debug, Default)]
pub struct VoteStore {
    votes: BTreeMap<VoteKey, StoredVote>,
    by_paper: BTreeMap<String, BTreeSet<VoteKey>>,
    by_occ: BTreeMap<String, BTreeSet<VoteKey>>,
}

impl VoteStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.votes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.votes.is_empty()
    }

    /// Insert or replace the vote for `(claims.provider, claims.principal_id, target)`.
    pub fn upsert_vote(
        &mut self,
        claims: &ActorClaims,
        target: VoteTarget,
        payload: VotePayload,
        now_unix: u64,
    ) -> VoteUpsertOutcome {
        let key = VoteKey {
            provider: claims.provider,
            principal_id: claims.principal_id.clone(),
            target: target.clone(),
        };
        let stored = StoredVote {
            provider: claims.provider,
            principal_id: claims.principal_id.clone(),
            display_handle: claims.display_handle.clone(),
            verified_org: claims.verified_org.clone(),
            target: target.clone(),
            payload,
            updated_at_unix: now_unix,
        };
        let prev = self.votes.insert(key.clone(), stored.clone());
        self.by_paper
            .entry(target.paper_id.clone())
            .or_default()
            .insert(key.clone());
        if let Some(occ) = &target.occ_id {
            self.by_occ.entry(occ.clone()).or_default().insert(key);
        }
        VoteUpsertOutcome {
            created: prev.is_none(),
            replaced_previous: prev.map(|p| p.payload.kind()),
            vote: stored,
        }
    }

    /// Revoke the authenticated researcher's vote on `target`, if present.
    pub fn revoke_vote(&mut self, claims: &ActorClaims, target: &VoteTarget) -> Option<StoredVote> {
        let key = VoteKey {
            provider: claims.provider,
            principal_id: claims.principal_id.clone(),
            target: target.clone(),
        };
        let removed = self.votes.remove(&key)?;
        if let Some(set) = self.by_paper.get_mut(&target.paper_id) {
            set.remove(&key);
            if set.is_empty() {
                self.by_paper.remove(&target.paper_id);
            }
        }
        if let Some(occ) = &target.occ_id {
            if let Some(set) = self.by_occ.get_mut(occ) {
                set.remove(&key);
                if set.is_empty() {
                    self.by_occ.remove(occ);
                }
            }
        }
        Some(removed)
    }

    /// Return all active votes associated with `paper_id` (both paper-level and claim-level).
    pub fn votes_for_paper(&self, paper_id: &str) -> Vec<&StoredVote> {
        let Some(keys) = self.by_paper.get(paper_id) else {
            return Vec::new();
        };
        keys.iter().filter_map(|k| self.votes.get(k)).collect()
    }

    /// Return all active claim-level votes targeting `occ_id`.
    pub fn votes_for_occ(&self, occ_id: &str) -> Vec<&StoredVote> {
        let Some(keys) = self.by_occ.get(occ_id) else {
            return Vec::new();
        };
        keys.iter().filter_map(|k| self.votes.get(k)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::parse_json;

    #[test]
    fn backed_endorsement_requires_nonzero_sha256_and_repo_ref() {
        let missing_hash =
            parse_json(r#"{"kind":"BackedEndorsement","repo_or_log_ref":"https://github.com/x/y"}"#)
                .unwrap();
        assert!(VotePayload::from_json(&missing_hash).is_err());

        let zero_hash = parse_json(
            r#"{"kind":"BackedEndorsement","artifact_sha256":"0000000000000000000000000000000000000000000000000000000000000000","repo_or_log_ref":"https://github.com/x/y"}"#,
        )
        .unwrap();
        assert!(VotePayload::from_json(&zero_hash).is_err());

        let missing_repo = parse_json(
            r#"{"kind":"BackedEndorsement","artifact_sha256":"1111111111111111111111111111111111111111111111111111111111111111"}"#,
        )
        .unwrap();
        assert!(VotePayload::from_json(&missing_repo).is_err());

        let valid = parse_json(
            r#"{"kind":"BackedEndorsement","artifact_sha256":"1111111111111111111111111111111111111111111111111111111111111111","repo_or_log_ref":"https://github.com/org/repro/commit/abc123"}"#,
        )
        .unwrap();
        assert!(matches!(
            VotePayload::from_json(&valid).unwrap(),
            VotePayload::BackedEndorsement { .. }
        ));
    }

    #[test]
    fn vote_store_is_idempotent_per_principal_and_target_and_revokes_cleanly() {
        let mut store = VoteStore::new();
        let alice = ActorClaims::new(
            AuthProvider::GitHub,
            "gh_101",
            "alice",
            None,
            1_700_000_000,
            1_700_010_000,
        );
        let target = VoteTarget::claim("arXiv:2503.12345v2", "thm:1").unwrap();

        let first = store.upsert_vote(&alice, target.clone(), VotePayload::Upvote, 100);
        assert!(first.created);
        assert_eq!(store.len(), 1);

        // Updating from Upvote -> BackedDispute replaces in place without double counting.
        let second = store.upsert_vote(
            &alice,
            target.clone(),
            VotePayload::BackedDispute {
                counterexample_note: "Fails for d=0 boundary case".to_string(),
                counterexample_span: Some("120..185".to_string()),
                artifact_sha256: None,
            },
            200,
        );
        assert!(!second.created);
        assert_eq!(second.replaced_previous, Some(VoteKind::Upvote));
        assert_eq!(store.len(), 1);
        assert_eq!(store.votes_for_paper("arXiv:2503.12345v2").len(), 1);
        assert_eq!(store.votes_for_occ("thm:1").len(), 1);

        let revoked = store.revoke_vote(&alice, &target).unwrap();
        assert_eq!(revoked.payload.kind(), VoteKind::BackedDispute);
        assert!(store.is_empty());
        assert!(store.votes_for_paper("arXiv:2503.12345v2").is_empty());
        assert!(store.votes_for_occ("thm:1").is_empty());
    }
}
