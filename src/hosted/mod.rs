//! Phase G5 (Issues #18, #19, #20, #21): Hosted Babelea-Genius Server Platform.
//!
//! Zero-dependency hosted server layer extending `babelea` with:
//! - [`gateway`]: Bounded-threadpool HTTP/1.1 & Streamable MCP gateway over read-only
//!   multi-shard [`crate::overlay::OverlayEngine`] readers (`GET /healthz`, `POST /mcp`).
//! - [`auth`]: Pure-Rust RFC 2104 HMAC-SHA256, constant-time `ct_eq_32`, and
//!   [`SignedActorToken`] `Bearer` researcher authentication for GitHub / ORCID / OpenReview.
//! - [`votes`]: Idempotent verification-backed `BackedEndorsement`, `BackedDispute`, and
//!   `Upvote` store (`POST /v1/votes`, `DELETE /v1/votes`).
//! - [`api`]: Token-bucket rate limiter (`429` + `Retry-After`), SHA-256 hash-chained
//!   tamper-evident [`AuditLog`] (`verify_audit_chain()`), admin Tier-1 receipt append
//!   (`POST /v1/admin/receipts`), 1-request paper trust aggregation
//!   (`GET /v1/papers/<paper_id>/trust`), and Shields.io claim badges
//!   (`GET /v1/claims/<occ_id>/badge`).

pub mod api;
pub mod auth;
pub mod gateway;
pub mod votes;

pub use api::{
    verify_audit_chain, AdminReceiptSubmission, AuditChainError, AuditEntry, AuditLog,
    AuditVerifyReport, PeerReviewBaseline, RateLimitConfig, RateLimitDecision, ShieldsBadge,
    Tier1Receipt, Tier1ReceiptKind, TokenBucketRateLimiter, TrustRegistry,
};
pub use auth::{
    base64url_decode, base64url_encode, ct_eq_32, hmac_sha256, verify_hmac_sha256, ActorClaims,
    AuthError, AuthProvider, SignedActorToken,
};
pub use gateway::{
    compute_engine_shard_sha256, percent_decode, GatewayConfig, HostedGateway, HostedShard,
    HostedState, SnapshotGeneration,
};
pub use votes::{
    parse_nonzero_sha256, StoredVote, VoteKey, VoteKind, VotePayload, VoteStore, VoteTarget,
    VoteUpsertOutcome, VoteValidationError,
};
