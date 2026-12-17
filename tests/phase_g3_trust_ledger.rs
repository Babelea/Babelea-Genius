//! Phase G3 integration test suite (`#10`, `#11`, `#12`, `#13`):
//! - Issue #11: Canonical JSONL SHA-256 hash-chained `TrustLedger` (reusing hardware
//!   SHA-NI `Hasher256`), $O(N)$ tamper detection (mid-chain byte edit, line deletion,
//!   reordering, zeroed receipt digest rejection), and `stale_context` invalidation.
//! - Issue #12: 3-Tier Sybil-Resistant `TrustSummary` (10,000-bot Tier-3 upvote flood
//!   isolation, per-principal latest-action deduplication, `sqrt(count)` org-domain
//!   damping, and transitive dependency demotion on refuted/disputed theorems).
//! - Issue #13: CLI (`genius-trust-verify`, `genius-trust-inspect`, `genius-endorse`,
//!   `genius-verify-receipt`) + MCP (`babelea_genius_trust_inspect`,
//!   `babelea_genius_endorse`), strict MCP Tier-1 receipt forgery rejection, and
//!   exact CLI <-> MCP `TrustSummary` & `ledger_head_sha256` parity.

use babelea::bpack::{write_bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::serve::bproof::{hash256, hex_encode_32};
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::NaiveTokenizer;
use babelea::trust::{
    compute_premise_closure_sha256, evaluate_batch_with_deps, evaluate_trust_summary,
    ActorIdentity, ActorRole, DeterministicReceiptKind, GeniusTrustTier, OccId, TrustEventKind,
    TrustLedger, TrustLedgerError, TrustRecord, TrustTarget, TRUST_LEDGER_VERSION, ZERO_SHA256,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "babelea_phase_g3_{tag}_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn issue_11_hash_chain_tamper_detection_mid_chain_edit_deletion_reorder_and_zero_digest() {
    let ctx1 = hash256(b"premise-closure-thm1");
    let plan1 = hash256(b"lean4-kernel-check-v4.14");
    let art1 = hash256(b"lean4-olean-artifact-thm1");
    let art_end = hash256(b"repro-benchmark-log-v1");

    let mut ledger = TrustLedger::new();
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![101], "theorem", ctx1).unwrap(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::FormalPass,
                plan_sha256: plan1,
                artifact_sha256: art1,
            },
        )
        .unwrap();
    ledger
        .append(
            TrustTarget::paper("openreview:ICLR2026_abc123").unwrap(),
            ActorIdentity::new(
                "openreview",
                "AnonReviewer4",
                None,
                ActorRole::PeerReviewer,
            )
            .unwrap(),
            TrustEventKind::PeerReviewBaseline {
                venue: "ICLR.cc/2026/Conference".to_string(),
                rating: 8.0,
                confidence: 4.0,
                decision: "Accept (Spotlight)".to_string(),
                review_url: Some("https://openreview.net/forum?id=abc123".to_string()),
            },
        )
        .unwrap();
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![101], "theorem", ctx1).unwrap(),
            ActorIdentity::new(
                "github",
                "alice",
                Some("mit.edu".to_string()),
                ActorRole::Researcher,
            )
            .unwrap(),
            TrustEventKind::BackedEndorsement {
                artifact_sha256: art_end,
                repo_commit: Some("4d1a01b".to_string()),
                note: Some("Verified Lean 4.14 build cleanly".to_string()),
            },
        )
        .unwrap();
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![101], "theorem", ctx1).unwrap(),
            ActorIdentity::new("github", "reader42", None, ActorRole::Community).unwrap(),
            TrustEventKind::LightweightUpvote,
        )
        .unwrap();

    assert_eq!(ledger.len(), 4);
    assert_eq!(ledger.head_epoch(), 4);
    ledger.verify_chain().expect("clean 4-epoch chain must verify");

    let jsonl = ledger.to_jsonl_string();
    let reloaded = TrustLedger::from_jsonl_str(&jsonl).expect("canonical JSONL round-trip");
    assert_eq!(reloaded, ledger);
    assert_eq!(reloaded.head_sha256(), ledger.head_sha256());

    // 1. Mid-chain single-byte edit in JSONL must fail closed.
    let tampered_mid = jsonl.replacen("Verified Lean 4.14", "Verified Lean 4.15", 1);
    assert_ne!(tampered_mid, jsonl);
    let err_mid = TrustLedger::from_jsonl_str(&tampered_mid).unwrap_err();
    assert!(
        matches!(err_mid, TrustLedgerError::RecordHashMismatch { epoch: 3, .. }),
        "expected RecordHashMismatch at epoch 3, got {err_mid:?}"
    );

    // 2. Non-canonical whitespace injection without changing semantic JSON values must fail closed.
    let lines: Vec<&str> = jsonl.lines().collect();
    let mut ws_lines: Vec<String> = lines.iter().map(|s| (*s).to_string()).collect();
    ws_lines[1] = format!(" {}", ws_lines[1]);
    let ws_tampered = format!("{}\n", ws_lines.join("\n"));
    let err_ws = TrustLedger::from_jsonl_str(&ws_tampered).unwrap_err();
    assert!(
        matches!(err_ws, TrustLedgerError::NonCanonicalJsonl { line: 2 }),
        "expected NonCanonicalJsonl at line 2, got {err_ws:?}"
    );

    // 3. Mid-chain line deletion (deleting epoch 2) must fail closed.
    let deleted_line2 = format!("{}\n{}\n{}\n", lines[0], lines[2], lines[3]);
    let err_del = TrustLedger::from_jsonl_str(&deleted_line2).unwrap_err();
    assert!(
        matches!(
            err_del,
            TrustLedgerError::EpochSequenceMismatch {
                index: 1,
                expected: 2,
                actual: 3
            }
        ),
        "expected EpochSequenceMismatch on deleted line, got {err_del:?}"
    );

    // 4. Epoch reordering / broken previous_sha256 link must fail closed.
    let mut broken_records = ledger.records().to_vec();
    broken_records[2].previous_sha256[0] ^= 0xff;
    broken_records[2].record_sha256 = broken_records[2].compute_record_sha256();
    let broken_ledger = TrustLedger::from_records_unchecked(broken_records);
    let err_link = broken_ledger.verify_chain().unwrap_err();
    assert!(
        matches!(
            err_link,
            TrustLedgerError::BrokenPreviousHashLink { epoch: 3, .. }
        ),
        "expected BrokenPreviousHashLink at epoch 3, got {err_link:?}"
    );

    // 5. Zeroed digest rejection on DeterministicReceipt (both plan_sha256 and artifact_sha256)
    //    and BackedEndorsement, both at append time and inside verify_chain().
    let target = TrustTarget::claim_occurrences(vec![102], "theorem", ctx1).unwrap();
    let err_zero_art = ledger
        .append(
            target.clone(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::Reproduced,
                plan_sha256: plan1,
                artifact_sha256: ZERO_SHA256,
            },
        )
        .unwrap_err();
    assert_eq!(
        err_zero_art,
        TrustLedgerError::ZeroDigest {
            epoch: 5,
            field: "artifact_sha256"
        }
    );

    let err_zero_plan = ledger
        .append(
            target.clone(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::FormalPass,
                plan_sha256: ZERO_SHA256,
                artifact_sha256: art1,
            },
        )
        .unwrap_err();
    assert_eq!(
        err_zero_plan,
        TrustLedgerError::ZeroDigest {
            epoch: 5,
            field: "plan_sha256"
        }
    );

    // Even if an attacker crafts a manually hashed record with a zeroed artifact_sha256,
    // verify_chain() must still reject it fail-closed!
    let mut forged_zero_rec = TrustRecord {
        version: TRUST_LEDGER_VERSION,
        epoch: 1,
        previous_sha256: ZERO_SHA256,
        target,
        actor: ActorIdentity::host_verifier(),
        kind: TrustEventKind::DeterministicReceipt {
            kind: DeterministicReceiptKind::FormalPass,
            plan_sha256: plan1,
            artifact_sha256: ZERO_SHA256,
        },
        record_sha256: ZERO_SHA256,
    };
    forged_zero_rec.record_sha256 = forged_zero_rec.compute_record_sha256();
    let forged_ledger = TrustLedger::from_records_unchecked(vec![forged_zero_rec]);
    assert_eq!(
        forged_ledger.verify_chain(),
        Err(TrustLedgerError::ZeroDigest {
            epoch: 1,
            field: "artifact_sha256"
        })
    );
}

#[test]
fn issue_11_stale_context_invalidation_on_premise_change_and_reverification() {
    let ctx_v1 = compute_premise_closure_sha256(&[
        (1, "Assumption A1: loss L(w) is mu-strongly convex."),
        (2, "Assumption A2: gradient noise variance <= sigma^2."),
    ]);
    let ctx_v2 = compute_premise_closure_sha256(&[
        (1, "Assumption A1: loss L(w) is non-convex Polyak-Lojasiewicz."),
        (2, "Assumption A2: gradient noise variance <= sigma^2."),
    ]);
    assert_ne!(ctx_v1, ctx_v2);

    let mut ledger = TrustLedger::new();
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![10], "theorem", ctx_v1).unwrap(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::FormalPass,
                plan_sha256: hash256(b"lean4-plan-thm10"),
                artifact_sha256: hash256(b"lean4-proof-thm10-v1"),
            },
        )
        .unwrap();

    // Against original premise closure ctx_v1: valid & proof_eligible.
    let st_v1 = ledger.evaluate_claim_state(10, "theorem", &ctx_v1);
    assert!(!st_v1.stale_context);
    assert!(st_v1.proof_eligible);
    assert_eq!(st_v1.active_receipt, Some(DeterministicReceiptKind::FormalPass));

    // Premise A1 changes -> closure becomes ctx_v2: must flag stale_context and revoke proof_eligible!
    let st_v2 = ledger.evaluate_claim_state(10, "theorem", &ctx_v2);
    assert!(st_v2.stale_context);
    assert!(!st_v2.proof_eligible);
    assert_eq!(st_v2.stale_record_count, 1);
    assert_eq!(st_v2.active_receipt, None);

    let sum_v2 = evaluate_trust_summary(&ledger, 10, Some("theorem"), Some(&ctx_v2));
    assert!(sum_v2.stale_context);
    assert!(!sum_v2.proof_eligible);
    assert_eq!(sum_v2.effective_tier, None);

    // Community upvotes on ctx_v2 must NOT clear stale_context or restore proof_eligible!
    for i in 0..25 {
        ledger
            .append(
                TrustTarget::claim_occurrences(vec![10], "theorem", ctx_v2).unwrap(),
                ActorIdentity::new("github", format!("fan_{i}"), None, ActorRole::Community)
                    .unwrap(),
                TrustEventKind::LightweightUpvote,
            )
            .unwrap();
    }
    let st_after_upvotes = ledger.evaluate_claim_state(10, "theorem", &ctx_v2);
    assert!(st_after_upvotes.stale_context);
    assert!(!st_after_upvotes.proof_eligible);

    // Re-verifying Theorem 10 against ctx_v2 clears stale_context and restores proof_eligible.
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![10], "theorem", ctx_v2).unwrap(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::FormalPass,
                plan_sha256: hash256(b"lean4-plan-thm10-pl"),
                artifact_sha256: hash256(b"lean4-proof-thm10-v2"),
            },
        )
        .unwrap();
    let st_reverified = ledger.evaluate_claim_state(10, "theorem", &ctx_v2);
    assert!(!st_reverified.stale_context);
    assert!(st_reverified.proof_eligible);
}

#[test]
fn issue_12_ten_thousand_bot_tier3_sybil_flood_never_pollutes_tier1_tier2_or_proof_eligible() {
    let ctx = hash256(b"conjecture-77-context");
    let mut ledger = TrustLedger::new();

    // Flood unverified Claim 77 with 10,000 distinct Sybil bot accounts (+ duplicate spam).
    let target_77 = TrustTarget::claim_occurrences(vec![77], "claim", ctx).unwrap();
    for i in 0..10_000usize {
        let bot = ActorIdentity {
            provider: "github".to_string(),
            principal_id: format!("sybil_bot_{i}"),
            org_domain: None,
            role: ActorRole::Community,
        };
        ledger
            .append(target_77.clone(), bot, TrustEventKind::LightweightUpvote)
            .unwrap();
    }
    // Duplicate repeat votes by existing Sybil bots must be idempotent.
    for i in 0..50usize {
        let dup_bot = ActorIdentity {
            provider: "github".to_string(),
            principal_id: format!("sybil_bot_{i}"),
            org_domain: None,
            role: ActorRole::Community,
        };
        ledger
            .append(target_77.clone(), dup_bot, TrustEventKind::LightweightUpvote)
            .unwrap();
    }

    ledger.verify_chain().expect("10,050-record chain must verify");

    let summary_77 = evaluate_trust_summary(&ledger, 77, Some("claim"), Some(&ctx));
    assert_eq!(summary_77.upvote_count, 10_000);
    assert!(
        (summary_77.tier3_score - (10_000.0_f64).ln_1p()).abs() < 1e-9,
        "unexpected logarithmic tier3_score: {}",
        summary_77.tier3_score
    );
    assert_eq!(summary_77.tier1_score, 0.0);
    assert_eq!(summary_77.tier2_score, 0.0);
    assert!(!summary_77.proof_eligible);
    assert_eq!(summary_77.effective_tier, Some(GeniusTrustTier::CommunityHype));
    assert!(!summary_77.meets_min_tier(GeniusTrustTier::DeterministicProof));
    assert!(!summary_77.meets_min_tier(GeniusTrustTier::BackedTrust));
    assert!(summary_77.meets_min_tier(GeniusTrustTier::CommunityHype));
}

#[test]
fn issue_12_org_domain_sublinear_sqrt_damping_and_per_principal_latest_action_wins() {
    let ctx = hash256(b"benchmark-table-2-ctx");
    let mut ledger = TrustLedger::new();

    // Claim 201: 16 distinct researchers all from the SAME lab ("megalab.ai") endorse.
    for i in 0..16usize {
        ledger
            .append(
                TrustTarget::claim_occurrences(vec![201], "experiment_table", ctx).unwrap(),
                ActorIdentity::new(
                    "orcid",
                    format!("0000-0002-0000-{i:04}"),
                    Some("megalab.ai".to_string()),
                    ActorRole::Researcher,
                )
                .unwrap(),
                TrustEventKind::BackedEndorsement {
                    artifact_sha256: hash256(format!("megalab-run-{i}").as_bytes()),
                    repo_commit: Some("abc1111".to_string()),
                    note: None,
                },
            )
            .unwrap();
    }

    // Claim 202: Only 5 researchers, each from an INDEPENDENT university domain, endorse.
    for (i, org) in [
        "mit.edu",
        "stanford.edu",
        "u-tokyo.ac.jp",
        "ethz.ch",
        "ox.ac.uk",
    ]
    .iter()
    .enumerate()
    {
        ledger
            .append(
                TrustTarget::claim_occurrences(vec![202], "experiment_table", ctx).unwrap(),
                ActorIdentity::new(
                    "orcid",
                    format!("0000-0003-0000-{i:04}"),
                    Some((*org).to_string()),
                    ActorRole::Researcher,
                )
                .unwrap(),
                TrustEventKind::BackedEndorsement {
                    artifact_sha256: hash256(format!("indep-run-{org}").as_bytes()),
                    repo_commit: Some("def2222".to_string()),
                    note: None,
                },
            )
            .unwrap();
    }

    let sum_same_org = evaluate_trust_summary(&ledger, 201, Some("experiment_table"), Some(&ctx));
    let sum_indep_orgs = evaluate_trust_summary(&ledger, 202, Some("experiment_table"), Some(&ctx));

    assert_eq!(sum_same_org.endorsement_count, 16);
    assert_eq!(sum_same_org.distinct_endorsement_orgs, 1);
    assert!(
        (sum_same_org.damped_endorsement_weight - 4.0).abs() < 1e-9,
        "16 same-org votes must damp to sqrt(16) == 4.0, got {}",
        sum_same_org.damped_endorsement_weight
    );
    assert!((sum_same_org.tier2_score - 4.0).abs() < 1e-9);

    assert_eq!(sum_indep_orgs.endorsement_count, 5);
    assert_eq!(sum_indep_orgs.distinct_endorsement_orgs, 5);
    assert!((sum_indep_orgs.damped_endorsement_weight - 5.0).abs() < 1e-9);
    assert!(
        sum_indep_orgs.tier2_score > sum_same_org.tier2_score,
        "5 independent org endorsements (5.0) must outrank 16 single-lab endorsements (4.0)"
    );

    // Per-principal deduplication (latest action wins):
    // Alice endorses Claim 203 twice, then switches to a BackedDispute.
    let alice = ActorIdentity::new(
        "github",
        "alice_verifier",
        Some("kyoto-u.ac.jp".to_string()),
        ActorRole::Researcher,
    )
    .unwrap();
    let t203 = TrustTarget::claim_occurrences(vec![203], "theorem", ctx).unwrap();
    for round in [1u8, 2u8] {
        ledger
            .append(
                t203.clone(),
                alice.clone(),
                TrustEventKind::BackedEndorsement {
                    artifact_sha256: hash256(&[round; 32]),
                    repo_commit: None,
                    note: None,
                },
            )
            .unwrap();
    }
    let mid_203 = evaluate_trust_summary(&ledger, 203, Some("theorem"), Some(&ctx));
    assert_eq!(mid_203.endorsement_count, 1);
    assert!((mid_203.tier2_score - 1.0).abs() < 1e-9);

    ledger
        .append(
            t203,
            alice,
            TrustEventKind::BackedDispute {
                counterexample_span: Some((64, 128)),
                artifact_sha256: None,
                note: Some("Found boundary failure at k=0".to_string()),
            },
        )
        .unwrap();
    let after_switch_203 = evaluate_trust_summary(&ledger, 203, Some("theorem"), Some(&ctx));
    assert_eq!(after_switch_203.endorsement_count, 0);
    assert_eq!(after_switch_203.dispute_count, 1);
    assert!(after_switch_203.disputed_or_refuted);
    assert!((after_switch_203.tier2_score - (-1.0)).abs() < 1e-9);
}

#[test]
fn issue_12_transitive_dependency_demotion_on_refuted_theorem_within_high_upvote_paper() {
    let paper_id = "paper:neurips2026-best-paper-candidate";
    let mut contexts: BTreeMap<OccId, [u8; 32]> = BTreeMap::new();
    for occ in 1..=5u64 {
        contexts.insert(occ, hash256(format!("ctx-occ-{occ}").as_bytes()));
    }

    // Dependency DAG inside the paper:
    // Theorem 1 (occ 1): root
    // Theorem 2 (occ 2, sibling): depends on [1]
    // Theorem 3 (occ 3): depends on [1]  <-- will receive counterexample / refutation!
    // Corollary 3.1 (occ 4): depends on [1, 3]
    // Corollary 3.2 (occ 5): depends on [4] (2-hop downstream from Theorem 3)
    let mut deps: BTreeMap<OccId, Vec<OccId>> = BTreeMap::new();
    deps.insert(2, vec![1]);
    deps.insert(3, vec![1]);
    deps.insert(4, vec![1, 3]);
    deps.insert(5, vec![4]);

    let mut ledger = TrustLedger::new();

    // High OpenReview baseline + 500 community upvotes on the paper as a whole.
    ledger
        .append(
            TrustTarget::paper(paper_id).unwrap(),
            ActorIdentity::new("openreview", "AC_Meta", None, ActorRole::PeerReviewer).unwrap(),
            TrustEventKind::PeerReviewBaseline {
                venue: "NeurIPS.cc/2026/Conference".to_string(),
                rating: 9.5,
                confidence: 5.0,
                decision: "Accept (Oral)".to_string(),
                review_url: None,
            },
        )
        .unwrap();
    for u in 0..500usize {
        ledger
            .append(
                TrustTarget::paper(paper_id).unwrap(),
                ActorIdentity::new("github", format!("reader_{u}"), None, ActorRole::Community)
                    .unwrap(),
                TrustEventKind::LightweightUpvote,
            )
            .unwrap();
    }

    // Initially all 5 claims have positive Tier-1 verification receipts.
    for occ in 1..=5u64 {
        let kind = if occ <= 4 {
            DeterministicReceiptKind::FormalPass
        } else {
            DeterministicReceiptKind::Reproduced
        };
        ledger
            .append(
                TrustTarget::claim_occurrences(vec![occ], "theorem", contexts[&occ]).unwrap(),
                ActorIdentity::host_verifier(),
                TrustEventKind::DeterministicReceipt {
                    kind,
                    plan_sha256: hash256(format!("plan-{occ}").as_bytes()),
                    artifact_sha256: hash256(format!("art-{occ}").as_bytes()),
                },
            )
            .unwrap();
    }

    let before = evaluate_batch_with_deps(
        &ledger,
        &[1, 2, 3, 4, 5],
        Some("theorem"),
        Some(&contexts),
        &deps,
        Some(paper_id),
    );
    for occ in 1..=5u64 {
        assert!(before[&occ].proof_eligible, "occ {occ} should initially be proof_eligible");
    }

    // Phase A: Researcher submits an unresolved Tier-2 BackedDispute on Theorem 3 (occ 3).
    let mut disputed_ledger = ledger.clone();
    disputed_ledger
        .append(
            TrustTarget::claim_occurrences(vec![3], "theorem", contexts[&3]).unwrap(),
            ActorIdentity::new(
                "orcid",
                "0000-0009-9999-0001",
                Some("IHES.fr".to_string()),
                ActorRole::Researcher,
            )
            .unwrap(),
            TrustEventKind::BackedDispute {
                counterexample_span: Some((1024, 1180)),
                artifact_sha256: Some(hash256(b"counterexample-notebook")),
                note: Some("Theorem 3 fails for non-compact manifold M".to_string()),
            },
        )
        .unwrap();

    let after_dispute = evaluate_batch_with_deps(
        &disputed_ledger,
        &[1, 2, 3, 4, 5],
        Some("theorem"),
        Some(&contexts),
        &deps,
        Some(paper_id),
    );
    assert!(after_dispute[&1].proof_eligible && !after_dispute[&1].disputed_or_refuted);
    assert!(
        after_dispute[&2].proof_eligible && !after_dispute[&2].disputed_or_refuted,
        "sibling Theorem 2 must remain unaffected"
    );
    assert!(after_dispute[&3].directly_disputed_or_refuted);
    assert!(after_dispute[&3].disputed_or_refuted && !after_dispute[&3].proof_eligible);
    assert!(!after_dispute[&4].directly_disputed_or_refuted);
    assert_eq!(after_dispute[&4].tainted_by_dependencies, vec![3]);
    assert!(after_dispute[&4].disputed_or_refuted && !after_dispute[&4].proof_eligible);
    assert_eq!(after_dispute[&5].tainted_by_dependencies, vec![3]);
    assert!(after_dispute[&5].disputed_or_refuted && !after_dispute[&5].proof_eligible);

    // Phase B: Theorem 3 receives a Tier-1 DeterministicReceipt::Refuted receipt.
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![3], "theorem", contexts[&3]).unwrap(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::Refuted,
                plan_sha256: hash256(b"counterexample-check-thm3"),
                artifact_sha256: hash256(b"refutation-witness-thm3"),
            },
        )
        .unwrap();

    let after_refute = evaluate_batch_with_deps(
        &ledger,
        &[1, 2, 3, 4, 5],
        Some("theorem"),
        Some(&contexts),
        &deps,
        Some(paper_id),
    );
    assert!(after_refute[&1].proof_eligible && !after_refute[&1].disputed_or_refuted);
    assert!(after_refute[&2].proof_eligible && !after_refute[&2].disputed_or_refuted);
    assert!(after_refute[&3].disputed_or_refuted && !after_refute[&3].proof_eligible);
    assert_eq!(after_refute[&3].effective_tier, None);
    assert!(after_refute[&4].disputed_or_refuted && !after_refute[&4].proof_eligible);
    assert_eq!(after_refute[&4].tainted_by_dependencies, vec![3]);
    assert!(after_refute[&5].disputed_or_refuted && !after_refute[&5].proof_eligible);
    assert_eq!(after_refute[&5].tainted_by_dependencies, vec![3]);
}

#[test]
fn issue_13_mcp_tier1_receipt_forgery_rejection_and_cli_mcp_exact_parity() {
    let dir = temp_test_dir("cli_mcp_parity");
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let stmt = "Theorem 3 establishes O(1/k^2) Nesterov convergence under L-smoothness.";
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            aliases: Vec::new(),
            title: Some("paper.tex".to_string()),
        }],
        "math",
        20_805,
    );
    let bpack_path = dir.join("corpus.bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let ledger_path = dir.join("corpus.trust.jsonl");
    let ctx_hex = hex_encode_32(&hash256(b"thm3-context-closure"));
    let plan_hex = hex_encode_32(&hash256(b"lean4-verify-plan"));
    let proof_art_hex = hex_encode_32(&hash256(b"lean4-proof-artifact"));
    let endorse_art_hex = hex_encode_32(&hash256(b"ci-repro-log-artifact"));

    let bin = env!("CARGO_BIN_EXE_babelea");

    // 1. Host CLI records a Tier-1 FormalPass receipt via `genius-verify-receipt`.
    let out_receipt = Command::new(bin)
        .args([
            "genius-verify-receipt",
            ledger_path.to_str().unwrap(),
            "--occ",
            "3",
            "--context-sha256",
            &ctx_hex,
            "--outcome",
            "formal_pass",
            "--plan-sha256",
            &plan_hex,
            "--artifact-sha256",
            &proof_art_hex,
        ])
        .output()
        .expect("run genius-verify-receipt");
    assert!(
        out_receipt.status.success(),
        "genius-verify-receipt failed: {}",
        String::from_utf8_lossy(&out_receipt.stderr)
    );

    // 2. CLI `genius-endorse` rejects Tier-1 receipt forgery (`--kind formal_pass`).
    let cli_forge = Command::new(bin)
        .args([
            "genius-endorse",
            ledger_path.to_str().unwrap(),
            "--occ",
            "3",
            "--context-sha256",
            &ctx_hex,
            "--actor",
            "github:mallory:evil.org",
            "--kind",
            "formal_pass",
        ])
        .output()
        .expect("run genius-endorse forgery attempt");
    assert!(
        !cli_forge.status.success(),
        "genius-endorse must reject Tier-1 kind 'formal_pass'"
    );

    // 3. Boot MCP server on bound `corpus.bpack` and verify `tools/list` + Tier-1 forgery blocks!
    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();
    let list_resp = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let tool_names: Vec<&str> = list_resp
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonVal::as_str))
        .collect();
    assert!(tool_names.contains(&"babelea_genius_trust_inspect"));
    assert!(tool_names.contains(&"babelea_genius_endorse"));
    assert!(
        !tool_names.contains(&"babelea_genius_verify_receipt"),
        "MCP tools/list must NEVER expose host Tier-1 receipt writer"
    );

    let ledger_before_attacks = std::fs::read_to_string(&ledger_path).unwrap();

    // Attack A: try forging formal_pass / reproduced / refuted through babelea_genius_endorse.
    for forged_kind in [
        "formal_pass",
        "reproduced",
        "refuted",
        "check_failed",
        "deterministic_receipt",
    ] {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"babelea_genius_endorse","arguments":{{"occ":3,"context_sha256":"{ctx_hex}","actor":"github:mallory:evil.org","kind":"{forged_kind}","artifact_sha256":"{endorse_art_hex}"}}}}}}"#
        );
        let resp = parse_json(&handle_rpc_line(&mut engine, &tok, &req).unwrap()).unwrap();
        assert_eq!(
            resp.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonVal::as_bool),
            Some(true),
            "MCP must reject forged Tier-1 kind '{forged_kind}': {resp:?}"
        );
    }

    // Attack B: try calling unexposed `babelea_genius_verify_receipt` via tools/call and direct RPC.
    let direct_forge = format!(
        r#"{{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{{"name":"babelea_genius_verify_receipt","arguments":{{"occ":3,"context_sha256":"{ctx_hex}","outcome":"formal_pass","plan_sha256":"{plan_hex}","artifact_sha256":"{proof_art_hex}"}}}}}}"#
    );
    let direct_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, &direct_forge).unwrap()).unwrap();
    assert_eq!(
        direct_resp
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // Attack C: try impersonating host verifier or smuggling plan_sha256 on MCP endorse.
    let host_impersonate = format!(
        r#"{{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{{"name":"babelea_genius_endorse","arguments":{{"occ":3,"context_sha256":"{ctx_hex}","actor":"host:babelea-verifier","kind":"upvote"}}}}}}"#
    );
    let host_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, &host_impersonate).unwrap()).unwrap();
    assert_eq!(
        host_resp
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // Attack D: path traversal outside bound directory.
    let traversal_req = r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"babelea_genius_trust_inspect","arguments":{"ledger_path":"../escape.jsonl","occ":3}}}"#;
    let traversal_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, traversal_req).unwrap()).unwrap();
    assert_eq!(
        traversal_resp
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // Verify ledger bytes on disk were 100% untouched by all forgery attempts!
    assert_eq!(
        std::fs::read_to_string(&ledger_path).unwrap(),
        ledger_before_attacks
    );

    // 4. Valid Tier-2 endorsement via CLI `genius-endorse` + valid Tier-3 upvote via MCP `babelea_genius_endorse`.
    let out_cli_endorse = Command::new(bin)
        .args([
            "genius-endorse",
            ledger_path.to_str().unwrap(),
            "--occ",
            "3",
            "--context-sha256",
            &ctx_hex,
            "--actor",
            "orcid:0000-0002-1111-2222:u-tokyo.ac.jp",
            "--kind",
            "endorse",
            "--artifact-sha256",
            &endorse_art_hex,
            "--note",
            "Reproduced convergence curve in 14s",
        ])
        .output()
        .expect("run genius-endorse");
    assert!(out_cli_endorse.status.success());

    let mcp_upvote_req = format!(
        r#"{{"jsonrpc":"2.0","id":20,"method":"tools/call","params":{{"name":"babelea_genius_endorse","arguments":{{"occ":3,"context_sha256":"{ctx_hex}","actor":"github:bob_reader","kind":"upvote"}}}}}}"#
    );
    let mcp_upvote_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, &mcp_upvote_req).unwrap()).unwrap();
    assert_eq!(
        mcp_upvote_resp
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(false)
    );

    // 5. CLI `genius-trust-verify` succeeds on valid 3-epoch chain.
    let out_verify = Command::new(bin)
        .args(["genius-trust-verify", ledger_path.to_str().unwrap()])
        .output()
        .expect("run genius-trust-verify");
    assert!(out_verify.status.success());
    let verify_json = parse_json(&String::from_utf8(out_verify.stdout).unwrap()).unwrap();
    assert_eq!(verify_json.get("valid").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(verify_json.get("epochs").and_then(JsonVal::as_u64), Some(3));

    // 6. Exact CLI <-> MCP Parity Check on `TrustSummary` and `ledger_head_sha256`!
    let out_cli_inspect = Command::new(bin)
        .args([
            "genius-trust-inspect",
            ledger_path.to_str().unwrap(),
            "--occ",
            "3",
            "--context-sha256",
            &ctx_hex,
            "--min-tier",
            "1",
        ])
        .output()
        .expect("run genius-trust-inspect");
    assert!(out_cli_inspect.status.success());
    let cli_inspect_json =
        parse_json(&String::from_utf8(out_cli_inspect.stdout).unwrap()).unwrap();

    let mcp_inspect_req = format!(
        r#"{{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{{"name":"babelea_genius_trust_inspect","arguments":{{"occ":3,"context_sha256":"{ctx_hex}","min_tier":1}}}}}}"#
    );
    let mcp_inspect_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, &mcp_inspect_req).unwrap()).unwrap();
    let mcp_structured = mcp_inspect_resp
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .expect("MCP structuredContent");

    assert_eq!(&cli_inspect_json, mcp_structured, "CLI and MCP outputs must be bit-for-bit identical");
    assert_eq!(
        cli_inspect_json.get("ledger_head_sha256"),
        verify_json.get("ledger_head_sha256")
    );
    assert_eq!(
        cli_inspect_json.get("meets_min_tier").and_then(JsonVal::as_bool),
        Some(true)
    );
    let summary = cli_inspect_json.get("summary").unwrap();
    assert_eq!(summary.get("proof_eligible").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(summary.get("formal_pass_count").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(summary.get("endorsement_count").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(summary.get("upvote_count").and_then(JsonVal::as_u64), Some(1));

    // 7. Corrupt 1 byte in `corpus.trust.jsonl` and confirm BOTH `genius-trust-verify`
    //    and MCP `babelea_genius_trust_inspect` fail closed!
    let raw_disk = std::fs::read_to_string(&ledger_path).unwrap();
    let corrupted_disk = raw_disk.replacen("14s", "15s", 1);
    std::fs::write(&ledger_path, corrupted_disk).unwrap();

    let out_verify_bad = Command::new(bin)
        .args(["genius-trust-verify", ledger_path.to_str().unwrap()])
        .output()
        .expect("run genius-trust-verify on tampered file");
    assert!(!out_verify_bad.status.success());

    let mcp_tampered_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, &mcp_inspect_req).unwrap()).unwrap();
    assert_eq!(
        mcp_tampered_resp
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(true),
        "MCP inspect must fail closed when ledger chain is tampered"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue_12_cyclic_dependency_graph_terminates_and_demotes_cleanly() {
    let ctx_a = hash256(b"cycle-node-a");
    let ctx_b = hash256(b"cycle-node-b");
    let ctx_c = hash256(b"sibling-node-c");
    let mut contexts = BTreeMap::new();
    contexts.insert(1, ctx_a);
    contexts.insert(2, ctx_b);
    contexts.insert(3, ctx_c);

    // Pathological cyclic dependency graph 1 <-> 2, while 3 is independent.
    let mut deps: BTreeMap<OccId, Vec<OccId>> = BTreeMap::new();
    deps.insert(1, vec![2]);
    deps.insert(2, vec![1]);

    let mut ledger = TrustLedger::new();
    for (occ, ctx) in [(1, ctx_a), (2, ctx_b), (3, ctx_c)] {
        ledger
            .append(
                TrustTarget::claim_occurrences(vec![occ], "theorem", ctx).unwrap(),
                ActorIdentity::host_verifier(),
                TrustEventKind::DeterministicReceipt {
                    kind: DeterministicReceiptKind::FormalPass,
                    plan_sha256: hash256(format!("plan-cyc-{occ}").as_bytes()),
                    artifact_sha256: hash256(format!("art-cyc-{occ}").as_bytes()),
                },
            )
            .unwrap();
    }
    // Refute node 2; node 1 depends on 2 in a cycle, node 3 is untouched.
    ledger
        .append(
            TrustTarget::claim_occurrences(vec![2], "theorem", ctx_b).unwrap(),
            ActorIdentity::host_verifier(),
            TrustEventKind::DeterministicReceipt {
                kind: DeterministicReceiptKind::Refuted,
                plan_sha256: hash256(b"refute-cyc-2"),
                artifact_sha256: hash256(b"witness-cyc-2"),
            },
        )
        .unwrap();

    let batch = evaluate_batch_with_deps(&ledger, &[1, 2, 3], Some("theorem"), Some(&contexts), &deps, None);
    assert!(batch[&1].disputed_or_refuted && !batch[&1].proof_eligible);
    assert_eq!(batch[&1].tainted_by_dependencies, vec![2]);
    assert!(batch[&2].directly_disputed_or_refuted && !batch[&2].proof_eligible);
    assert!(batch[&3].proof_eligible && !batch[&3].disputed_or_refuted);
}

#[test]
fn issue_13_cli_and_mcp_dispute_workflow_min_tier_gates_and_symlink_rejection() {
    let dir = temp_test_dir("dispute_and_symlink");
    let outside_dir = temp_test_dir("outside_secret");
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let stmt = "Lemma 7 bounds gradient variance by 2*sigma^2.";
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            aliases: Vec::new(),
            title: Some("lemma7.tex".to_string()),
        }],
        "opt",
        20_805,
    );
    let bpack_path = dir.join("pack.bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();

    let ledger_path = dir.join("pack.trust.jsonl");
    let ctx_hex = hex_encode_32(&hash256(b"lemma7-ctx"));
    let art_hex = hex_encode_32(&hash256(b"lemma7-repro-log"));
    let bin = env!("CARGO_BIN_EXE_babelea");

    // 1. Endorse Lemma 7 (occ 7) and Corollary 8 (occ 8) via direct JSON-RPC `babelea/genius_endorse`.
    for occ in [7u64, 8u64] {
        let endorse_rpc = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"babelea/genius_endorse","params":{{"occ":{occ},"context_sha256":"{ctx_hex}","actor":"github:researcher1:stanford.edu","kind":"endorse","artifact_sha256":"{art_hex}"}}}}"#
        );
        let resp = parse_json(&handle_rpc_line(&mut engine, &tok, &endorse_rpc).unwrap()).unwrap();
        assert!(resp.get("result").is_some(), "expected ok response: {resp:?}");
    }

    // Lemma 7 currently has Tier-2 backing (`effective_tier == 2`), so `--min-tier 2` passes while `--min-tier 1` fails.
    let cli_t2 = Command::new(bin)
        .args([
            "genius-trust-inspect",
            ledger_path.to_str().unwrap(),
            "--occ",
            "7",
            "--min-tier",
            "2",
        ])
        .output()
        .unwrap();
    let t2_json = parse_json(&String::from_utf8(cli_t2.stdout).unwrap()).unwrap();
    assert_eq!(t2_json.get("meets_min_tier").and_then(JsonVal::as_bool), Some(true));

    let cli_t1 = Command::new(bin)
        .args([
            "genius-trust-inspect",
            ledger_path.to_str().unwrap(),
            "--occ",
            "7",
            "--min-tier",
            "1",
        ])
        .output()
        .unwrap();
    let t1_json = parse_json(&String::from_utf8(cli_t1.stdout).unwrap()).unwrap();
    assert_eq!(t1_json.get("meets_min_tier").and_then(JsonVal::as_bool), Some(false));

    // 2. Submit a BackedDispute with counterexample_span on Lemma 7 via CLI, then inspect Corollary 8 with `--dep 8:7` on both CLI and MCP!
    let cli_dispute = Command::new(bin)
        .args([
            "genius-endorse",
            ledger_path.to_str().unwrap(),
            "--occ",
            "7",
            "--context-sha256",
            &ctx_hex,
            "--actor",
            "orcid:0000-0001-8888-9999:eth.ch",
            "--kind",
            "dispute",
            "--counterexample-span",
            "12..44",
            "--note",
            "-2.5 divergence counterexample",
        ])
        .output()
        .unwrap();
    assert!(
        cli_dispute.status.success(),
        "CLI dispute failed: {}",
        String::from_utf8_lossy(&cli_dispute.stderr)
    );

    let cli_dep_inspect = Command::new(bin)
        .args([
            "genius-trust-inspect",
            ledger_path.to_str().unwrap(),
            "--occ",
            "8",
            "--dep",
            "8:7",
            "--min-tier",
            "2",
        ])
        .output()
        .unwrap();
    assert!(cli_dep_inspect.status.success());
    let cli_dep_json = parse_json(&String::from_utf8(cli_dep_inspect.stdout).unwrap()).unwrap();

    let mcp_dep_rpc = r#"{"jsonrpc":"2.0","id":2,"method":"babelea/genius_trust_inspect","params":{"occ":8,"dependencies":["8:7"],"min_tier":2}}"#;
    let mcp_dep_resp = parse_json(&handle_rpc_line(&mut engine, &tok, mcp_dep_rpc).unwrap()).unwrap();
    let mcp_dep_res = mcp_dep_resp.get("result").unwrap();

    assert_eq!(&cli_dep_json, mcp_dep_res, "CLI and MCP transitive dependency demotion outputs must match");
    assert_eq!(cli_dep_json.get("meets_min_tier").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        cli_dep_json
            .get("summary")
            .and_then(|s| s.get("disputed_or_refuted"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    // 3. Symlinked sidecar ledger inside bound directory must be rejected by MCP confinement!
    #[cfg(unix)]
    {
        let secret_outside = outside_dir.join("outside.jsonl");
        std::fs::write(&secret_outside, "").unwrap();
        let sym_ledger = dir.join("symlinked.jsonl");
        std::os::unix::fs::symlink(&secret_outside, &sym_ledger).unwrap();

        let sym_req = r#"{"jsonrpc":"2.0","id":3,"method":"babelea/genius_trust_inspect","params":{"ledger_path":"symlinked.jsonl","occ":7}}"#;
        let sym_resp = parse_json(&handle_rpc_line(&mut engine, &tok, sym_req).unwrap()).unwrap();
        assert!(
            sym_resp.get("error").is_some(),
            "expected symlink sidecar rejection, got {sym_resp:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
}


#[test]
fn adversarial_crlf_tamper_rejected_and_concurrent_file_appends_never_lose_epochs() {
    use babelea::trust::{
        apply_community_endorsement_file, ActorIdentity, ActorRole, CommunityEndorseRequest,
        EndorseActionKind, TrustLedger,
    };
    use std::sync::Arc;

    let dir = std::env::temp_dir().join(format!("babelea_g3_adv_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ledger_path = Arc::new(dir.join("concurrent.jsonl"));

    let mut handles = Vec::new();
    for t in 0..8u64 {
        let p = Arc::clone(&ledger_path);
        handles.push(std::thread::spawn(move || {
            let req = CommunityEndorseRequest {
                occ_ids: vec![42],
                scope: "default".to_string(),
                context_sha256: [0x11; 32],
                actor: ActorIdentity::new("github", format!("user_{t}"), None, ActorRole::Community)
                    .unwrap(),
                action: EndorseActionKind::Upvote,
                artifact_sha256: None,
                repo_commit: None,
                counterexample_span: None,
                note: None,
            };
            apply_community_endorsement_file(&p, &req).unwrap();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let verified = TrustLedger::open_jsonl(&ledger_path).unwrap();
    assert_eq!(
        verified.len(),
        8,
        "all 8 concurrent appends must be serialized without lost epochs"
    );

    let raw = std::fs::read_to_string(&*ledger_path).unwrap();
    let crlf_tampered = raw.replace('\n', "\r\n");
    assert!(
        TrustLedger::from_jsonl_str(&crlf_tampered).is_err(),
        "CRLF byte injection must be rejected by canonical JSONL audit"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
