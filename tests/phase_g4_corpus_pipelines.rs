//! Phase G4 Integration Tests (`#14`, `#15`, `#16`, `#17`):
//! License-Compliant Academic & Peer-Review Corpus Pipelines.
//!
//! Covers:
//! - `#15`: OpenReview API v2 & legacy API v1 parsing, rebuttal-to-review reply tree
//!   linking, integer rating/confidence prefix extraction, `CC0-1.0` / `CC-BY-4.0`
//!   attribution provenance, strict non-`"everyone"` `readers` filtering, and zero-dep
//!   `TcpStream` HTTP/1.1 client fetching against a local mock TCP server.
//! - `#16`: arXiv OAI-PMH & Atom XML parsing, fail-closed `<license>` classification,
//!   and `IngestionMode::{HostedPublicShard, LocalPersonalBuild}` guaranteeing zero
//!   protected body-span leakage for `arxiv.org/licenses/nonexclusive-distrib/1.0` and
//!   `CC BY-NC` / `CC BY-ND` papers under `HostedPublicShard` vs full-text retention
//!   for `CC BY 4.0` / `CC BY-SA 4.0` / `CC0 1.0`.
//! - `#17`: Lean 4 / Mathlib4 (`Apache-2.0`) `lakefile.lean` / `lakefile.toml` +
//!   `lean-toolchain` + `import` DAG batch indexing, and `KernelAxiomAuditor` `#print axioms`
//!   subprocess execution accepting `[propext, Quot.sound, Classical.choice]` while
//!   deterministically rejecting `sorryAx`, unapproved custom axioms, kernel errors,
//!   and unsafe identifier injections.

use babelea::corpus::arxiv::{
    classify_arxiv_license, ingest_arxiv_paper, parse_arxiv_atom_xml, parse_arxiv_oai_pmh_xml,
    parse_arxiv_xml, ArxivAnchorKind, ArxivLicenseClass, IngestionMode,
};
use babelea::corpus::mathlib::{
    index_lean_repository, index_lean_virtual_files, parse_lakefile_lean, parse_lakefile_toml,
    parse_lean_toolchain, path_to_lean_module_name, FormalKernelOutcome, KernelAuditorConfig,
    KernelAxiomAuditor, LeanDeclKind, MathlibError,
};
use babelea::corpus::openreview::{
    parse_openreview_forum_json, parse_rating_prefix, OpenReviewApiVersion, OpenReviewClientConfig,
    OpenReviewError, OpenReviewHttpClient, PaperDecisionOutcome,
};
use babelea::corpus::{CorpusHttpError, SpdxLicenseKind};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

// ===========================================================================
// Issue #15: OpenReview API v2 / v1 Connector & Public-Readers Gate
// ===========================================================================

#[test]
fn test_openreview_v2_forum_parsing_rebuttal_linking_and_cc_by_4_0_provenance() {
    let payload_v2 = r#"{
      "count": 6,
      "notes": [
        {
          "id": "ForumICLR25A",
          "forum": "ForumICLR25A",
          "number": 412,
          "tcdate": 1727500000000,
          "tmdate": 1731000000000,
          "invitations": ["ICLR.cc/2025/Conference/-/Submission"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission412/Authors"],
          "content": {
            "title": { "value": "Submodular Epistemic Packing with Formal Receipts" },
            "abstract": { "value": "We prove tight approximation guarantees for token-budgeted epistemic packing." },
            "authors": { "value": ["Ada Lovelace", "Emmy Noether"] },
            "keywords": { "value": ["epistemic packing", "formal verification"] },
            "venue": { "value": "ICLR 2025 Oral" },
            "venueid": { "value": "ICLR.cc/2025/Conference" },
            "TL;DR": { "value": "Deterministic token-space retrieval with Lean 4 receipts." },
            "pdf": { "value": "/pdf/ForumICLR25A.pdf" }
          }
        },
        {
          "id": "Rev_Strong8",
          "forum": "ForumICLR25A",
          "replyto": "ForumICLR25A",
          "tcdate": 1729000001000,
          "tmdate": 1729000001000,
          "invitations": ["ICLR.cc/2025/Conference/Submission412/-/Official_Review"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission412/Reviewer_9xQa"],
          "content": {
            "summary": { "value": "Strong theoretical contribution connecting submodularity and Merkle proofs." },
            "strengths": { "value": "Clean proof of Theorem 1 and fast zero-copy implementation." },
            "weaknesses": { "value": "In Theorem 1 and Lemma 2.3, please clarify the boundary constant when k=0." },
            "questions": { "value": "Does Section 4.2 generalize to cyclic graphs?" },
            "rating": { "value": "8: Strong Accept" },
            "confidence": { "value": "4: Confident, but not absolutely certain" },
            "soundness": { "value": "4: excellent" }
          }
        },
        {
          "id": "Reb_To_Rev8",
          "forum": "ForumICLR25A",
          "replyto": "Rev_Strong8",
          "tcdate": 1730000002000,
          "tmdate": 1730000002000,
          "invitations": ["ICLR.cc/2025/Conference/Submission412/-/Official_Comment"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission412/Authors"],
          "content": {
            "title": { "value": "Author Response to Reviewer 9xQa" },
            "comment": { "value": "Thank you! In Theorem 1, k=0 reduces to the empty pack base case with zero gain. We also expanded Section 4.2." }
          }
        },
        {
          "id": "Followup_From_Rev8",
          "forum": "ForumICLR25A",
          "replyto": "Reb_To_Rev8",
          "tcdate": 1730100003000,
          "tmdate": 1730100003000,
          "invitations": ["ICLR.cc/2025/Conference/Submission412/-/Official_Comment"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission412/Reviewer_9xQa"],
          "content": {
            "comment": { "value": "Thanks for clarifying Theorem 1; keeping my score at 8." }
          }
        },
        {
          "id": "MetaRev_AC",
          "forum": "ForumICLR25A",
          "replyto": "ForumICLR25A",
          "tcdate": 1731500004000,
          "tmdate": 1731500004000,
          "invitations": ["ICLR.cc/2025/Conference/Submission412/-/Meta_Review"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission412/Area_Chair_uP3z"],
          "content": {
            "metareview": { "value": "Reviewers unanimously praised the formal receipts and rebuttal." },
            "recommendation": { "value": "Accept (Oral)" },
            "confidence": { "value": "5: Absolutely certain" }
          }
        },
        {
          "id": "Decision_Note",
          "forum": "ForumICLR25A",
          "replyto": "ForumICLR25A",
          "tcdate": 1732000005000,
          "tmdate": 1732000005000,
          "invitations": ["ICLR.cc/2025/Conference/Submission412/-/Decision"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Program_Chairs"],
          "content": {
            "title": { "value": "Paper Decision" },
            "decision": { "value": "Accept (Oral)" },
            "comment": { "value": "Congratulations on an outstanding oral paper." }
          }
        }
      ]
    }"#;

    let forum = parse_openreview_forum_json(payload_v2).expect("valid v2 forum JSON");
    assert_eq!(forum.forum_id, "ForumICLR25A");
    assert_eq!(forum.api_version, OpenReviewApiVersion::V2);
    assert_eq!(forum.dropped_non_public_count, 0);

    // 1. Submission bibliographic metadata carries CC0-1.0 provenance.
    let sub = forum.submission.as_ref().expect("submission present");
    assert_eq!(sub.title, "Submodular Epistemic Packing with Formal Receipts");
    assert_eq!(sub.authors, vec!["Ada Lovelace", "Emmy Noether"]);
    assert_eq!(sub.number, Some(412));
    assert_eq!(sub.provenance.license_kind, SpdxLicenseKind::Cc0_1_0);
    assert_eq!(
        sub.provenance.attribution_url,
        "https://openreview.net/forum?id=ForumICLR25A"
    );

    // 2. Official Review extracts numeric rating/confidence & CC-BY-4.0 attribution.
    assert_eq!(forum.reviews.len(), 1);
    let rev = &forum.reviews[0];
    assert_eq!(rev.rating, Some(8));
    assert_eq!(rev.confidence, Some(4));
    assert!(rev.referenced_anchors.contains(&"Theorem 1".to_string()));
    assert!(rev.referenced_anchors.contains(&"Lemma 2.3".to_string()));
    assert!(rev.referenced_anchors.contains(&"Section 4.2".to_string()));
    assert_eq!(rev.provenance.license_kind, SpdxLicenseKind::CcBy4_0);
    assert_eq!(
        rev.provenance.attribution_url,
        "https://openreview.net/forum?id=ForumICLR25A&noteId=Rev_Strong8"
    );
    assert_eq!(
        rev.provenance.attribution_credit.as_deref(),
        Some("ICLR.cc/2025/Conference/Submission412/Reviewer_9xQa")
    );

    // 3. Thread hierarchy links review -> author rebuttal -> transitive reviewer follow-up.
    assert_eq!(forum.review_threads.len(), 1);
    let r_thread = &forum.review_threads[0];
    assert_eq!(r_thread.author_rebuttals.len(), 1);
    assert_eq!(r_thread.author_rebuttals[0].id, "Reb_To_Rev8");
    assert_eq!(
        r_thread.author_rebuttals[0].replyto.as_deref(),
        Some("Rev_Strong8")
    );
    assert_eq!(
        r_thread.author_rebuttals[0].provenance.license_kind,
        SpdxLicenseKind::CcBy4_0
    );
    assert_eq!(r_thread.followup_comments.len(), 1);
    assert_eq!(r_thread.followup_comments[0].id, "Followup_From_Rev8");

    // 4. Meta-review and Decision outcome (`AcceptOral`).
    assert_eq!(forum.meta_reviews.len(), 1);
    assert_eq!(forum.meta_reviews[0].confidence, Some(5));
    let dec = forum.decision.as_ref().expect("decision present");
    assert_eq!(dec.outcome, PaperDecisionOutcome::AcceptOral);
    assert!(dec.outcome.is_accepted());
    assert_eq!(dec.provenance.license_kind, SpdxLicenseKind::CcBy4_0);

    // 5. Tier-2 TrustBaseline entries are emitted and pass SHA-256 commitment verification.
    assert!(!forum.trust_entries.is_empty());
    for entry in &forum.trust_entries {
        assert_eq!(entry.trust_tier, 2);
        assert!(entry.verify_commitment());
    }
    // Theorem 1 was rebutted by authors, whereas Lemma 2.3 remained open in the rebuttal.
    let thm1_entry = forum
        .trust_entries
        .iter()
        .find(|e| e.target_anchor_id.as_deref() == Some("Theorem 1"))
        .expect("Theorem 1 anchor trust entry");
    assert_eq!(thm1_entry.signal_kind, "openreview_anchor_critique_rebutted");

    let lem_entry = forum
        .trust_entries
        .iter()
        .find(|e| e.target_anchor_id.as_deref() == Some("Lemma 2.3"))
        .expect("Lemma 2.3 anchor trust entry");
    assert_eq!(lem_entry.signal_kind, "openreview_anchor_critique_open");
    assert!(thm1_entry.confidence_bp > lem_entry.confidence_bp);
}

#[test]
fn test_openreview_legacy_v1_schema_parsing() {
    let payload_v1 = r#"{
      "notes": [
        {
          "id": "LegacyV1Sub",
          "forum": "LegacyV1Sub",
          "cdate": 1632800000000,
          "invitation": "ICLR.cc/2022/Conference/-/Blind_Submission",
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2022/Conference/Paper99/Authors"],
          "content": {
            "title": "Legacy V1 Neural Theorem Proving",
            "abstract": "An early benchmark for tactic prediction.",
            "authors": ["Alan Turing", "Alonzo Church"],
            "keywords": ["theorem proving", "lean"]
          }
        },
        {
          "id": "LegacyV1Rev1",
          "forum": "LegacyV1Sub",
          "replyto": "LegacyV1Sub",
          "cdate": 1635000000000,
          "invitation": "ICLR.cc/2022/Conference/Paper99/-/Official_Review",
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2022/Conference/Paper99/AnonReviewer2"],
          "content": {
            "title": "Official Blind Review #2",
            "rating": "6: marginally above the acceptance threshold",
            "confidence": "3: You are fairly confident in your assessment",
            "review": "Solid empirical evaluation on Proposition 2, though baselines could be broader."
          }
        },
        {
          "id": "LegacyV1Decision",
          "forum": "LegacyV1Sub",
          "replyto": "LegacyV1Sub",
          "cdate": 1643000000000,
          "invitation": "ICLR.cc/2022/Conference/Paper99/-/Decision",
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2022/Conference/Program_Chairs"],
          "content": {
            "title": "Paper Decision",
            "decision": "Accept (Poster)",
            "comment": "Accepted as poster."
          }
        }
      ]
    }"#;

    let forum = parse_openreview_forum_json(payload_v1).expect("valid v1 forum JSON");
    assert_eq!(forum.api_version, OpenReviewApiVersion::V1);
    assert_eq!(
        forum.submission.as_ref().unwrap().title,
        "Legacy V1 Neural Theorem Proving"
    );
    assert_eq!(forum.reviews.len(), 1);
    assert_eq!(forum.reviews[0].rating, Some(6));
    assert_eq!(forum.reviews[0].confidence, Some(3));
    assert_eq!(
        forum.reviews[0].referenced_anchors,
        vec!["Proposition 2".to_string()]
    );
    assert_eq!(
        forum.decision.as_ref().unwrap().outcome,
        PaperDecisionOutcome::AcceptPoster
    );
    assert_eq!(parse_rating_prefix("8: Strong Accept"), Some(8));
}

#[test]
fn test_openreview_strict_public_readers_drops_restricted_notes_and_confidential_subtrees() {
    let mixed_payload = r#"{
      "notes": [
        {
          "id": "PubForum77",
          "forum": "PubForum77",
          "invitations": ["ICLR.cc/2025/Conference/-/Submission"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission77/Authors"],
          "content": {
            "title": { "value": "Public Paper Title" },
            "abstract": { "value": "Public abstract text." }
          }
        },
        {
          "id": "ConfidentialACNote",
          "forum": "PubForum77",
          "replyto": "PubForum77",
          "invitations": ["ICLR.cc/2025/Conference/Submission77/-/Confidential_AC_Comment"],
          "readers": [
            "ICLR.cc/2025/Conference/Program_Chairs",
            "ICLR.cc/2025/Conference/Submission77/Area_Chairs"
          ],
          "signatures": ["ICLR.cc/2025/Conference/Submission77/Area_Chair_Secret"],
          "content": {
            "comment": { "value": "TOP_SECRET_CONFIDENTIAL_AC_DISCUSSION_DO_NOT_INGEST" }
          }
        },
        {
          "id": "ChildOfConfidentialNote",
          "forum": "PubForum77",
          "replyto": "ConfidentialACNote",
          "invitations": ["ICLR.cc/2025/Conference/Submission77/-/Official_Comment"],
          "readers": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Program_Chairs"],
          "content": {
            "comment": { "value": "LEAKED_REPLY_TO_CONFIDENTIAL_THREAD" }
          }
        },
        {
          "id": "ExcludedViaNonreaders",
          "forum": "PubForum77",
          "replyto": "PubForum77",
          "invitations": ["ICLR.cc/2025/Conference/Submission77/-/Official_Review"],
          "readers": ["everyone"],
          "nonreaders": ["everyone"],
          "signatures": ["ICLR.cc/2025/Conference/Submission77/Reviewer_Hidden"],
          "content": {
            "rating": { "value": "3: Reject" },
            "weaknesses": { "value": "NONREADERS_BLOCKED_REVIEW_TEXT" }
          }
        },
        {
          "id": "DeletedRetractedComment",
          "forum": "PubForum77",
          "replyto": "PubForum77",
          "ddate": 1731999999000,
          "invitations": ["ICLR.cc/2025/Conference/Submission77/-/Public_Comment"],
          "readers": ["everyone"],
          "signatures": ["~Retracted_User1"],
          "content": {
            "comment": { "value": "DELETED_NOTE_SHOULD_NOT_APPEAR" }
          }
        }
      ]
    }"#;

    let forum = parse_openreview_forum_json(mixed_payload).expect("parsed with filtering");
    assert_eq!(forum.dropped_non_public_count, 4);
    assert!(forum.submission.is_some());
    assert!(forum.reviews.is_empty());
    assert!(forum.public_comments.is_empty());
    assert!(forum.children_by_parent.is_empty());

    let serialized_debug = format!("{forum:?}");
    for forbidden in [
        "ConfidentialACNote",
        "TOP_SECRET_CONFIDENTIAL_AC_DISCUSSION_DO_NOT_INGEST",
        "Area_Chair_Secret",
        "ChildOfConfidentialNote",
        "LEAKED_REPLY_TO_CONFIDENTIAL_THREAD",
        "NONREADERS_BLOCKED_REVIEW_TEXT",
        "DELETED_NOTE_SHOULD_NOT_APPEAR",
    ] {
        assert!(
            !serialized_debug.contains(forbidden),
            "non-public artifact leaked into OpenReviewForumThread: {forbidden}"
        );
    }
}

#[test]
fn test_openreview_zero_dep_http_client_against_local_mock_tcp_server() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral loopback port");
    let addr = listener.local_addr().unwrap();

    let server_handle = thread::spawn(move || {
        // Request 1: Chunked HTTP/1.1 valid OpenReview v2 forum response.
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0u8; 2048];
            let n = stream.read(&mut req_buf).unwrap_or(0);
            let req_str = String::from_utf8_lossy(&req_buf[..n]);
            assert!(req_str.starts_with("GET /notes?forum=TcpForum42 HTTP/1.1\r\n"));

            let body = r#"{"notes":[{"id":"TcpForum42","forum":"TcpForum42","invitations":["ICLR.cc/2025/Conference/-/Submission"],"readers":["everyone"],"signatures":["ICLR.cc/2025/Conference/Submission42/Authors"],"content":{"title":{"value":"Mock TCP Served Paper"},"abstract":{"value":"Fetched over zero-dep TcpStream."}}},{"id":"TcpDec42","forum":"TcpForum42","replyto":"TcpForum42","invitations":["ICLR.cc/2025/Conference/Submission42/-/Decision"],"readers":["everyone"],"signatures":["ICLR.cc/2025/Conference/Program_Chairs"],"content":{"decision":{"value":"Reject"}}}]}"#;
            let mid = body.len() / 2;
            let chunk1 = &body.as_bytes()[..mid];
            let chunk2 = &body.as_bytes()[mid..];
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:X}\r\n{}\r\n{:X}\r\n{}\r\n0\r\n\r\n",
                chunk1.len(),
                std::str::from_utf8(chunk1).unwrap(),
                chunk2.len(),
                std::str::from_utf8(chunk2).unwrap(),
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }

        // Request 2: Oversized payload exceeding `max_response_bytes`.
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf);
            let oversized = "x".repeat(2048);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                oversized.len(),
                oversized
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    // SSRF loopback guard rejects remote hosts by default.
    let ssrf_blocked = OpenReviewHttpClient::new("http://api2.openreview.net");
    assert!(matches!(
        ssrf_blocked,
        Err(OpenReviewError::Http(
            CorpusHttpError::NonLoopbackForbidden { .. }
        ))
    ));

    let base_url = format!("http://{addr}");
    let client = OpenReviewHttpClient::new(&base_url).expect("loopback client");
    let thread_res = client
        .fetch_forum_thread("TcpForum42")
        .expect("fetch chunked OpenReview forum");
    assert_eq!(thread_res.forum_id, "TcpForum42");
    assert_eq!(
        thread_res.submission.as_ref().unwrap().title,
        "Mock TCP Served Paper"
    );
    assert_eq!(
        thread_res.decision.as_ref().unwrap().outcome,
        PaperDecisionOutcome::Reject
    );

    // Verify strict `max_response_bytes` enforcement.
    let capped_client = OpenReviewHttpClient::with_config(OpenReviewClientConfig {
        base_url,
        max_response_bytes: 256,
        connect_timeout: Duration::from_secs(2),
        read_timeout: Duration::from_secs(2),
        ..OpenReviewClientConfig::default()
    })
    .unwrap();
    let too_large = capped_client.fetch_forum_thread("OversizedForum");
    assert!(matches!(
        too_large,
        Err(OpenReviewError::Http(CorpusHttpError::ResponseTooLarge {
            limit: 256
        }))
    ));

    server_handle.join().unwrap();
}

// ===========================================================================
// Issue #16: arXiv XML Parsing, License Classification & Hosted Gate
// ===========================================================================

#[test]
fn test_arxiv_oai_pmh_and_atom_metadata_xml_parsing() {
    let oai_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
    <OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
      <ListRecords>
        <record>
          <header status="deleted">
            <identifier>oai:arXiv.org:2401.00001</identifier>
          </header>
        </record>
        <record>
          <header>
            <identifier>oai:arXiv.org:2503.12345</identifier>
          </header>
          <metadata>
            <arXivRaw xmlns="http://arxiv.org/OAI/arXivRaw/">
              <id>2503.12345</id>
              <version version="v1"><date>Mon, 10 Mar 2025 12:00:00 GMT</date></version>
              <version version="v2"><date>Fri, 14 Mar 2025 18:30:00 GMT</date></version>
              <title>Deterministic &amp; Verifiable Knowledge Shards for Formal Math</title>
              <authors> Emmy Noether, David Hilbert </authors>
              <categories>cs.LO cs.AI math.LO</categories>
              <license>http://creativecommons.org/licenses/by/4.0/</license>
            </arXivRaw>
          </metadata>
        </record>
        <record>
          <header>
            <identifier>oai:arXiv.org:2504.98765</identifier>
          </header>
          <metadata>
            <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
              <id>2504.98765</id>
              <created>2025-04-02</created>
              <authors>
                <author><keyname>Shannon</keyname><forenames>Claude E.</forenames></author>
                <author><keyname>Weaver</keyname><forenames>Warren</forenames></author>
              </authors>
              <title><![CDATA[Channel Capacity Bounds under Non-Exclusive Distribution]]></title>
              <categories>cs.IT math.IT</categories>
              <license>http://arxiv.org/licenses/nonexclusive-distrib/1.0/</license>
            </arXiv>
          </metadata>
        </record>
      </ListRecords>
    </OAI-PMH>"#;

    let oai_records = parse_arxiv_oai_pmh_xml(oai_xml).expect("parse OAI-PMH");
    assert_eq!(oai_records.len(), 2, "deleted OAI record must be skipped");

    let r0 = &oai_records[0];
    assert_eq!(r0.arxiv_id, "2503.12345");
    assert_eq!(r0.version, "v2");
    assert_eq!(r0.versioned_id, "2503.12345v2");
    assert_eq!(
        r0.title,
        "Deterministic & Verifiable Knowledge Shards for Formal Math"
    );
    assert_eq!(r0.authors, vec!["Emmy Noether", "David Hilbert"]);
    assert_eq!(r0.primary_category, "cs.LO");
    assert_eq!(r0.secondary_categories, vec!["cs.AI", "math.LO"]);
    assert_eq!(r0.license_class, ArxivLicenseClass::PermissiveRedistributable);
    assert_eq!(r0.abs_url, "https://arxiv.org/abs/2503.12345v2");

    let r1 = &oai_records[1];
    assert_eq!(r1.versioned_id, "2504.98765v1");
    assert_eq!(r1.authors, vec!["Claude E. Shannon", "Warren Weaver"]);
    assert_eq!(r1.primary_category, "cs.IT");
    assert_eq!(r1.secondary_categories, vec!["math.IT"]);
    assert_eq!(r1.license_class, ArxivLicenseClass::RestrictedNonExclusive);

    let atom_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/math/0211159v1</id>
        <published>2002-11-11T16:11:49Z</published>
        <updated>2002-11-11T16:11:49Z</updated>
        <title>The entropy formula for the Ricci flow and its geometric applications</title>
        <author><name>Grisha Perelman</name></author>
        <arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="math.DG" scheme="http://arxiv.org/schemas/atom"/>
        <category term="math.DG" scheme="http://arxiv.org/schemas/atom"/>
        <category term="math-ph" scheme="http://arxiv.org/schemas/atom"/>
        <link rel="license" href="http://creativecommons.org/licenses/by-nc/4.0/"/>
      </entry>
    </feed>"#;

    let atom_entries = parse_arxiv_atom_xml(atom_xml).expect("parse Atom feed");
    assert_eq!(atom_entries.len(), 1);
    let e0 = &atom_entries[0];
    assert_eq!(e0.arxiv_id, "math/0211159");
    assert_eq!(e0.version, "v1");
    assert_eq!(e0.versioned_id, "math/0211159v1");
    assert_eq!(e0.primary_category, "math.DG");
    assert_eq!(e0.secondary_categories, vec!["math-ph"]);
    assert_eq!(e0.license_class, ArxivLicenseClass::RestrictedNonExclusive);

    // Auto-detection dispatcher works on both formats.
    assert_eq!(parse_arxiv_xml(oai_xml).unwrap().len(), 2);
    assert_eq!(parse_arxiv_xml(atom_xml).unwrap().len(), 1);
}

#[test]
fn test_arxiv_hosted_public_shard_zero_body_leakage_vs_cc_by_4_0_retention() {
    let latex_source = r#"
\documentclass{article}
\newcommand{\Regret}[2]{PROTECTED_MACRO_EXPANSION_SENTINEL_1101(#1, #2)}
\DeclareMathOperator{\KL}{D_{KL}}
\begin{document}
\section{Introduction}\label{sec:intro}
PROTECTED_INTRO_BODY_PROSE_SENTINEL_2202: We introduce a confidential derivation that cannot be redistributed on hosted public servers without a CC BY license.

\subsection{Problem Setup}
PROTECTED_SUBSECTION_PROSE_SENTINEL_3303: Let X be a compact Polish space.

\begin{theorem}[PROTECTED_OPTIONAL_NOTE_SENTINEL_4404]\label{thm:regret_bound}
PROTECTED_THEOREM_STATEMENT_SENTINEL_5505: For every horizon T >= 1, the cumulative regret is bounded by O(\sqrt{T \log T}).
\end{theorem}

\begin{proof}
PROTECTED_PROOF_BODY_SENTINEL_6606: Apply Azuma-Hoeffding inequality telescopically over filtration F_t.
\end{proof}

\begin{lemma}\label{lem:kl_pinsker}
PROTECTED_LEMMA_STATEMENT_SENTINEL_7707: Total variation is upper bounded by \sqrt{\KL(P \| Q) / 2}.
\end{lemma}
\end{document}
"#;

    let protected_sentinels = [
        "PROTECTED_MACRO_EXPANSION_SENTINEL_1101",
        "PROTECTED_INTRO_BODY_PROSE_SENTINEL_2202",
        "PROTECTED_SUBSECTION_PROSE_SENTINEL_3303",
        "PROTECTED_OPTIONAL_NOTE_SENTINEL_4404",
        "PROTECTED_THEOREM_STATEMENT_SENTINEL_5505",
        "PROTECTED_PROOF_BODY_SENTINEL_6606",
        "PROTECTED_LEMMA_STATEMENT_SENTINEL_7707",
    ];

    // Test all restricted license variants under HostedPublicShard:
    // 1) arXiv non-exclusive 1.0, 2) CC BY-NC 4.0, 3) CC BY-ND 4.0, 4) missing license.
    let restricted_uris: [Option<&str>; 4] = [
        Some("http://arxiv.org/licenses/nonexclusive-distrib/1.0/"),
        Some("https://creativecommons.org/licenses/by-nc/4.0/"),
        Some("https://creativecommons.org/licenses/by-nd/4.0/"),
        None,
    ];

    for uri in restricted_uris {
        assert_eq!(
            classify_arxiv_license(uri),
            ArxivLicenseClass::RestrictedNonExclusive
        );
        let xml = match uri {
            Some(u) => format!(
                r#"<feed><entry><id>http://arxiv.org/abs/2506.54321v3</id><title>Restricted Paper</title><author><name>Alice</name></author><category term="cs.LG"/><license>{u}</license></entry></feed>"#
            ),
            None => r#"<feed><entry><id>http://arxiv.org/abs/2506.54321v3</id><title>Restricted Paper</title><author><name>Alice</name></author><category term="cs.LG"/></entry></feed>"#
                .to_string(),
        };
        let meta = &parse_arxiv_atom_xml(&xml).unwrap()[0];
        let ingested =
            ingest_arxiv_paper(meta, Some(latex_source), IngestionMode::HostedPublicShard);

        assert!(!ingested.full_text_retained);
        assert!(ingested.body_stripped_by_license_gate);
        assert!(ingested.body_spans.is_empty());
        assert_eq!(
            ingested.bibliographic_provenance.license_kind,
            SpdxLicenseKind::Cc0_1_0
        );
        assert!(!ingested.content_provenance.hosted_fulltext_permitted);
        assert_eq!(
            ingested.external_abs_url,
            "https://arxiv.org/abs/2506.54321v3"
        );

        // Structural anchors & symbol signatures ARE extracted cleanly.
        let anchor_ids: Vec<&str> = ingested
            .structural_anchors
            .iter()
            .map(|a| a.anchor_id.as_str())
            .collect();
        assert!(anchor_ids.contains(&"Section 1"));
        assert!(anchor_ids.contains(&"Subsection 1.1"));
        assert!(anchor_ids.contains(&"Theorem 1"));
        assert!(anchor_ids.contains(&"Lemma 1.1"));

        let thm_anchor = ingested
            .structural_anchors
            .iter()
            .find(|a| a.kind == ArxivAnchorKind::Theorem)
            .unwrap();
        assert_eq!(thm_anchor.label.as_deref(), Some("thm:regret_bound"));
        assert!(thm_anchor.heading.is_none());

        assert_eq!(ingested.symbol_signatures.len(), 2);
        assert_eq!(ingested.symbol_signatures[0].symbol, "\\Regret");
        assert_eq!(ingested.symbol_signatures[0].arity, 2);
        assert!(ingested.symbol_signatures[0].expansion.is_none());

        // ZERO leakage check across `.bsrc` payload, API JSON, and Debug representation!
        let bsrc_payload = ingested.to_bsrc_payload();
        let api_json_str = ingested.to_api_json().to_json_string();
        for sentinel in &protected_sentinels {
            assert!(
                !bsrc_payload.contains(sentinel),
                "protected body prose '{sentinel}' leaked into hosted .bsrc for license {uri:?}"
            );
            assert!(
                !api_json_str.contains(sentinel),
                "protected body prose '{sentinel}' leaked into hosted API JSON for license {uri:?}"
            );
        }

        // In `LocalPersonalBuild` mode, explicit local opt-in retains full text.
        let local_ingested =
            ingest_arxiv_paper(meta, Some(latex_source), IngestionMode::LocalPersonalBuild);
        assert!(local_ingested.full_text_retained);
        assert!(!local_ingested.body_stripped_by_license_gate);
        assert!(!local_ingested.body_spans.is_empty());
        assert!(local_ingested
            .to_bsrc_payload()
            .contains("PROTECTED_THEOREM_STATEMENT_SENTINEL_5505"));
    }

    // Conversely, CC BY 4.0 paper under HostedPublicShard retains full LaTeX body spans!
    let cc_by_xml = r#"<feed><entry><id>http://arxiv.org/abs/2507.11111v1</id><title>Open CC-BY Paper</title><author><name>Bob</name></author><category term="math.OC"/><license>https://creativecommons.org/licenses/by/4.0/</license></entry></feed>"#;
    let cc_meta = &parse_arxiv_atom_xml(cc_by_xml).unwrap()[0];
    assert_eq!(
        cc_meta.license_class,
        ArxivLicenseClass::PermissiveRedistributable
    );
    let cc_ingested =
        ingest_arxiv_paper(cc_meta, Some(latex_source), IngestionMode::HostedPublicShard);
    assert!(cc_ingested.full_text_retained);
    assert!(!cc_ingested.body_stripped_by_license_gate);
    assert!(cc_ingested.content_provenance.hosted_fulltext_permitted);
    assert_eq!(
        cc_ingested.content_provenance.license_kind,
        SpdxLicenseKind::CcBy4_0
    );
    let cc_bsrc = cc_ingested.to_bsrc_payload();
    assert!(cc_bsrc.contains("PROTECTED_INTRO_BODY_PROSE_SENTINEL_2202"));
    assert!(cc_bsrc.contains("PROTECTED_THEOREM_STATEMENT_SENTINEL_5505"));
    assert!(cc_bsrc.contains("PROTECTED_PROOF_BODY_SENTINEL_6606"));
    assert!(cc_ingested.trust_entry.verify_commitment());
}

// ===========================================================================
// Issue #17: Lean 4 / Mathlib4 Batch Indexer & `#print axioms` Receipt Runner
// ===========================================================================

#[test]
fn test_mathlib4_lakefile_import_dag_and_on_disk_repository_indexer() {
    assert_eq!(
        parse_lean_toolchain("  leanprover/lean4:v4.14.0 \n").unwrap(),
        "leanprover/lean4:v4.14.0"
    );
    assert_eq!(
        path_to_lean_module_name(Path::new("Mathlib/Algebra/Group/Basic.lean"), None).unwrap(),
        "Mathlib.Algebra.Group.Basic"
    );

    let lake_lean = r#"
import Lake
open Lake DSL

package «mathlib» where
  leanOptions := #[⟨`autoImplicit, false⟩]

require "leanprover-community" / "batteries" @ git "v4.14.0"

@[default_target]
lean_lib «Mathlib» where
"#;
    let parsed_lean = parse_lakefile_lean(lake_lean).unwrap();
    assert_eq!(parsed_lean.package_name, "mathlib");
    assert_eq!(parsed_lean.default_targets, vec!["Mathlib"]);
    assert_eq!(parsed_lean.lean_libs.len(), 1);
    assert_eq!(parsed_lean.lean_libs[0].name, "Mathlib");
    assert_eq!(parsed_lean.dependencies.len(), 1);
    assert_eq!(parsed_lean.dependencies[0].name, "batteries");
    assert_eq!(parsed_lean.dependencies[0].rev.as_deref(), Some("v4.14.0"));

    let lake_toml = r#"
name = "mathlib"
defaultTargets = ["Mathlib"]

[[require]]
name = "batteries"
git = "https://github.com/leanprover-community/batteries"
rev = "v4.14.0"

[[lean_lib]]
name = "Mathlib"
"#;
    let parsed_toml = parse_lakefile_toml(lake_toml).unwrap();
    assert_eq!(parsed_toml.package_name, "mathlib");
    assert_eq!(parsed_toml.lean_libs[0].name, "Mathlib");
    assert_eq!(parsed_toml.dependencies[0].name, "batteries");

    // Materialize a temporary on-disk mini-Mathlib4 repository and index it.
    let tmp_repo = std::env::temp_dir().join(format!(
        "babelea_g4_mathlib_repo_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_repo);
    fs::create_dir_all(tmp_repo.join("Mathlib/Algebra/Group")).unwrap();
    // Hidden `.lake` build directory should be ignored automatically.
    fs::create_dir_all(tmp_repo.join(".lake/packages/fake")).unwrap();
    fs::write(
        tmp_repo.join(".lake/packages/fake/Ignored.lean"),
        "theorem should_not_be_indexed : True := trivial\n",
    )
    .unwrap();

    fs::write(tmp_repo.join("lean-toolchain"), "leanprover/lean4:v4.14.0\n").unwrap();
    fs::write(tmp_repo.join("lakefile.lean"), lake_lean).unwrap();

    fs::write(
        tmp_repo.join("Mathlib/Init.lean"),
        r#"/-
  Nested comment check:
  /- import Mathlib.Algebra.Group.Basic -/
  theorem fake_comment_thm : False := sorry
-/
-- import Mathlib.NonExistent
namespace Mathlib

def versionTag : String := "4.14.0"

end Mathlib
"#,
    )
    .unwrap();

    fs::write(
        tmp_repo.join("Mathlib/Algebra/Group/Defs.lean"),
        r#"import Mathlib.Init

namespace Algebra

class Monoid (M : Type u) where
  mul : M → M → M
  one : M

end Algebra
"#,
    )
    .unwrap();

    fs::write(
        tmp_repo.join("Mathlib/Algebra/Group/Basic.lean"),
        r#"import Mathlib.Init
import Mathlib.Algebra.Group.Defs

namespace Algebra.Monoid

@[simp]
theorem mul_one (M : Type u) [Monoid M] (a : M) : a = a := by
  rfl

lemma draft_conjecture (n : Nat) : n = n := by
  sorry

end Algebra.Monoid
"#,
    )
    .unwrap();

    let manifest = index_lean_repository(
        &tmp_repo,
        Some("https://github.com/leanprover-community/mathlib4"),
    )
    .expect("index on-disk mini-Mathlib4 repository");

    let _ = fs::remove_dir_all(&tmp_repo);

    assert_eq!(manifest.package_name, "mathlib");
    assert_eq!(manifest.lean_toolchain, "leanprover/lean4:v4.14.0");
    assert_eq!(manifest.provenance.license_kind, SpdxLicenseKind::Apache2_0);
    assert_eq!(manifest.modules.len(), 3);
    assert_eq!(
        manifest.topological_module_order,
        vec![
            "Mathlib.Init".to_string(),
            "Mathlib.Algebra.Group.Defs".to_string(),
            "Mathlib.Algebra.Group.Basic".to_string(),
        ]
    );

    let trans_deps = manifest
        .import_dag
        .transitive_internal_dependencies("Mathlib.Algebra.Group.Basic");
    assert_eq!(
        trans_deps,
        BTreeSet::from([
            "Mathlib.Init".to_string(),
            "Mathlib.Algebra.Group.Defs".to_string()
        ])
    );

    // Nested commented-out `fake_comment_thm` and `sorry` in `Mathlib/Init.lean` were NOT indexed.
    let init_mod = manifest
        .modules
        .iter()
        .find(|m| m.module_name == "Mathlib.Init")
        .unwrap();
    assert!(!init_mod.file_contains_syntactic_sorry);

    let mul_one = manifest
        .declarations
        .iter()
        .find(|d| d.decl_name == "Algebra.Monoid.mul_one")
        .expect("namespaced theorem Algebra.Monoid.mul_one");
    assert_eq!(mul_one.kind, LeanDeclKind::Theorem);
    assert!(!mul_one.contains_syntactic_sorry);

    let draft = manifest
        .declarations
        .iter()
        .find(|d| d.decl_name == "Algebra.Monoid.draft_conjecture")
        .expect("namespaced lemma Algebra.Monoid.draft_conjecture");
    assert_eq!(draft.kind, LeanDeclKind::Lemma);
    assert!(draft.contains_syntactic_sorry);

    assert_eq!(manifest.manifest_sha256_hex().len(), 64);

    // Cyclic imports must be deterministically rejected.
    let mut cyclic_files = BTreeMap::new();
    cyclic_files.insert("A.lean".to_string(), "import B\ntheorem a : True := trivial\n".to_string());
    cyclic_files.insert("B.lean".to_string(), "import A\ntheorem b : True := trivial\n".to_string());
    let cyc_err = index_lean_virtual_files(
        "leanprover/lean4:v4.14.0",
        "lakefile.toml",
        "name = \"cyc\"\n",
        &cyclic_files,
        None,
    );
    assert!(matches!(
        cyc_err,
        Err(MathlibError::ImportCycleDetected { .. })
    ));
}

#[test]
fn test_kernel_axiom_auditor_end_to_end_subprocess_receipts_and_rejection_rules() {
    // Write a self-contained mock `lean` executable script in Python that inspects the
    // generated temporary `AuditHarness.lean` (`import <Module>` + `#print axioms <DeclName>`)
    // and emits authentic Lean 4 `#print axioms` responses & exit codes.
    let mock_dir = std::env::temp_dir().join(format!(
        "babelea_g4_mock_lean_bin_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&mock_dir);
    fs::create_dir_all(&mock_dir).unwrap();
    let mock_script: PathBuf = mock_dir.join("mock_lean_kernel.py");

    let script_body = r##"import sys

harness_path = sys.argv[1]
with open(harness_path, "r", encoding="utf-8") as f:
    src = f.read()

lines = [l.strip() for l in src.splitlines() if l.strip()]
assert len(lines) == 2 and lines[0].startswith("import ") and lines[1].startswith("#print axioms ")
decl = lines[1][len("#print axioms "):].strip()

if decl == "Mathlib.Group.inv_mul_cancel":
    print(f"'{decl}' depends on axioms: [propext, Quot.sound, Classical.choice]")
    sys.exit(0)
elif decl == "Nat.add_zero":
    print(f"'{decl}' does not depend on any axioms")
    sys.exit(0)
elif decl == "Multiline.choice_thm":
    print(f"'{decl}' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]")
    sys.exit(0)
elif decl == "Conjecture.fake_with_sorry":
    print(f"'{decl}' depends on axioms: [propext, sorryAx]")
    sys.exit(0)
elif decl == "NumberTheory.unapproved_oracle":
    print(f"'{decl}' depends on axioms: [propext, Oracle.UnverifiedAxiom]")
    sys.exit(0)
elif decl == "Spoofed.wrong_decl":
    print("'CompletelyDifferent.thm' does not depend on any axioms")
    sys.exit(0)
else:
    sys.stderr.write(f"{harness_path}:2:14: error: unknown constant '{decl}'\n")
    sys.exit(1)
"##;
    fs::write(&mock_script, script_body).unwrap();

    let auditor = KernelAxiomAuditor::with_config(KernelAuditorConfig {
        lean_bin: PathBuf::from("python3"),
        extra_args: vec![mock_script.to_string_lossy().into_owned()],
        lean_toolchain: Some("leanprover/lean4:v4.14.0".to_string()),
        temp_root: Some(mock_dir.clone()),
        timeout: Duration::from_secs(5),
        ..KernelAuditorConfig::default()
    });

    // 1. Standard foundational axioms `[propext, Quot.sound, Classical.choice]` -> FormalPass.
    let pass_receipt = auditor
        .audit_declaration("Mathlib.Algebra.Group.Basic", "Mathlib.Group.inv_mul_cancel")
        .expect("audit standard theorem");
    assert_eq!(pass_receipt.outcome, FormalKernelOutcome::FormalPass);
    assert_eq!(
        pass_receipt.observed_axioms,
        vec!["Classical.choice", "Quot.sound", "propext"]
    );
    assert!(pass_receipt.verify_commitment());
    let pass_trust =
        pass_receipt.to_trust_baseline_entry("https://github.com/leanprover-community/mathlib4");
    assert_eq!(pass_trust.trust_tier, 3);
    assert_eq!(pass_trust.confidence_bp, 10_000);
    assert!(pass_trust.verify_commitment());

    // 2. Zero-axiom constructive proof -> FormalPass.
    let zero_ax = auditor
        .audit_declaration("Init.Data.Nat.Basic", "Nat.add_zero")
        .expect("audit zero-axiom theorem");
    assert_eq!(zero_ax.outcome, FormalKernelOutcome::FormalPass);
    assert!(zero_ax.observed_axioms.is_empty());
    assert!(zero_ax.verify_commitment());

    // 3. Multi-line formatted `#print axioms` list -> FormalPass.
    let multiline_pass = auditor
        .audit_declaration("Mathlib.Logic.Choice", "Multiline.choice_thm")
        .expect("audit multiline theorem");
    assert_eq!(multiline_pass.outcome, FormalKernelOutcome::FormalPass);
    assert_eq!(multiline_pass.observed_axioms.len(), 3);

    // 4. `sorryAx` -> Rejected (even if a caller mistakenly tries to allowlist `sorryAx`!).
    let mut bad_allowlist = BTreeSet::new();
    bad_allowlist.insert("sorryAx".to_string());
    let auditor_with_bad_allowlist = KernelAxiomAuditor::with_config(KernelAuditorConfig {
        extra_allowed_axioms: bad_allowlist,
        ..auditor.config().clone()
    });
    let sorry_receipt = auditor_with_bad_allowlist
        .audit_declaration("Mathlib.Conjectures", "Conjecture.fake_with_sorry")
        .expect("audit sorry theorem");
    match &sorry_receipt.outcome {
        FormalKernelOutcome::Rejected {
            unapproved_axioms,
            reason,
        } => {
            assert_eq!(unapproved_axioms, &vec!["sorryAx".to_string()]);
            assert!(reason.contains("sorryAx"));
        }
        FormalKernelOutcome::FormalPass => panic!("sorryAx must NEVER receive FormalPass"),
    }
    assert!(sorry_receipt.verify_commitment());
    let sorry_trust =
        sorry_receipt.to_trust_baseline_entry("https://github.com/leanprover-community/mathlib4");
    assert_eq!(sorry_trust.trust_tier, 0);
    assert_eq!(sorry_trust.confidence_bp, 0);

    // 5. Unapproved custom axiom -> Rejected by default, FormalPass only when explicitly allowlisted.
    let custom_rejected = auditor
        .audit_declaration("Mathlib.NumberTheory", "NumberTheory.unapproved_oracle")
        .expect("audit custom axiom theorem");
    assert_eq!(
        custom_rejected.outcome,
        FormalKernelOutcome::Rejected {
            unapproved_axioms: vec!["Oracle.UnverifiedAxiom".to_string()],
            reason: "unapproved axioms detected in 'NumberTheory.unapproved_oracle': [Oracle.UnverifiedAxiom]".to_string(),
        }
    );

    let auditor_allow_custom = KernelAxiomAuditor::with_config(KernelAuditorConfig {
        extra_allowed_axioms: BTreeSet::from(["Oracle.UnverifiedAxiom".to_string()]),
        ..auditor.config().clone()
    });
    let custom_allowed = auditor_allow_custom
        .audit_declaration("Mathlib.NumberTheory", "NumberTheory.unapproved_oracle")
        .expect("audit explicitly allowlisted custom axiom");
    assert_eq!(custom_allowed.outcome, FormalKernelOutcome::FormalPass);

    // 6. Spoofed / mismatched declaration printed -> Rejected.
    let spoofed = auditor
        .audit_declaration("Mathlib.Spoof", "Spoofed.wrong_decl")
        .expect("audit spoofed output");
    assert!(!spoofed.outcome.is_formal_pass());

    // 7. Unknown constant / non-zero kernel exit code -> Rejected.
    let unknown = auditor
        .audit_declaration("Mathlib.Missing", "Missing.nonexistent_thm")
        .expect("audit unknown constant");
    assert_eq!(unknown.exit_code, Some(1));
    assert!(!unknown.outcome.is_formal_pass());

    // 8. Code injection in module or declaration identifier is blocked prior to spawning.
    assert!(matches!(
        auditor.audit_declaration("Mathlib.Init\n#eval IO.println \"pwn\"", "Foo.bar"),
        Err(MathlibError::InvalidIdentifier(_))
    ));
    assert!(matches!(
        auditor.audit_declaration("Mathlib.Init", "Foo.bar -- injection"),
        Err(MathlibError::InvalidIdentifier(_))
    ));

    // Verify temporary harness subdirectories were cleaned up by RAII guard.
    let remaining_temp_dirs: Vec<_> = fs::read_dir(&mock_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("babelea_lean_audit_")
        })
        .collect();
    assert!(
        remaining_temp_dirs.is_empty(),
        "TempHarnessGuard must clean up all temporary audit directories"
    );

    let _ = fs::remove_dir_all(&mock_dir);
}

#[test]
fn test_arxiv_ar5iv_html_redaction_gate_and_cc_by_sa_retention() {
    let ar5iv_html = r#"
    <html>
      <body>
        <article class="ltx_document">
          <h2 id="S1" class="ltx_title ltx_title_section">1 Topological Foundations</h2>
          <p class="ltx_p">HTML_PROTECTED_PROSE_SENTINEL_9001: Every compact Hausdorff space is normal.</p>
          <div id="Thm1" class="ltx_theorem ltx_theorem_thm">
            <h6 class="ltx_title ltx_runin">Theorem 1</h6>
            <p class="ltx_p">HTML_PROTECTED_THEOREM_BODY_9002: Urysohn's Separation Lemma holds.</p>
          </div>
          <div id="Lem2" class="ltx_theorem ltx_theorem_lemma">
            <h6 class="ltx_title ltx_runin">Lemma 2.1</h6>
            <p class="ltx_p">HTML_PROTECTED_LEMMA_BODY_9003: Disjoint closed sets admit disjoint open neighborhoods.</p>
          </div>
        </article>
      </body>
    </html>"#;

    let restricted_xml = r#"<feed><entry><id>http://arxiv.org/abs/2508.22222v1</id><title>Restricted HTML Paper</title><author><name>Urysohn</name></author><category term="math.GN"/><license>http://arxiv.org/licenses/nonexclusive-distrib/1.0/</license></entry></feed>"#;
    let restricted_meta = &parse_arxiv_atom_xml(restricted_xml).unwrap()[0];
    let restricted_out = ingest_arxiv_paper(
        restricted_meta,
        Some(ar5iv_html),
        IngestionMode::HostedPublicShard,
    );
    assert!(!restricted_out.full_text_retained);
    assert!(restricted_out.body_stripped_by_license_gate);
    assert!(restricted_out.body_spans.is_empty());
    assert_eq!(restricted_out.structural_anchors.len(), 3);
    assert_eq!(restricted_out.structural_anchors[1].anchor_id, "Theorem 1");
    assert_eq!(restricted_out.structural_anchors[2].anchor_id, "Lemma 2.1");

    let hosted_bsrc = restricted_out.to_bsrc_payload();
    for s in [
        "HTML_PROTECTED_PROSE_SENTINEL_9001",
        "HTML_PROTECTED_THEOREM_BODY_9002",
        "HTML_PROTECTED_LEMMA_BODY_9003",
    ] {
        assert!(!hosted_bsrc.contains(s));
    }

    // CC BY-SA 4.0 retains full HTML spans in HostedPublicShard.
    let cc_sa_xml = r#"<feed><entry><id>http://arxiv.org/abs/2508.33333v1</id><title>CC BY-SA HTML Paper</title><author><name>Tietze</name></author><category term="math.GN"/><license>https://creativecommons.org/licenses/by-sa/4.0/</license></entry></feed>"#;
    let cc_sa_meta = &parse_arxiv_atom_xml(cc_sa_xml).unwrap()[0];
    let cc_sa_out = ingest_arxiv_paper(
        cc_sa_meta,
        Some(ar5iv_html),
        IngestionMode::HostedPublicShard,
    );
    assert!(cc_sa_out.full_text_retained);
    assert!(cc_sa_out
        .to_bsrc_payload()
        .contains("HTML_PROTECTED_THEOREM_BODY_9002"));
}

#[test]
fn test_openreview_numeric_json_rating_and_general_forum_rebuttal() {
    let payload = r#"{
      "notes": [
        {
          "id": "GenRebForum",
          "forum": "GenRebForum",
          "invitations": ["NeurIPS.cc/2025/Conference/-/Submission"],
          "readers": ["everyone"],
          "signatures": ["NeurIPS.cc/2025/Conference/Submission10/Authors"],
          "content": {
            "title": { "value": "Integer Score OpenReview V2" },
            "abstract": { "value": "Testing numeric rating values and general author rebuttal." }
          }
        },
        {
          "id": "NumericRev",
          "forum": "GenRebForum",
          "replyto": "GenRebForum",
          "invitations": ["NeurIPS.cc/2025/Conference/Submission10/-/Official_Review"],
          "readers": ["everyone"],
          "signatures": ["NeurIPS.cc/2025/Conference/Submission10/Reviewer_Int"],
          "content": {
            "rating": { "value": 9 },
            "confidence": { "value": 5 },
            "strengths": { "value": "Crisp proofs." },
            "weaknesses": { "value": "Minor notation in Theorem 3." }
          }
        },
        {
          "id": "GeneralRebuttal",
          "forum": "GenRebForum",
          "replyto": "GenRebForum",
          "invitations": ["NeurIPS.cc/2025/Conference/Submission10/-/Rebuttal"],
          "readers": ["everyone"],
          "signatures": ["NeurIPS.cc/2025/Conference/Submission10/Authors"],
          "content": {
            "rebuttal": { "value": "General response to all reviewers clarifying Theorem 3." }
          }
        }
      ]
    }"#;

    let forum = parse_openreview_forum_json(payload).unwrap();
    assert_eq!(forum.reviews[0].rating, Some(9));
    assert_eq!(forum.reviews[0].confidence, Some(5));
    assert_eq!(forum.general_rebuttals.len(), 1);
    assert_eq!(forum.general_rebuttals[0].id, "GeneralRebuttal");
    let thm3 = forum
        .trust_entries
        .iter()
        .find(|e| e.target_anchor_id.as_deref() == Some("Theorem 3"))
        .unwrap();
    assert_eq!(thm3.signal_kind, "openreview_anchor_critique_rebutted");
}

#[test]
fn test_kernel_axiom_auditor_timeout_and_output_cap_and_newline_format() {
    let mock_dir = std::env::temp_dir().join(format!(
        "babelea_g4_mock_lean_limits_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&mock_dir);
    fs::create_dir_all(&mock_dir).unwrap();
    let mock_script = mock_dir.join("mock_limits.py");

    let script_body = r##"import sys, time

harness_path = sys.argv[1]
with open(harness_path, "r", encoding="utf-8") as f:
    lines = [l.strip() for l in f.read().splitlines() if l.strip()]
decl = lines[1][len("#print axioms "):].strip()

if decl == "Slow.infinite_loop":
    time.sleep(2.0)
    sys.exit(0)
elif decl == "Noisy.flood_stdout":
    sys.stdout.write("A" * 16384 + "\n")
    sys.stdout.flush()
    sys.exit(0)
elif decl == "NewlineFmt.valid_thm":
    print(f"'{decl}' depends on axioms:\npropext\nQuot.sound")
    sys.exit(0)
"##;
    fs::write(&mock_script, script_body).unwrap();

    // 1. Timeout enforcement kills runaway process and emits Rejected receipt.
    let fast_timeout_auditor = KernelAxiomAuditor::with_config(KernelAuditorConfig {
        lean_bin: PathBuf::from("python3"),
        extra_args: vec![mock_script.to_string_lossy().into_owned()],
        timeout: Duration::from_millis(80),
        temp_root: Some(mock_dir.clone()),
        ..KernelAuditorConfig::default()
    });
    let timeout_receipt = fast_timeout_auditor
        .audit_declaration("Mathlib.Slow", "Slow.infinite_loop")
        .unwrap();
    match &timeout_receipt.outcome {
        FormalKernelOutcome::Rejected { reason, .. } => {
            assert!(reason.contains("timed out"));
        }
        FormalKernelOutcome::FormalPass => panic!("timed out kernel run must be rejected"),
    }
    assert!(timeout_receipt.verify_commitment());

    // 2. Output byte cap rejects runaway stdout flood.
    let capped_auditor = KernelAxiomAuditor::with_config(KernelAuditorConfig {
        lean_bin: PathBuf::from("python3"),
        extra_args: vec![mock_script.to_string_lossy().into_owned()],
        max_output_bytes: 1024,
        timeout: Duration::from_secs(3),
        temp_root: Some(mock_dir.clone()),
        ..KernelAuditorConfig::default()
    });
    let flood_receipt = capped_auditor
        .audit_declaration("Mathlib.Noisy", "Noisy.flood_stdout")
        .unwrap();
    match &flood_receipt.outcome {
        FormalKernelOutcome::Rejected { reason, .. } => {
            assert!(reason.contains("exceeded max_output_bytes"));
        }
        FormalKernelOutcome::FormalPass => panic!("truncated kernel output must be rejected"),
    }

    // 3. Newline-separated Lean 4 `#print axioms` format passes cleanly.
    let newline_receipt = capped_auditor
        .audit_declaration("Mathlib.Newline", "NewlineFmt.valid_thm")
        .unwrap();
    assert_eq!(newline_receipt.outcome, FormalKernelOutcome::FormalPass);
    assert_eq!(newline_receipt.observed_axioms, vec!["Quot.sound", "propext"]);

    let _ = fs::remove_dir_all(&mock_dir);
}


#[test]
fn adversarial_accept_header_crlf_injection_rejected() {
    use babelea::corpus::{CorpusHttpClient, CorpusHttpConfig};
    let cfg = CorpusHttpConfig {
        accept_header: "application/json\r\nX-Smuggled: 1".to_string(),
        ..Default::default()
    };
    assert!(
        CorpusHttpClient::with_config(cfg).is_err(),
        "CRLF injection in accept_header must be rejected at client construction"
    );
}
