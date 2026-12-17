//! Phase G5 Integration Tests (`tests/phase_g5_hosted_platform.rs`)
//!
//! End-to-end TCP HTTP/1.1 & Streamable MCP verification for Issues #18, #19, #20, #21:
//! - Multi-shard read-only `OverlayEngine` (`Arc<RwLock<...>>`) concurrent `POST /mcp` queries
//!   with deterministic `BproofCertificate` provenance and `GET /healthz` snapshot generation.
//! - Public MCP write/destructive RPC blocking (`403 Forbidden`) and `max_body_bytes` enforcement
//!   (`413 Payload Too Large` on oversized `Content-Length` and `Transfer-Encoding: chunked`).
//! - Pure-Rust RFC 2104 HMAC-SHA256 `SignedActorToken` auth (GitHub / ORCID / OpenReview),
//!   unauthenticated / tampered / expired rejection (`401`), and spoofed `--actor` rejection (`403`).
//! - Verification-backed vote validation (`400` on missing/zero `artifact_sha256` or missing
//!   `repo_or_log_ref` / `counterexample_note`), idempotency per `(provider, principal_id, target)`,
//!   and `DELETE /v1/votes` revocation.
//! - Token-bucket rate limiting (`429 Too Many Requests` + `Retry-After` header).
//! - `GET /v1/papers/<paper_id>/trust`, `GET /v1/claims/<occ_id>/badge` Shields.io badges,
//!   admin Tier-1 receipt append (`POST /v1/admin/receipts`), and `verify_audit_chain()` integrity.

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::hosted::{
    verify_audit_chain, ActorClaims, AuditChainError, AuthProvider, GatewayConfig, HostedGateway,
    HostedShard, RateLimitConfig, SignedActorToken,
};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::serve::bproof::hash256;
use babelea::serve::bproof::hex_encode_32;
use babelea::serve::{parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::O200kTokenizer;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;

const TEST_SECRET: &[u8] = b"babelea-genius-phase-g5-test-hmac-secret-2026";
const FIXED_NOW_UNIX: u64 = 1_800_000_000;

struct RawHttpResponse {
    status: u16,
    headers: BTreeMap<String, String>,
    body: String,
}

impl RawHttpResponse {
    fn json(&self) -> JsonVal {
        parse_json(&self.body).unwrap_or_else(|e| {
            panic!(
                "expected valid JSON body (status {}): {e}\nraw body: {}",
                self.status, self.body
            )
        })
    }
}

fn send_raw_http(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> RawHttpResponse {
    let mut stream = TcpStream::connect(addr).expect("connect to ephemeral HostedGateway");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();

    let mut req = format!("{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    let has_cl = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
    let has_te = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"));
    if !has_cl && !has_te && (!body.is_empty() || method == "POST") {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");

    stream.write_all(req.as_bytes()).unwrap();
    if !body.is_empty() {
        // Ignore broken-pipe on oversized payload tests where server rejects early with 413.
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    parse_raw_http_response(&raw)
}

fn parse_raw_http_response(raw: &[u8]) -> RawHttpResponse {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response missing CRLFCRLF");
    let head_str = std::str::from_utf8(&raw[..split]).expect("valid UTF-8 response headers");
    let body_str = String::from_utf8_lossy(&raw[split + 4..]).into_owned();

    let mut lines = head_str.lines();
    let status_line = lines.next().expect("missing HTTP status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("missing HTTP status code")
        .parse()
        .expect("numeric HTTP status code");

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    RawHttpResponse {
        status,
        headers,
        body: body_str,
    }
}

fn build_academic_shards() -> Vec<HostedShard> {
    let tok_o200k = O200kTokenizer::new();
    let recorded_day = (FIXED_NOW_UNIX / 86_400) as i64 - 5;

    // Shard 0: arXiv corpus with source spans for deterministic Bproof issuance.
    let s0_f1 =
        "Theorem 3.1 in arXiv:2503.12345v2 proves minimax convergence rate O(1/sqrt(T)) under spectral gap.";
    let s0_f2 =
        "Lemma 4.2 in arXiv:2503.12345v2 establishes Lipschitz variance bound 0.0125 on benchmark suite.";
    let s0_src = format!("{s0_f1}\n{s0_f2}\n");
    let f2_off = s0_f1.len() + 1;

    let mut store0 = Store::new();
    let mut index0 = Index::new();
    ingest_raw_facts(
        &mut store0,
        &mut index0,
        &tok_o200k,
        &[
            RawFact {
                statement: s0_f1.to_string(),
                source_span: (0, s0_f1.len()),
                aliases: vec![],
                title: Some("arXiv:2503.12345v2".to_string()),
            },
            RawFact {
                statement: s0_f2.to_string(),
                source_span: (f2_off, f2_off + s0_f2.len()),
                aliases: vec![],
                title: Some("arXiv:2503.12345v2".to_string()),
            },
        ],
        "arxiv_cs_lg",
        recorded_day,
    );
    let bpack0 = Bpack::from_bytes(compile_to_bytes(
        &store0,
        &index0,
        &tok_o200k,
        &BuildOptions::default(),
    ))
    .unwrap();
    let shard0 = HostedShard::with_bsrc(
        "shard-arxiv",
        Arc::new(RwLock::new(OverlayEngine::from_bpack(bpack0))),
        s0_src.into_bytes(),
    );

    // Shard 1: Mathlib4 formal theorem shard with source spans.
    let s1_f1 =
        "Mathlib4 declaration MeasureTheory.integral_mono_ae is kernel verified with zero sorry axioms.";
    let s1_f2 =
        "Mathlib4 declaration TopologicalSpace.compact_iff_finite_subcover holds in general Hausdorff spaces.";
    let s1_src = format!("{s1_f1}\n{s1_f2}\n");
    let s1_f2_off = s1_f1.len() + 1;
    let mut store1 = Store::new();
    let mut index1 = Index::new();
    ingest_raw_facts(
        &mut store1,
        &mut index1,
        &tok_o200k,
        &[
            RawFact {
                statement: s1_f1.to_string(),
                source_span: (0, s1_f1.len()),
                aliases: vec![],
                title: Some("Mathlib4".to_string()),
            },
            RawFact {
                statement: s1_f2.to_string(),
                source_span: (s1_f2_off, s1_f2_off + s1_f2.len()),
                aliases: vec![],
                title: Some("Mathlib4".to_string()),
            },
        ],
        "mathlib4",
        recorded_day,
    );
    let bpack1 = Bpack::from_bytes(compile_to_bytes(
        &store1,
        &index1,
        &tok_o200k,
        &BuildOptions::default(),
    ))
    .unwrap();
    let shard1 = HostedShard::with_bsrc(
        "shard-mathlib4",
        Arc::new(RwLock::new(OverlayEngine::from_bpack(bpack1))),
        s1_src.into_bytes(),
    );

    vec![shard0, shard1]
}

fn default_test_config() -> GatewayConfig {
    GatewayConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        worker_threads: 4,
        max_queue_depth: 128,
        max_header_bytes: 8 * 1024,
        max_body_bytes: 64 * 1024,
        read_timeout: Duration::from_secs(3),
        write_timeout: Duration::from_secs(3),
        max_keepalive_requests: 16,
        rate_limit: RateLimitConfig {
            capacity: 500,
            refill_per_sec: 100.0,
            max_buckets: 1024,
        },
        auth_secret: TEST_SECRET.to_vec(),
    }
}

fn issue_token(
    provider: AuthProvider,
    principal: &str,
    handle: &str,
    org: Option<&str>,
    is_admin: bool,
) -> String {
    let claims = ActorClaims::new(
        provider,
        principal,
        handle,
        org.map(str::to_string),
        FIXED_NOW_UNIX - 60,
        FIXED_NOW_UNIX + 3600,
    )
    .with_admin(is_admin);
    SignedActorToken::issue_string(TEST_SECRET, &claims).expect("issue SignedActorToken")
}

#[test]
fn issue_19_healthz_concurrent_multishard_mcp_bproof_and_write_blocking() {
    let mut gw = HostedGateway::start_shards(build_academic_shards(), default_test_config())
        .expect("start HostedGateway on 127.0.0.1:0");
    gw.state().set_clock_override_unix(FIXED_NOW_UNIX);
    let addr = gw.local_addr();
    assert!(gw.port() > 0);

    // 1. GET /healthz atomic snapshot generation
    let health = send_raw_http(addr, "GET", "/healthz", &[], &[]);
    assert_eq!(health.status, 200);
    let hj = health.json();
    assert_eq!(hj.get("status").and_then(JsonVal::as_str), Some("ok"));
    assert_eq!(hj.get("epoch").and_then(JsonVal::as_u64), Some(0));
    assert_eq!(hj.get("shard_count").and_then(JsonVal::as_u64), Some(2));
    let shard_sha = hj
        .get("shard_sha256")
        .and_then(JsonVal::as_str)
        .expect("shard_sha256");
    assert_eq!(shard_sha.len(), 64);
    assert_ne!(shard_sha, &"0".repeat(64));
    assert_eq!(
        hj.get("ledger_head_sha256").and_then(JsonVal::as_str),
        Some("0000000000000000000000000000000000000000000000000000000000000000")
    );

    // 2. Concurrent POST /mcp read queries across multi-shard OverlayEngine readers + Bproof verification
    let mut join_handles = Vec::new();
    for worker_id in 0..12usize {
        join_handles.push(thread::spawn(move || {
            let query_str = if worker_id % 2 == 0 {
                "minimax convergence spectral gap"
            } else {
                "MeasureTheory integral_mono_ae kernel verified"
            };
            let rpc_body = format!(
                r#"{{"jsonrpc":"2.0","id":{worker_id},"method":"tools/call","params":{{"name":"babelea_query","arguments":{{"query":"{query_str}","include_bproof":true}}}}}}"#
            );
            let resp = send_raw_http(
                addr,
                "POST",
                "/mcp",
                &[("Content-Type", "application/json")],
                rpc_body.as_bytes(),
            );
            assert_eq!(resp.status, 200);
            let j = resp.json();
            let structured = j
                .get("result")
                .and_then(|r| r.get("structuredContent"))
                .expect("structuredContent in MCP tools/call");
            let pack_text = structured
                .get("pack_text")
                .and_then(JsonVal::as_str)
                .unwrap_or("");
            if worker_id % 2 == 0 {
                assert!(pack_text.contains("minimax convergence"));
            } else {
                assert!(pack_text.contains("integral_mono_ae"), "unexpected structured: {}", structured.to_json_string());
            }
            let bproof = structured.get("bproof").expect("bproof object");
            let cert_hex = bproof
                .get("certificate_hex")
                .and_then(JsonVal::as_str)
                .expect("certificate_hex")
                .to_string();
            let commit_hex = bproof
                .get("commitment_digest_hex")
                .and_then(JsonVal::as_str)
                .expect("commitment_digest_hex")
                .to_string();
            let hit_shard = bproof
                .get("shard_id")
                .and_then(JsonVal::as_str)
                .expect("shard_id")
                .to_string();

            // Verify issued BproofCertificate offline over POST /mcp!
            let verify_body = format!(
                r#"{{"jsonrpc":"2.0","id":999,"method":"babelea/verify_proof","params":{{"shard_id":"{hit_shard}","certificate_hex":"{cert_hex}"}}}}"#
            );
            let v_resp = send_raw_http(
                addr,
                "POST",
                "/mcp",
                &[("Content-Type", "application/json")],
                verify_body.as_bytes(),
            );
            assert_eq!(v_resp.status, 200);
            let vj = v_resp.json();
            assert_eq!(
                vj.get("result")
                    .and_then(|r| r.get("valid"))
                    .and_then(JsonVal::as_bool),
                Some(true)
            );
            (worker_id % 2, commit_hex)
        }));
    }

    let mut even_commit: Option<String> = None;
    let mut odd_commit: Option<String> = None;
    for h in join_handles {
        let (parity, commit) = h.join().expect("worker thread panicked");
        if parity == 0 {
            if let Some(ref prev) = even_commit {
                assert_eq!(prev, &commit, "Bproof commitment must be deterministic");
            }
            even_commit = Some(commit);
        } else {
            if let Some(ref prev) = odd_commit {
                assert_eq!(prev, &commit, "Bproof commitment must be deterministic");
            }
            odd_commit = Some(commit);
        }
    }

    // 3. Streamable MCP SSE mode (`Accept: text/event-stream`) & JSON-RPC notification (`202 Accepted`)
    let sse_resp = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[
            ("Content-Type", "application/json"),
            ("Accept", "text/event-stream"),
        ],
        br#"{"jsonrpc":"2.0","id":42,"method":"babelea/stats","params":{}}"#,
    );
    assert_eq!(sse_resp.status, 200);
    assert!(sse_resp
        .headers
        .get("content-type")
        .unwrap()
        .contains("text/event-stream"));
    assert!(sse_resp.body.starts_with("event: message\ndata: "));
    let sse_data = sse_resp
        .body
        .trim_start_matches("event: message\ndata: ")
        .trim();
    let sse_json = parse_json(sse_data).expect("valid SSE JSON-RPC frame");
    assert_eq!(
        sse_json
            .get("result")
            .and_then(|r| r.get("total_live"))
            .and_then(JsonVal::as_u64),
        Some(4)
    );

    let notif_resp = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[("Content-Type", "application/json")],
        br#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
    );
    assert_eq!(notif_resp.status, 202);

    // 4. Public POST /mcp MUST strictly block all destructive / write RPC methods (403 Forbidden)
    let blocked_payloads = [
        r#"{"jsonrpc":"2.0","id":1,"method":"babelea/upsert","params":{"text":"injected poison fact"}}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_upsert","arguments":{"text":"injected poison fact"}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"babelea/tombstone","params":{"fact_id":1}}"#,
        r#"{"jsonrpc":"2.0","id":4,"method":"babelea/compact","params":{}}"#,
        r#"{"jsonrpc":"2.0","id":5,"method":"babelea/web_search","params":{"query":"ssrf"}}"#,
        r#"{"jsonrpc":"2.0","id":6,"method":"babelea/query","params":{"query":"minimax","session_id":"s1","kv_delta":true}}"#,
        r#"{"jsonrpc":"2.0","id":7,"method":"babelea/issue_proof","params":{"query":"minimax","out_proof_path":"escape.bproof"}}"#,
    ];
    for payload in blocked_payloads {
        let b_resp = send_raw_http(
            addr,
            "POST",
            "/mcp",
            &[("Content-Type", "application/json")],
            payload.as_bytes(),
        );
        assert_eq!(
            b_resp.status, 403,
            "expected 403 Forbidden for write payload: {payload}"
        );
        let bj = b_resp.json();
        assert!(bj.get("error").is_some());
    }

    // Verify shard digest and live fact count remain completely unchanged after blocked writes.
    let health_after = send_raw_http(addr, "GET", "/healthz", &[], &[]).json();
    assert_eq!(
        health_after.get("shard_sha256").and_then(JsonVal::as_str),
        Some(shard_sha)
    );
    gw.shutdown();
}

#[test]
fn issue_19_enforces_max_body_bytes_413_on_content_length_and_chunked() {
    let mut cfg = default_test_config();
    cfg.max_body_bytes = 512;
    let mut gw = HostedGateway::start_shards(build_academic_shards(), cfg).unwrap();
    let addr = gw.local_addr();

    // Oversized Content-Length -> 413 Payload Too Large
    let big_body = vec![b'x'; 2048];
    let resp_cl = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[("Content-Type", "application/json")],
        &big_body,
    );
    assert_eq!(resp_cl.status, 413);

    // Oversized Transfer-Encoding: chunked -> 413 Payload Too Large
    let chunk_payload = format!("300\r\n{}\r\n0\r\n\r\n", "a".repeat(0x300));
    let resp_chunked = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[
            ("Content-Type", "application/json"),
            ("Transfer-Encoding", "chunked"),
        ],
        chunk_payload.as_bytes(),
    );
    assert_eq!(resp_chunked.status, 413);

    gw.shutdown();
}

#[test]
fn issue_20_21_auth_spoof_rejection_backed_votes_idempotency_badges_and_audit_chain() {
    let mut gw =
        HostedGateway::start_shards(build_academic_shards(), default_test_config()).unwrap();
    gw.state().set_clock_override_unix(FIXED_NOW_UNIX);
    let addr = gw.local_addr();

    let paper_id = "arXiv:2503.12345v2";
    let occ_id = "occ:2503.12345v2#thm3_1";

    let gh_alice = issue_token(
        AuthProvider::GitHub,
        "gh_1001",
        "alice_ml",
        Some("ETH Zurich"),
        false,
    );
    let orcid_bob = issue_token(
        AuthProvider::Orcid,
        "0000-0002-1825-0097",
        "bob_formal",
        Some("University of Tokyo"),
        false,
    );
    let openrev_carol = issue_token(
        AuthProvider::OpenReview,
        "~Carol_Chen1",
        "carol_chen",
        Some("Stanford University"),
        false,
    );
    let admin_tok = issue_token(
        AuthProvider::GitHub,
        "gh_admin_0",
        "babelea_admin",
        Some("Babelea Foundation"),
        true,
    );

    // 1. Unauthenticated vote (even with self-declared `?actor=...` & body `"actor"`) -> 401
    let unauth_resp = send_raw_http(
        addr,
        "POST",
        "/v1/votes?actor=github:gh_1001",
        &[("Content-Type", "application/json")],
        br#"{"actor":"github:gh_1001","paper_id":"arXiv:2503.12345v2","kind":"Upvote"}"#,
    );
    assert_eq!(unauth_resp.status, 401);

    // 2. Tampered HMAC signature (flip last hex char) -> 401
    let mut tampered_tok = gh_alice.clone();
    let last_ch = tampered_tok.pop().unwrap();
    tampered_tok.push(if last_ch == 'a' { 'b' } else { 'a' });
    let tampered_hdr = format!("Bearer {tampered_tok}");
    let tampered_resp = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &tampered_hdr),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","kind":"Upvote"}"#,
    );
    assert_eq!(tampered_resp.status, 401);

    // 3. Valid Bearer token attempting to spoof another `--actor` in query, header, or body -> 403
    let alice_hdr = format!("Bearer {gh_alice}");
    let spoof_query = send_raw_http(
        addr,
        "POST",
        "/v1/votes?--actor=orcid:0000-0002-1825-0097",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","kind":"Upvote"}"#,
    );
    assert_eq!(spoof_query.status, 403);

    let spoof_body = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"actor":"openreview:~Carol_Chen1","paper_id":"arXiv:2503.12345v2","kind":"Upvote"}"#,
    );
    assert_eq!(spoof_body.status, 403);

    // 4. Non-admin token attempting POST /v1/admin/receipts -> 403
    let non_admin_receipt = send_raw_http(
        addr,
        "POST",
        "/v1/admin/receipts",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"kind":"peer_review","paper_id":"arXiv:2503.12345v2","venue":"ICLR 2026","decision":"Accept","mean_rating":8.5,"review_count":4}"#,
    );
    assert_eq!(non_admin_receipt.status, 403);

    // 5. BackedEndorsement missing artifact_sha256, zero artifact_sha256, or missing repo_or_log_ref -> 400
    let bad_endorse_1 = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","occ_id":"occ:2503.12345v2#thm3_1","kind":"BackedEndorsement","repo_or_log_ref":"https://github.com/eth/repro"}"#,
    );
    assert_eq!(bad_endorse_1.status, 400);

    let bad_endorse_zero = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","occ_id":"occ:2503.12345v2#thm3_1","kind":"BackedEndorsement","artifact_sha256":"0000000000000000000000000000000000000000000000000000000000000000","repo_or_log_ref":"https://github.com/eth/repro"}"#,
    );
    assert_eq!(bad_endorse_zero.status, 400);

    let bad_dispute_empty = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","occ_id":"occ:2503.12345v2#thm3_1","kind":"BackedDispute","counterexample_note":"   "}"#,
    );
    assert_eq!(bad_dispute_empty.status, 400);

    // Initial badge before any votes -> "unverified"
    let badge_url = "/v1/claims/occ%3A2503.12345v2%23thm3_1/badge";
    let init_badge = send_raw_http(addr, "GET", badge_url, &[], &[]).json();
    assert_eq!(
        init_badge.get("schemaVersion").and_then(JsonVal::as_u64),
        Some(1)
    );
    assert_eq!(
        init_badge.get("label").and_then(JsonVal::as_str),
        Some("Babelea-Genius")
    );
    assert_eq!(
        init_badge.get("message").and_then(JsonVal::as_str),
        Some("unverified")
    );

    // 6. Submit 3 independent BackedEndorsements (Alice, Bob, Carol) + verify idempotent update by Alice
    let art_a = hex_encode_32(&hash256(b"alice-repro-log-v1"));
    let art_a2 = hex_encode_32(&hash256(b"alice-repro-log-v2"));
    let art_b = hex_encode_32(&hash256(b"bob-repro-log"));
    let art_c = hex_encode_32(&hash256(b"carol-repro-log"));

    for (hdr, art, repo) in [
        (&alice_hdr, &art_a, "https://github.com/alice/repro/commit/111"),
        (
            &format!("Bearer {orcid_bob}"),
            &art_b,
            "https://github.com/bob/repro/commit/222",
        ),
        (
            &format!("Bearer {openrev_carol}"),
            &art_c,
            "https://openreview.net/forum?id=xyz&noteId=repro3",
        ),
    ] {
        let body = format!(
            r#"{{"paper_id":"{paper_id}","occ_id":"{occ_id}","kind":"BackedEndorsement","artifact_sha256":"{art}","repo_or_log_ref":"{repo}"}}"#
        );
        let r = send_raw_http(
            addr,
            "POST",
            "/v1/votes",
            &[("Content-Type", "application/json"), ("Authorization", hdr)],
            body.as_bytes(),
        );
        assert_eq!(r.status, 200);
        assert_eq!(r.json().get("created").and_then(JsonVal::as_bool), Some(true));
    }

    // Alice re-submits updated BackedEndorsement on same target -> idempotent replacement (still 3, not 4!)
    let alice_update_body = format!(
        r#"{{"paper_id":"{paper_id}","occ_id":"{occ_id}","kind":"BackedEndorsement","artifact_sha256":"{art_a2}","repo_or_log_ref":"https://github.com/alice/repro/commit/112"}}"#
    );
    let r_upd = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        alice_update_body.as_bytes(),
    );
    assert_eq!(r_upd.status, 200);
    let upd_j = r_upd.json();
    assert_eq!(upd_j.get("created").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        upd_j.get("replaced_previous").and_then(JsonVal::as_str),
        Some("BackedEndorsement")
    );

    let repro_badge = send_raw_http(addr, "GET", badge_url, &[], &[]).json();
    assert_eq!(
        repro_badge.get("message").and_then(JsonVal::as_str),
        Some("reproduced (3)")
    );
    assert_eq!(
        repro_badge.get("color").and_then(JsonVal::as_str),
        Some("green")
    );

    // Also cast a paper-level lightweight Upvote from Alice (distinct target: paper-only vs claim-anchor)
    let upvote_resp = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &alice_hdr),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","kind":"Upvote"}"#,
    );
    assert_eq!(upvote_resp.status, 200);

    // 7. Carol switches her claim vote from BackedEndorsement -> BackedDispute (idempotently!)
    let carol_hdr = format!("Bearer {openrev_carol}");
    let dispute_body = format!(
        r#"{{"paper_id":"{paper_id}","occ_id":"{occ_id}","kind":"BackedDispute","counterexample_note":"Diverges when spectral gap delta -> 0 on rank-deficient transition matrix","counterexample_span":"0..98"}}"#
    );
    let r_disp = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &carol_hdr),
        ],
        dispute_body.as_bytes(),
    );
    assert_eq!(r_disp.status, 200);

    // Badge immediately warns "disputed" / "red"
    let disp_badge = send_raw_http(addr, "GET", badge_url, &[], &[]).json();
    assert_eq!(
        disp_badge.get("message").and_then(JsonVal::as_str),
        Some("disputed")
    );
    assert_eq!(
        disp_badge.get("color").and_then(JsonVal::as_str),
        Some("red")
    );

    // Seed OpenReview peer baseline via admin POST /v1/admin/receipts
    let admin_hdr = format!("Bearer {admin_tok}");
    let peer_resp = send_raw_http(
        addr,
        "POST",
        "/v1/admin/receipts",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &admin_hdr),
        ],
        br#"{"kind":"peer_review","paper_id":"arXiv:2503.12345v2","venue":"ICLR 2026","decision":"Accept (Spotlight)","mean_rating":8.25,"review_count":4,"forum_id":"ICLR2026_f99"}"#,
    );
    assert_eq!(peer_resp.status, 200);

    // Check GET /v1/papers/<paper_id>/trust while disputed
    let trust_url = "/v1/papers/arXiv%3A2503.12345v2/trust";
    let trust_disputed = send_raw_http(addr, "GET", trust_url, &[], &[]).json();
    assert_eq!(
        trust_disputed.get("disputed").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        trust_disputed
            .get("trust_status")
            .and_then(JsonVal::as_str),
        Some("disputed")
    );
    assert_eq!(
        trust_disputed
            .get("tier2_backed_votes")
            .and_then(|t| t.get("backed_endorsements"))
            .and_then(JsonVal::as_u64),
        Some(2)
    );
    assert_eq!(
        trust_disputed
            .get("tier2_backed_votes")
            .and_then(|t| t.get("backed_disputes"))
            .and_then(JsonVal::as_u64),
        Some(1)
    );
    assert_eq!(
        trust_disputed
            .get("tier3_upvotes")
            .and_then(JsonVal::as_u64),
        Some(1)
    );
    let warnings = trust_disputed
        .get("claim_dispute_warnings")
        .and_then(JsonVal::as_arr)
        .expect("claim_dispute_warnings");
    assert_eq!(warnings.len(), 1);
    assert_eq!(
        warnings[0].get("occ_id").and_then(JsonVal::as_str),
        Some(occ_id)
    );

    // 8. Carol revokes her BackedDispute via DELETE /v1/votes, and Admin records a Lean 4 formal proof receipt!
    let del_body = format!(r#"{{"paper_id":"{paper_id}","occ_id":"{occ_id}"}}"#);
    let del_resp = send_raw_http(
        addr,
        "DELETE",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &carol_hdr),
        ],
        del_body.as_bytes(),
    );
    assert_eq!(del_resp.status, 200);
    assert_eq!(
        del_resp.json().get("revoked").and_then(JsonVal::as_bool),
        Some(true)
    );

    let lean_sha = hex_encode_32(&hash256(b"lean4-kernel-print-axioms-clean-receipt"));
    let formal_body = format!(
        r#"{{"kind":"formal_proof","paper_id":"{paper_id}","occ_id":"{occ_id}","artifact_sha256":"{lean_sha}","verifier":"lean4-kernel","axiom_clean":true}}"#
    );
    let formal_resp = send_raw_http(
        addr,
        "POST",
        "/v1/admin/receipts",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &admin_hdr),
        ],
        formal_body.as_bytes(),
    );
    assert_eq!(formal_resp.status, 200);

    // Badge now promotes to "formal verified" / "brightgreen"
    let formal_badge = send_raw_http(addr, "GET", badge_url, &[], &[]).json();
    assert_eq!(
        formal_badge.get("message").and_then(JsonVal::as_str),
        Some("formal verified")
    );
    assert_eq!(
        formal_badge.get("color").and_then(JsonVal::as_str),
        Some("brightgreen")
    );

    // Paper trust report reflects peer baseline + Tier-1 formal receipt + 2 backed endorsements + 0 disputes
    let trust_clean = send_raw_http(addr, "GET", trust_url, &[], &[]).json();
    assert_eq!(
        trust_clean.get("disputed").and_then(JsonVal::as_bool),
        Some(false)
    );
    assert_eq!(
        trust_clean.get("trust_status").and_then(JsonVal::as_str),
        Some("formal_verified")
    );
    assert_eq!(
        trust_clean
            .get("peer_baseline")
            .and_then(|p| p.get("venue"))
            .and_then(JsonVal::as_str),
        Some("ICLR 2026")
    );
    assert_eq!(
        trust_clean
            .get("tier1_receipts")
            .and_then(|t| t.get("formal_verified_count"))
            .and_then(JsonVal::as_u64),
        Some(1)
    );

    // 9. Verify tamper-evident SHA-256 hash-chained audit log integrity & /healthz head match
    let audit_report = gw.verify_audit_chain().expect("audit chain valid");
    assert_eq!(audit_report.verified_entries, 9);
    assert_eq!(audit_report.latest_epoch, 9);

    let health_end = send_raw_http(addr, "GET", "/healthz", &[], &[]).json();
    assert_eq!(health_end.get("epoch").and_then(JsonVal::as_u64), Some(9));
    assert_eq!(
        health_end
            .get("ledger_head_sha256")
            .and_then(JsonVal::as_str),
        Some(hex_encode_32(&audit_report.head_sha256).as_str())
    );

    // Mutating any historical audit entry breaks verify_audit_chain() immediately.
    let mut entries = gw.state().audit_entries();
    entries[3].target = "paper:arXiv:9999.99999".to_string();
    assert!(matches!(
        verify_audit_chain(&entries),
        Err(AuditChainError::EntryHashTampered { epoch: 4, .. })
    ));

    gw.shutdown();
}

#[test]
fn issue_21_token_bucket_rate_limiting_returns_429_and_retry_after() {
    let mut cfg = default_test_config();
    cfg.rate_limit = RateLimitConfig {
        capacity: 3,
        refill_per_sec: 0.25, // 1 token every 4 seconds -> Retry-After: 4
        max_buckets: 128,
    };
    let mut gw = HostedGateway::start_shards(build_academic_shards(), cfg).unwrap();
    gw.state().set_clock_override_unix(FIXED_NOW_UNIX);
    let addr = gw.local_addr();

    let alice_tok = issue_token(AuthProvider::GitHub, "gh_rate_1", "alice", None, false);
    let bob_tok = issue_token(AuthProvider::Orcid, "0000-0001-2345-6789", "bob", None, false);
    let alice_hdr = format!("Bearer {alice_tok}");
    let bob_hdr = format!("Bearer {bob_tok}");

    for _ in 0..3 {
        let ok_resp = send_raw_http(
            addr,
            "GET",
            "/healthz",
            &[("Authorization", &alice_hdr)],
            &[],
        );
        assert_eq!(ok_resp.status, 200);
    }

    // 4th request exhausts Alice's bucket -> 429 Too Many Requests + Retry-After header
    let limited = send_raw_http(
        addr,
        "GET",
        "/healthz",
        &[("Authorization", &alice_hdr)],
        &[],
    );
    assert_eq!(limited.status, 429);
    let retry_after: u64 = limited
        .headers
        .get("retry-after")
        .expect("missing Retry-After header on 429")
        .parse()
        .expect("integer Retry-After seconds");
    assert!(retry_after >= 1);

    // Bob's independent principal bucket is unaffected -> 200 OK
    let bob_resp = send_raw_http(addr, "GET", "/healthz", &[("Authorization", &bob_hdr)], &[]);
    assert_eq!(bob_resp.status, 200);

    // Advance rate-limiter virtual clock by 4.5s -> Alice refills and succeeds again!
    gw.state().rate_limiter().advance_clock(4.5);
    let refilled = send_raw_http(
        addr,
        "GET",
        "/healthz",
        &[("Authorization", &alice_hdr)],
        &[],
    );
    assert_eq!(refilled.status, 200);

    gw.shutdown();
}


#[test]
fn issue_19_20_21_keepalive_mcp_batch_expired_token_sybil_isolation_and_admin_rpc() {
    let mut gw = HostedGateway::start_shards(build_academic_shards(), default_test_config()).unwrap();
    gw.state().set_clock_override_unix(FIXED_NOW_UNIX);
    let addr = gw.local_addr();

    // 1. HTTP/1.1 keep-alive: send 2 sequential requests over a SINGLE TcpStream
    {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let req1 = "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n";
        stream.write_all(req1.as_bytes()).unwrap();
        stream.flush().unwrap();

        let mut buf = [0u8; 4096];
        let n1 = stream.read(&mut buf).unwrap();
        let s1 = std::str::from_utf8(&buf[..n1]).unwrap();
        assert!(s1.starts_with("HTTP/1.1 200 OK"));

        let body2 = r#"{"jsonrpc":"2.0","id":10,"method":"ping","params":{}}"#;
        let req2 = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body2.len(),
            body2
        );
        stream.write_all(req2.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut rest = Vec::new();
        stream.read_to_end(&mut rest).unwrap();
        let resp2 = parse_raw_http_response(&rest);
        assert_eq!(resp2.status, 200);
        assert!(resp2.json().get("result").is_some());
    }

    // 2. Expired token must be rejected with 401 Unauthorized
    let expired_claims = ActorClaims::new(
        AuthProvider::Orcid,
        "0000-0009-0000-0001",
        "expired_user",
        None,
        FIXED_NOW_UNIX - 7200,
        FIXED_NOW_UNIX - 1,
    );
    let expired_tok = SignedActorToken::issue_string(TEST_SECRET, &expired_claims).unwrap();
    let exp_resp = send_raw_http(
        addr,
        "POST",
        "/v1/votes",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &format!("Bearer {expired_tok}")),
        ],
        br#"{"paper_id":"arXiv:2503.12345v2","kind":"Upvote"}"#,
    );
    assert_eq!(exp_resp.status, 401);

    // 3. Sybil Tier-3 isolation: 10 distinct lightweight Upvotes must NOT forge "reproduced" or "formal verified"
    for i in 0..10 {
        let u_tok = issue_token(
            AuthProvider::GitHub,
            &format!("gh_sybil_{i}"),
            &format!("sybil_{i}"),
            None,
            false,
        );
        let r = send_raw_http(
            addr,
            "POST",
            "/v1/votes",
            &[
                ("Content-Type", "application/json"),
                ("Authorization", &format!("Bearer {u_tok}")),
            ],
            br#"{"paper_id":"arXiv:9999.00001v1","occ_id":"occ:unverified_thm","kind":"Upvote"}"#,
        );
        assert_eq!(r.status, 200);
    }
    let sybil_badge = send_raw_http(addr, "GET", "/v1/claims/occ:unverified_thm/badge", &[], &[]).json();
    assert_eq!(sybil_badge.get("message").and_then(JsonVal::as_str), Some("unverified"));
    assert_eq!(sybil_badge.get("color").and_then(JsonVal::as_str), Some("lightgrey"));

    // Query-string DELETE /v1/votes revocation
    let u0_tok = issue_token(AuthProvider::GitHub, "gh_sybil_0", "sybil_0", None, false);
    let q_del = send_raw_http(
        addr,
        "DELETE",
        "/v1/votes?paper_id=arXiv%3A9999.00001v1&occ_id=occ%3Aunverified_thm",
        &[("Authorization", &format!("Bearer {u0_tok}"))],
        &[],
    );
    assert_eq!(q_del.status, 200);
    assert_eq!(q_del.json().get("revoked").and_then(JsonVal::as_bool), Some(true));

    // 4. JSON-RPC Batch over POST /mcp querying babelea_paper_trust and babelea_claim_badge
    let batch_req = r#"[
        {"jsonrpc":"2.0","id":1,"method":"babelea/paper_trust","params":{"paper_id":"arXiv:9999.00001v1"}},
        {"jsonrpc":"2.0","id":2,"method":"babelea/claim_badge","params":{"occ_id":"occ:unverified_thm"}}
    ]"#;
    let batch_resp = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[("Content-Type", "application/json")],
        batch_req.as_bytes(),
    );
    assert_eq!(batch_resp.status, 200);
    let arr = batch_resp.json();
    let items = arr.as_arr().expect("batch array response");
    assert_eq!(items.len(), 2);
    assert_eq!(
        items[0].get("result").and_then(|r| r.get("tier3_upvotes")).and_then(JsonVal::as_u64),
        Some(9)
    );
    assert_eq!(
        items[1].get("result").and_then(|r| r.get("message")).and_then(JsonVal::as_str),
        Some("unverified")
    );

    // 5. Admin shard RPC bridge (`execute_admin_shard_rpc`) rejects non-admin & updates shard_sha256 for admin
    let non_admin = ActorClaims::new(
        AuthProvider::GitHub,
        "gh_user",
        "user",
        None,
        FIXED_NOW_UNIX - 10,
        FIXED_NOW_UNIX + 1000,
    );
    assert!(gw
        .state()
        .execute_admin_shard_rpc(
            &non_admin,
            0,
            r#"{"jsonrpc":"2.0","id":1,"method":"babelea/stats","params":{}}"#
        )
        .is_err());

    let snap_before = gw.state().snapshot();
    let admin = non_admin.with_admin(true);
    let admin_out = gw
        .state()
        .execute_admin_shard_rpc(
            &admin,
            0,
            r#"{"jsonrpc":"2.0","id":1,"method":"babelea/upsert","params":{"text":"Corollary 3.2 in arXiv:2503.12345v2 tightens constant factor to 1.414."}}"#,
        )
        .unwrap()
        .unwrap();
    assert!(admin_out.contains("fact_id"));
    let snap_after = gw.state().snapshot();
    assert_ne!(snap_before.shard_sha256, snap_after.shard_sha256);
    assert!(snap_after.epoch > snap_before.epoch);
    assert!(gw.verify_audit_chain().is_ok());

    gw.shutdown();
}

#[test]
fn issue_19_mcp_lifecycle_reason_repack_hybrid_sigma_capabilities_and_header_limit() {
    let mut cfg = default_test_config();
    cfg.max_header_bytes = 1024;
    let mut gw = HostedGateway::start_shards(build_academic_shards(), cfg).unwrap();
    gw.state().set_clock_override_unix(FIXED_NOW_UNIX);
    let addr = gw.local_addr();

    // 1. Oversized HTTP header block (> 1024 bytes) -> 431 Request Header Fields Too Large
    let huge_hdr = "X".repeat(1400);
    let hdr_resp = send_raw_http(addr, "GET", "/healthz", &[("X-Oversized", &huge_hdr)], &[]);
    assert_eq!(hdr_resp.status, 431);

    // 2. GET /mcp returns 405 Method Not Allowed with Allow: POST
    let get_mcp = send_raw_http(addr, "GET", "/mcp", &[], &[]);
    assert_eq!(get_mcp.status, 405);
    assert_eq!(
        get_mcp.headers.get("allow").map(String::as_str),
        Some("POST")
    );

    // 3. MCP initialize + tools/list (must NOT advertise destructive write tools!)
    let init_resp = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[("Content-Type", "application/json")],
        br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
    )
    .json();
    assert_eq!(
        init_resp
            .get("result")
            .and_then(|r| r.get("serverInfo"))
            .and_then(|s| s.get("name"))
            .and_then(JsonVal::as_str),
        Some("babelea-genius-hosted")
    );

    let list_resp = send_raw_http(
        addr,
        "POST",
        "/mcp",
        &[("Content-Type", "application/json")],
        br#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
    )
    .json();
    let tools = list_resp
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .expect("tools array");
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonVal::as_str))
        .collect();
    assert!(tool_names.contains(&"babelea_query"));
    assert!(tool_names.contains(&"babelea_issue_proof"));
    assert!(tool_names.contains(&"babelea_paper_trust"));
    assert!(tool_names.contains(&"babelea_claim_badge"));
    assert!(!tool_names.contains(&"babelea_upsert"));
    assert!(!tool_names.contains(&"babelea_tombstone"));
    assert!(!tool_names.contains(&"babelea_compact"));

    // 4. babelea/reason, babelea/repack, babelea/hybrid_pack, babelea/memory_pack, babelea/sigma_capabilities
    for (id, method, params) in [
        (
            3,
            "babelea/reason",
            r#"{"query":"Lipschitz variance bound benchmark suite"}"#,
        ),
        (
            4,
            "babelea/repack",
            r#"{"original_request":"minimax convergence spectral gap","checkpoint":"TurnBoundary"}"#,
        ),
        (
            5,
            "babelea/hybrid_pack",
            r#"{"query":"Hausdorff compact finite subcover"}"#,
        ),
        (6, "babelea/memory_pack", r#"{"query":"Hausdorff"}"#),
        (7, "babelea/sigma_capabilities", r#"{}"#),
    ] {
        let rpc = format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#);
        let r = send_raw_http(
            addr,
            "POST",
            "/mcp",
            &[("Content-Type", "application/json")],
            rpc.as_bytes(),
        );
        assert_eq!(r.status, 200, "failed on method {method}");
        assert!(
            r.json().get("result").is_some(),
            "missing result on {method}: {}",
            r.body
        );
    }

    gw.shutdown();
}

#[test]
fn issue_21_tainted_formal_receipt_does_not_forge_formal_verified_and_audit_endpoint_matches() {
    let mut gw =
        HostedGateway::start_shards(build_academic_shards(), default_test_config()).unwrap();
    gw.state().set_clock_override_unix(FIXED_NOW_UNIX);
    let addr = gw.local_addr();

    let admin_tok = issue_token(
        AuthProvider::GitHub,
        "gh_admin_9",
        "root_admin",
        Some("Babelea"),
        true,
    );
    let admin_hdr = format!("Bearer {admin_tok}");

    // 1. Tainted formal receipt (`axiom_clean: false`, e.g. uses `sorry`) MUST NOT display "formal verified"
    let sorry_sha = hex_encode_32(&hash256(b"lean4-sorry-tainted-receipt"));
    let sorry_body = format!(
        r#"{{"kind":"formal_proof","paper_id":"arXiv:2504.00001v1","occ_id":"occ:sorry_lemma","artifact_sha256":"{sorry_sha}","verifier":"lean4-kernel","axiom_clean":false}}"#
    );
    let r1 = send_raw_http(
        addr,
        "POST",
        "/v1/admin/receipts",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &admin_hdr),
        ],
        sorry_body.as_bytes(),
    );
    assert_eq!(r1.status, 200);

    let sorry_badge =
        send_raw_http(addr, "GET", "/v1/claims/occ:sorry_lemma/badge", &[], &[]).json();
    assert_eq!(
        sorry_badge.get("message").and_then(JsonVal::as_str),
        Some("unverified")
    );

    // 2. Append deterministic CI reproduction receipt via POST /v1/admin/receipts -> "reproduced (1)"
    let ci_sha = hex_encode_32(&hash256(b"ci-repro-artifact"));
    let repro_body = format!(
        r#"{{"kind":"reproduction","paper_id":"arXiv:2504.00001v1","occ_id":"occ:sorry_lemma","artifact_sha256":"{ci_sha}","runner_ref":"gh-actions:run/8888"}}"#
    );
    let r2 = send_raw_http(
        addr,
        "POST",
        "/v1/admin/receipts",
        &[
            ("Content-Type", "application/json"),
            ("Authorization", &admin_hdr),
        ],
        repro_body.as_bytes(),
    );
    assert_eq!(r2.status, 200);

    let repro_badge =
        send_raw_http(addr, "GET", "/v1/claims/occ:sorry_lemma/badge", &[], &[]).json();
    assert_eq!(
        repro_badge.get("message").and_then(JsonVal::as_str),
        Some("reproduced (1)")
    );

    // 3. GET /v1/audit verifies the live chain over HTTP
    let audit_http = send_raw_http(addr, "GET", "/v1/audit", &[], &[]);
    assert_eq!(audit_http.status, 200);
    let aj = audit_http.json();
    assert_eq!(aj.get("verified").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(aj.get("epoch").and_then(JsonVal::as_u64), Some(2));
    assert_eq!(
        aj.get("entries")
            .and_then(JsonVal::as_arr)
            .map(|a| a.len()),
        Some(2)
    );

    gw.shutdown();
}


#[test]
fn adversarial_non_chunked_transfer_encoding_smuggling_is_rejected() {
    let mut gw = HostedGateway::start_shards(build_academic_shards(), default_test_config())
        .expect("start HostedGateway on 127.0.0.1:0");
    let addr = gw.local_addr();

    let mut s1 = TcpStream::connect(addr).unwrap();
    s1.write_all(
        b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    )
    .unwrap();
    let mut r1 = String::new();
    s1.read_to_string(&mut r1).unwrap();
    assert!(
        r1.starts_with("HTTP/1.1 400"),
        "expected 400 on TE+CL smuggling, got: {r1}"
    );

    let mut s2 = TcpStream::connect(addr).unwrap();
    s2.write_all(
        b"POST /mcp HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut r2 = String::new();
    s2.read_to_string(&mut r2).unwrap();
    assert!(
        r2.starts_with("HTTP/1.1 501"),
        "expected 501 on unsupported TE, got: {r2}"
    );

    gw.shutdown();
}
