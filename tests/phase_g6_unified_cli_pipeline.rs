//! Phase G6: End-to-End Integration Tests for the Unified Academic Pipeline (`src/genius_pipeline.rs`),
//! CLI Subcommands (`genius-build`, `genius-query`, `genius-compose`, `genius-frontier`,
//! `genius-audit-lean`, `genius-serve-hosted`), MCP Server Tools (`babelea_genius_query`,
//! `babelea_genius_frontier`, `babelea_genius_compose`), and Live `HostedGateway` Serving.

use babelea::genius_pipeline::{
    default_trust_ledger_path, resolve_hosted_secret_from_env, start_hosted_gateway_from_packs,
    HostedServeOptions, DEFAULT_HOSTED_SECRET_ENV,
};
use babelea::genius_query::TAINT_SORRY;
use babelea::overlay::OverlayEngine;
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};
use babelea::tokenizer::{BvocabTokenizer, NaiveTokenizer, O200kTokenizer};
use babelea::trust::TrustLedger;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("babelea_g6_{tag}_{pid}_{nanos}_{seq}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn babelea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_babelea")
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(babelea_bin())
        .args(args)
        .output()
        .expect("execute babelea CLI")
}

fn run_cli_ok_json(args: &[&str]) -> JsonVal {
    let out = run_cli(args);
    if !out.status.success() {
        panic!(
            "CLI `babelea {}` failed (status={:?}):\nstdout: {}\nstderr: {}",
            args.join(" "),
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_json(stdout.trim()).unwrap_or_else(|e| {
        panic!(
            "invalid JSON from `babelea {}`: {e}\nraw stdout:\n{stdout}",
            args.join(" ")
        )
    })
}

fn rpc_with_default_tok(engine: &mut OverlayEngine, line: &str) -> Option<String> {
    if let Ok(Some(bv)) = BvocabTokenizer::load_from_env() {
        handle_rpc_line(engine, &bv, line)
    } else if let Some(bv) = BvocabTokenizer::discover_o200k() {
        handle_rpc_line(engine, &bv, line)
    } else if let Some(o200k) = O200kTokenizer::try_new() {
        handle_rpc_line(engine, &o200k, line)
    } else {
        handle_rpc_line(engine, &NaiveTokenizer, line)
    }
}

fn call_mcp_tool(engine: &mut OverlayEngine, id: u64, tool_name: &str, args_json: &str) -> JsonVal {
    let req = format!(
        r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{tool_name}","arguments":{args_json}}}}}"#
    );
    let resp_raw = rpc_with_default_tok(engine, &req).expect("MCP response line");
    let resp = parse_json(&resp_raw).expect("valid JSON-RPC response");
    if let Some(err) = resp.get("error") {
        panic!("unexpected JSON-RPC error for {tool_name}: {}", err.to_json_string());
    }
    let result = resp.get("result").expect("result field");
    assert_ne!(
        result.get("isError").and_then(JsonVal::as_bool),
        Some(true),
        "unexpected tool isError for {tool_name}: {}",
        result.to_json_string()
    );
    let text = result
        .get("content")
        .and_then(JsonVal::as_arr)
        .and_then(|a| a.first())
        .and_then(|item| item.get("text"))
        .and_then(JsonVal::as_str)
        .expect("MCP content[0].text string");
    parse_json(text).expect("parse MCP tool JSON payload")
}

fn send_raw_http(addr: SocketAddr, raw_req: &str) -> (u16, String) {
    let mut stream =
        TcpStream::connect_timeout(&addr, Duration::from_secs(3)).expect("connect HostedGateway");
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("set_read_timeout");
    stream
        .write_all(raw_req.as_bytes())
        .expect("write HTTP request");
    let mut raw_resp = String::new();
    stream
        .read_to_string(&mut raw_resp)
        .expect("read HTTP response");
    let (head, body) = raw_resp
        .split_once("\r\n\r\n")
        .expect("HTTP header/body delimiter");
    let status_line = head.lines().next().expect("HTTP status line");
    let code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| panic!("failed to parse HTTP status from: {status_line}"));
    (code, body.to_string())
}

#[cfg(unix)]
fn write_mock_lean_binary(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let script_path = dir.join("mock_lean.sh");
    let script = r#"#!/bin/sh
set -eu
HARNESS_FILE="$1"
DECL=$(sed -n 's/^#print axioms //p' "$HARNESS_FILE" | head -n 1 | tr -d '\r ')
case "$DECL" in
  *sorry*|*tainted*)
    printf "'%s' depends on axioms: [propext, sorryAx]\n" "$DECL"
    exit 0
    ;;
  *missing_decl*)
    printf "error: unknown constant '%s'\n" "$DECL" >&2
    exit 1
    ;;
  *)
    printf "'%s' depends on axioms: [propext, Classical.choice, Quot.sound]\n" "$DECL"
    exit 0
    ;;
esac
"#;
    fs::write(&script_path, script).expect("write mock_lean.sh");
    let mut perms = fs::metadata(&script_path).expect("stat mock_lean.sh").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script_path, perms).expect("chmod +x mock_lean.sh");
    script_path
}

const RESTRICTED_BODY_SENTINEL: &str = "RESTRICTED_ARXIV_PROSE_SENTINEL_99001_OMEGA";
const PRIVATE_OPENREVIEW_SENTINEL: &str = "OPENREVIEW_PRIVATE_AC_CONFIDENTIAL_SECRET_774411";

fn populate_mixed_academic_fixtures(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let corpus_dir = root.join("academic_inputs");
    let openreview_dir = root.join("openreview_dumps");
    fs::create_dir_all(&corpus_dir).expect("create corpus_dir");
    fs::create_dir_all(&openreview_dir).expect("create openreview_dir");

    // (a) CC-BY-4.0 LaTeX paper with `\label`/`\Cref` prerequisite chain and `$\rho_{2} \le \alpha$`.
    let ccby_tex = r#"\documentclass{article}
\title{Spectral Convergence Under Contraction Bounds}
\begin{document}
\section{Main Spectral Bounds}

\begin{assumption}
\label{asm:pos}
Assume $4 \le x$.
\end{assumption}

\begin{lemma}
\label{lem:helper}
Auxiliary contraction bound $\beta \le \alpha$.
\end{lemma}

\begin{theorem}
\label{thm:main}
Assuming \Cref{lem:helper}, spectral convergence satisfies $\rho_{2} \le \alpha$.
\end{theorem}
\end{document}
"#;
    fs::write(corpus_dir.join("2503.11001v1_spectral.tex"), ccby_tex).expect("write ccby tex");

    // (b) Restricted non-exclusive arXiv paper (`nonexclusive-distrib/1.0`) whose body prose MUST
    // be stripped in `hosted-public` mode while remaining available in `local-personal` mode.
    let restricted_tex = format!(
        r#"\documentclass{{article}}
\title{{Non-Exclusive Operator Perturbation Notes}}
\begin{{document}}
\section{{Restricted Section}}
\begin{{theorem}}
\label{{thm:restricted}}
{RESTRICTED_BODY_SENTINEL} establishes proprietary operator decay $\rho_{{2}} \le \alpha$.
\end{{theorem}}
\end{{document}}
"#
    );
    fs::write(corpus_dir.join("2503.99001v1_restricted.tex"), restricted_tex)
        .expect("write restricted tex");

    // Companion paper for cross-paper `genius-compose` contradiction (`y < 4` vs `4 <= x` under `x == y`).
    let upper_tex = r#"\documentclass{article}
\title{Upper Regime Parameter Cap}
\begin{document}
\section{Upper Cap}
\begin{theorem}
\label{thm:upper}
Suppose $y < 4$.
\end{theorem}
\end{document}
"#;
    fs::write(corpus_dir.join("paper_upper_cap.tex"), upper_tex).expect("write upper tex");

    // (c) Lean 4 formal proof file with a clean theorem and a `sorry`-tainted theorem.
    let lean_src = r#"namespace FormalSpectral

theorem clean_spectral_id (z : Nat) : z = z := by
  rfl

/-- Unfinished formalization that also mentions `\rho_{2} \le \alpha` in statement/comment. -/
theorem tainted_spectral_rho (rho_2 alpha : Int) (h : \rho_{2} \le \alpha) : rho_2 <= alpha := by
  sorry

end FormalSpectral
"#;
    fs::write(corpus_dir.join("FormalSpectral.lean"), lean_src).expect("write lean file");

    // Companion ar5iv HTML document with scoped ML benchmark rows for `--mode ml --scope`.
    let ar5iv_html = r#"<!DOCTYPE html>
<html>
<head><title>Scoped Spectral Training Benchmarks</title></head>
<body>
<section id="S1">
<h2>Experimental Evaluation</h2>
<p>Under run.dtype=fp32, spectral solver achieves perplexity 11.4 without divergence.</p>
<p>Under run.dtype=fp16, spectral solver overflows at step 400.</p>
</section>
</body>
</html>
"#;
    fs::write(corpus_dir.join("ar5iv_ml_bench.html"), ar5iv_html).expect("write ar5iv html");

    // Paired arXiv OAI-PMH XML metadata feed.
    let arxiv_xml_path = root.join("arxiv_oai_feed.xml");
    let arxiv_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
  <ListRecords>
    <record>
      <header>
        <identifier>oai:arXiv.org:2503.11001</identifier>
      </header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2503.11001</id>
          <created>2026-03-10</created>
          <authors><author><name>Ada Lovelace</name></author></authors>
          <title>Spectral Convergence Under Contraction Bounds</title>
          <categories>math.NA cs.LG</categories>
          <license>http://creativecommons.org/licenses/by/4.0/</license>
        </arXiv>
      </metadata>
    </record>
    <record>
      <header>
        <identifier>oai:arXiv.org:2503.99001</identifier>
      </header>
      <metadata>
        <arXiv xmlns="http://arxiv.org/OAI/arXiv/">
          <id>2503.99001</id>
          <created>2026-03-12</created>
          <authors><author><name>Restricted Author</name></author></authors>
          <title>Non-Exclusive Operator Perturbation Notes</title>
          <categories>math.FA</categories>
          <license>http://arxiv.org/licenses/nonexclusive-distrib/1.0/</license>
        </arXiv>
      </metadata>
    </record>
  </ListRecords>
</OAI-PMH>
"#;
    fs::write(&arxiv_xml_path, arxiv_xml).expect("write arxiv_oai_feed.xml");

    // (d) OpenReview API v2 forum JSON dump with `readers: ["everyone"]` public reviews + decision
    // AND a private AC-only note lacking `"everyone"` that MUST be dropped.
    let openreview_json = format!(
        r#"{{
  "notes": [
    {{
      "id": "forum_spec_2026",
      "forum": "forum_spec_2026",
      "readers": ["everyone"],
      "invitations": ["ICLR.cc/2026/Conference/-/Submission"],
      "signatures": ["ICLR.cc/2026/Conference/Submission11/Authors"],
      "cdate": 1760000000000,
      "tmdate": 1760000000000,
      "content": {{
        "title": {{"value": "Spectral Convergence Under Contraction Bounds"}},
        "abstract": {{"value": "We prove tight spectral contraction bounds."}},
        "authors": {{"value": ["Ada Lovelace"]}},
        "venue": {{"value": "ICLR 2026 Oral"}},
        "venueid": {{"value": "ICLR.cc/2026/Conference"}}
      }}
    }},
    {{
      "id": "rev_pub_1",
      "forum": "forum_spec_2026",
      "replyto": "forum_spec_2026",
      "readers": ["everyone"],
      "invitations": ["ICLR.cc/2026/Conference/Submission11/-/Official_Review"],
      "signatures": ["ICLR.cc/2026/Conference/Submission11/Reviewer_AbCd"],
      "cdate": 1760100000000,
      "tmdate": 1760100000000,
      "content": {{
        "rating": {{"value": "9: Strong Accept"}},
        "confidence": {{"value": "5: Absolutely certain"}},
        "summary": {{"value": "Rigorous proof of Theorem 1 spectral bound."}},
        "strengths": {{"value": "Clean constants and sharp contraction inequality."}},
        "weaknesses": {{"value": "Minor notation density in Section 1."}}
      }}
    }},
    {{
      "id": "rev_pub_2",
      "forum": "forum_spec_2026",
      "replyto": "forum_spec_2026",
      "readers": ["everyone"],
      "invitations": ["ICLR.cc/2026/Conference/Submission11/-/Official_Review"],
      "signatures": ["ICLR.cc/2026/Conference/Submission11/Reviewer_EfGh"],
      "cdate": 1760100500000,
      "tmdate": 1760100500000,
      "content": {{
        "rating": {{"value": "8: Accept"}},
        "confidence": {{"value": "4: Confident"}},
        "summary": {{"value": "Solid convergence analysis."}}
      }}
    }},
    {{
      "id": "dec_pub_1",
      "forum": "forum_spec_2026",
      "replyto": "forum_spec_2026",
      "readers": ["everyone"],
      "invitations": ["ICLR.cc/2026/Conference/Submission11/-/Decision"],
      "signatures": ["ICLR.cc/2026/Conference/Program_Chairs"],
      "cdate": 1760200000000,
      "tmdate": 1760200000000,
      "content": {{
        "decision": {{"value": "Accept (Oral)"}},
        "comment": {{"value": "Unanimous acceptance for oral presentation."}}
      }}
    }},
    {{
      "id": "ac_private_note",
      "forum": "forum_spec_2026",
      "replyto": "forum_spec_2026",
      "readers": ["ICLR.cc/2026/Conference/Program_Chairs", "ICLR.cc/2026/Conference/Submission11/Area_Chairs"],
      "invitations": ["ICLR.cc/2026/Conference/Submission11/-/Official_Comment"],
      "signatures": ["ICLR.cc/2026/Conference/Submission11/Area_Chair_1"],
      "cdate": 1760150000000,
      "tmdate": 1760150000000,
      "content": {{
        "comment": {{"value": "{PRIVATE_OPENREVIEW_SENTINEL}"}}
      }}
    }}
  ]
}}"#
    );
    fs::write(openreview_dir.join("forum_spec_2026.json"), openreview_json)
        .expect("write openreview json");

    (corpus_dir, arxiv_xml_path, openreview_dir)
}

#[test]
fn e2e_unified_cli_mcp_and_hosted_pipeline() {
    let tmp = TempTestDir::new("e2e_pipeline");
    let (corpus_dir, arxiv_xml_path, openreview_dir) = populate_mixed_academic_fixtures(tmp.path());

    // -----------------------------------------------------------------------
    // Step 1: `genius-build` in `hosted-public` mode (vs `local-personal` mode)
    // -----------------------------------------------------------------------
    let hosted_bpack = tmp.path().join("hosted_out").join("genius.bpack");
    let hosted_ledger = default_trust_ledger_path(&hosted_bpack);

    let build_json = run_cli_ok_json(&[
        "genius-build",
        corpus_dir.to_str().unwrap(),
        hosted_bpack.to_str().unwrap(),
        "--mode",
        "hosted-public",
        "--arxiv-xml",
        arxiv_xml_path.to_str().unwrap(),
        "--openreview-dir",
        openreview_dir.to_str().unwrap(),
        "--ledger",
        hosted_ledger.to_str().unwrap(),
        "--pack",
        "academic_g6",
        "--json",
    ]);

    assert_eq!(build_json.get("mode").and_then(JsonVal::as_str), Some("hosted-public"));
    assert_eq!(build_json.get("arxiv_papers_total").and_then(JsonVal::as_u64), Some(2));
    let stripped: Vec<&str> = build_json
        .get("arxiv_restricted_stripped")
        .and_then(JsonVal::as_arr)
        .expect("stripped arr")
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert_eq!(stripped, vec!["2503.99001v1"]);
    let permissive: Vec<&str> = build_json
        .get("arxiv_permissive_fulltext")
        .and_then(JsonVal::as_arr)
        .expect("permissive arr")
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert_eq!(permissive, vec!["2503.11001v1"]);
    assert_eq!(build_json.get("openreview_forums").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(
        build_json
            .get("openreview_public_reviews")
            .and_then(JsonVal::as_u64),
        Some(2)
    );
    assert_eq!(
        build_json
            .get("openreview_dropped_non_public")
            .and_then(JsonVal::as_u64),
        Some(1)
    );
    assert!(
        build_json
            .get("ledger_epochs")
            .and_then(JsonVal::as_u64)
            .unwrap_or(0)
            >= 2
    );

    let hosted_bres = hosted_bpack.with_extension("bres");
    let hosted_bsrc = hosted_bpack.with_extension("bsrc");
    assert!(hosted_bpack.is_file());
    assert!(hosted_bres.is_file());
    assert!(hosted_bsrc.is_file());
    assert!(hosted_ledger.is_file());

    // Verify hash-chained TrustLedger integrity on disk.
    let opened_ledger = TrustLedger::open_jsonl(&hosted_ledger).expect("open built TrustLedger");
    opened_ledger
        .verify_chain()
        .expect("TrustLedger SHA-256 hash chain must verify");

    // Verify restricted arXiv body prose AND private OpenReview AC comment are 100% absent
    // from `.bsrc`, `.bres`, `.bpack`, and `.trust.jsonl` in `hosted-public` mode!
    for artifact in [&hosted_bpack, &hosted_bres, &hosted_bsrc, &hosted_ledger] {
        let bytes = fs::read(artifact).expect("read artifact bytes");
        let lossy = String::from_utf8_lossy(&bytes);
        assert!(
            !lossy.contains(RESTRICTED_BODY_SENTINEL),
            "restricted arXiv body sentinel leaked into `{}` in hosted-public mode!",
            artifact.display()
        );
        assert!(
            !lossy.contains(PRIVATE_OPENREVIEW_SENTINEL),
            "non-public OpenReview note leaked into `{}`!",
            artifact.display()
        );
    }
    let bsrc_lossy = String::from_utf8_lossy(&fs::read(&hosted_bsrc).unwrap()).into_owned();
    assert!(
        bsrc_lossy.contains("https://arxiv.org/abs/2503.99001v1"),
        "hosted-public stub must preserve canonical arXiv abs pointer"
    );

    // Contrast with `--mode local-personal`: restricted arXiv full text IS retained locally,
    // while non-public OpenReview note is STILL dropped.
    let local_bpack = tmp.path().join("local_out").join("local.bpack");
    let local_build_json = run_cli_ok_json(&[
        "genius-build",
        corpus_dir.to_str().unwrap(),
        local_bpack.to_str().unwrap(),
        "--mode",
        "local-personal",
        "--arxiv-xml",
        arxiv_xml_path.to_str().unwrap(),
        "--openreview-dir",
        openreview_dir.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        local_build_json
            .get("arxiv_restricted_stripped")
            .and_then(JsonVal::as_arr)
            .map(<[JsonVal]>::len),
        Some(0)
    );
    let local_bsrc_str =
        String::from_utf8_lossy(&fs::read(local_bpack.with_extension("bsrc")).unwrap())
            .into_owned();
    assert!(local_bsrc_str.contains(RESTRICTED_BODY_SENTINEL));
    assert!(!local_bsrc_str.contains(PRIVATE_OPENREVIEW_SENTINEL));

    // -----------------------------------------------------------------------
    // Step 2: `genius-query` (CLI & MCP) in `explore`, `ml`, and `proof` modes
    // -----------------------------------------------------------------------
    let mut mcp_engine =
        OverlayEngine::open(&hosted_bpack, None).expect("open hosted_bpack for MCP serve");

    // Verify `tools/list` exposes the 3 Phase G6 tools with valid array schemas.
    let list_raw = rpc_with_default_tok(
        &mut mcp_engine,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#,
    )
    .unwrap();
    let list_json = parse_json(&list_raw).unwrap();
    let tool_names: Vec<String> = list_json
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonVal::as_str).map(str::to_string))
        .collect();
    for expected_tool in [
        "babelea_genius_query",
        "babelea_genius_frontier",
        "babelea_genius_compose",
    ] {
        assert!(
            tool_names.iter().any(|n| n == expected_tool),
            "MCP tools/list missing {expected_tool}"
        );
    }

    // Query restricted sentinel in `hosted-public` shard -> zero leak in rendered output.
    let sentinel_q = run_cli_ok_json(&[
        "genius-query",
        hosted_bpack.to_str().unwrap(),
        RESTRICTED_BODY_SENTINEL,
        "--mode",
        "explore",
        "--json",
    ]);
    assert!(
        !sentinel_q
            .get("rendered")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .contains(RESTRICTED_BODY_SENTINEL)
    );

    // Query Unicode `"ρ₂ ≤ α"` in `explore` mode via CLI and MCP: must hit LaTeX `\rho_{2} \le \alpha`!
    let explore_cli = run_cli_ok_json(&[
        "genius-query",
        hosted_bpack.to_str().unwrap(),
        "ρ₂ ≤ α",
        "--mode",
        "explore",
        "--budget",
        "400",
        "--ledger",
        hosted_ledger.to_str().unwrap(),
        "--json",
    ]);
    let explore_mcp = call_mcp_tool(
        &mut mcp_engine,
        2,
        "babelea_genius_query",
        r#"{"query":"ρ₂ ≤ α","mode":"explore","budget_tokens":400}"#,
    );
    assert_eq!(explore_cli, explore_mcp, "CLI and MCP genius-query must match bit-for-bit");

    let explore_rendered = explore_cli
        .get("rendered")
        .and_then(JsonVal::as_str)
        .expect("rendered");
    assert!(
        explore_rendered.contains(r"\rho_{2} \le \alpha"),
        "Unicode query 'ρ₂ ≤ α' must hit LaTeX '\\rho_{{2}} \\le \\alpha', got:\n{explore_rendered}"
    );
    assert!(
        explore_cli
            .get("claims")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .iter()
            .any(|c| c.get("doc_id").and_then(JsonVal::as_str) == Some("2503.11001v1_spectral.tex")),
        "must retrieve CC-BY-4.0 LaTeX theorem"
    );

    // Verify strict token budget compliance across tight and generous budgets.
    for budget in [24usize, 64, 140, 260, 512] {
        let b_str = budget.to_string();
        let q_b = run_cli_ok_json(&[
            "genius-query",
            hosted_bpack.to_str().unwrap(),
            "ρ₂ ≤ α",
            "--mode",
            "explore",
            "--budget",
            &b_str,
            "--json",
        ]);
        let used = q_b.get("used_tokens").and_then(JsonVal::as_u64).unwrap() as usize;
        let lim = q_b.get("budget_tokens").and_then(JsonVal::as_u64).unwrap() as usize;
        assert_eq!(lim, budget);
        assert!(
            used <= budget,
            "strict token budget violated: used_tokens={used} > budget_tokens={budget}"
        );
    }

    // Locate specific occurrence IDs & context_sha256 digests from the loaded corpus for auditing/composition.
    let loaded_initial = babelea::genius_pipeline::load_genius_corpus_from_paths(
        &hosted_bpack,
        Some(&hosted_ledger),
        None,
        None,
    )
    .expect("load_genius_corpus_from_paths");

    let mut thm_main_occ: Option<(u64, String)> = None;
    let mut lem_helper_occ: Option<(u64, String)> = None;
    let mut asm_pos_occ: Option<u64> = None;
    let mut thm_upper_occ: Option<u64> = None;
    let mut lean_clean_occ: Option<(u64, String)> = None;
    let mut lean_sorry_occ: Option<(u64, String)> = None;

    for oid in loaded_initial.corpus.occurrence_ids() {
        let occ = loaded_initial.corpus.get_occurrence(oid).unwrap();
        let ctx_hex = loaded_initial
            .context_map
            .get(&oid)
            .map(babelea::serve::bproof::hex_encode_32)
            .unwrap_or_default();
        if occ.doc_id == "2503.11001v1_spectral.tex" {
            if occ.text.contains(r"\rho_{2} \le \alpha") {
                thm_main_occ = Some((oid, ctx_hex));
            } else if occ.text.contains(r"\beta \le \alpha") {
                lem_helper_occ = Some((oid, ctx_hex));
            } else if occ.text.contains(r"4 \le x") {
                asm_pos_occ = Some(oid);
            }
        } else if occ.doc_id == "paper_upper_cap.tex" && occ.text.contains("y < 4") {
            thm_upper_occ = Some(oid);
        } else if occ.doc_id == "FormalSpectral.lean" {
            if occ.text.contains("clean_spectral_id") {
                assert_eq!(
                    occ.uncertainty_flags & TAINT_SORRY,
                    0,
                    "clean Lean theorem must have 0 sorry taint"
                );
                lean_clean_occ = Some((oid, ctx_hex));
            } else if occ.text.contains("tainted_spectral_rho") {
                assert_ne!(
                    occ.uncertainty_flags & TAINT_SORRY,
                    0,
                    "sorry-tainted Lean theorem must carry TAINT_SORRY bitflag"
                );
                lean_sorry_occ = Some((oid, ctx_hex));
            }
        }
    }

    let (thm_main_id, thm_main_ctx) = thm_main_occ.expect("found thm:main occurrence");
    let (lem_helper_id, lem_helper_ctx) = lem_helper_occ.expect("found lem:helper occurrence");
    let asm_pos_id = asm_pos_occ.expect("found asm:pos occurrence");
    let thm_upper_id = thm_upper_occ.expect("found thm:upper occurrence");
    let (lean_clean_id, lean_clean_ctx) = lean_clean_occ.expect("found clean Lean theorem");
    let (lean_sorry_id, lean_sorry_ctx) = lean_sorry_occ.expect("found sorry Lean theorem");

    // Verify `--mode ml --scope run.dtype=fp32` filters scoped ML experiment claims cleanly.
    let ml_fp32 = run_cli_ok_json(&[
        "genius-query",
        hosted_bpack.to_str().unwrap(),
        "spectral solver",
        "--mode",
        "ml",
        "--scope",
        "run.dtype=fp32",
        "--top-k",
        "1",
        "--json",
    ]);
    let ml_rendered = ml_fp32.get("rendered").and_then(JsonVal::as_str).unwrap();
    assert!(ml_rendered.contains("11.4"));
    assert!(!ml_rendered.contains("overflows at step 400"));

    // Before Lean kernel audit:
    // - `--mode proof` returns 0 claims (no Tier-1 FormalPass yet, and `tainted_spectral_rho` has `TAINT_SORRY`).
    // - `--min-tier 2` returns `thm:main` (Tier-2 OpenReview `Accept (Oral)` baseline!) while excluding
    //   `FormalSpectral.lean` (no OpenReview baseline and no Tier-1 receipt).
    // - `--min-tier 1` returns 0 claims!
    let proof_before = run_cli_ok_json(&[
        "genius-query",
        hosted_bpack.to_str().unwrap(),
        "ρ₂ ≤ α",
        "--mode",
        "proof",
        "--ledger",
        hosted_ledger.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        proof_before
            .get("selected_claim_ids")
            .and_then(JsonVal::as_arr)
            .map(<[JsonVal]>::len),
        Some(0),
        "unverified and sorry-tainted theorems must be excluded from proof mode"
    );

    let tier2_before = run_cli_ok_json(&[
        "genius-query",
        hosted_bpack.to_str().unwrap(),
        "ρ₂ ≤ α",
        "--mode",
        "explore",
        "--ledger",
        hosted_ledger.to_str().unwrap(),
        "--min-tier",
        "2",
        "--json",
    ]);
    let tier2_selected: Vec<u64> = tier2_before
        .get("selected_claim_ids")
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_u64)
        .collect();
    assert!(
        tier2_selected.contains(&thm_main_id),
        "CC-BY paper backed by OpenReview Oral reviews must pass --min-tier 2"
    );
    assert!(
        !tier2_selected.contains(&lean_sorry_id),
        "unreviewed Lean theorem without Tier-1/2 trust must be excluded by --min-tier 2"
    );

    let tier1_before = run_cli_ok_json(&[
        "genius-query",
        hosted_bpack.to_str().unwrap(),
        "ρ₂ ≤ α",
        "--mode",
        "explore",
        "--ledger",
        hosted_ledger.to_str().unwrap(),
        "--min-tier",
        "1",
        "--json",
    ]);
    assert_eq!(
        tier1_before
            .get("selected_claim_ids")
            .and_then(JsonVal::as_arr)
            .map(<[JsonVal]>::len),
        Some(0),
        "before Tier-1 FormalPass, --min-tier 1 must return 0 claims"
    );

    // -----------------------------------------------------------------------
    // Step 3: `genius-audit-lean` + `genius-frontier` (CLI & MCP)
    // -----------------------------------------------------------------------
    #[cfg(unix)]
    {
        let mock_lean = write_mock_lean_binary(tmp.path());

        // 3a. Auditing the `sorry`-tainted declaration detects `sorryAx` -> `formal_pass == false` (`check_failed`).
        let sorry_audit = run_cli_ok_json(&[
            "genius-audit-lean",
            "--module",
            "FormalSpectral",
            "--decl",
            "FormalSpectral.tainted_spectral_rho",
            "--lean-bin",
            mock_lean.to_str().unwrap(),
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--occ",
            &lean_sorry_id.to_string(),
            "--context-sha256",
            &lean_sorry_ctx,
            "--json",
        ]);
        assert_eq!(
            sorry_audit.get("formal_pass").and_then(JsonVal::as_bool),
            Some(false),
            "sorryAx declaration must be rejected by KernelAxiomAuditor"
        );

        // 3b. Record `FormalPass` on clean Lean theorem AND on `thm:main` FIRST (leaving prerequisite
        // `lem:helper` unverified!) so `genius-frontier` sees `lem:helper` as the single unverified
        // prerequisite blocking `thm:main`!
        let clean_lean_audit = run_cli_ok_json(&[
            "genius-audit-lean",
            "--module",
            "FormalSpectral",
            "--decl",
            "FormalSpectral.clean_spectral_id",
            "--lean-bin",
            mock_lean.to_str().unwrap(),
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--occ",
            &lean_clean_id.to_string(),
            "--context-sha256",
            &lean_clean_ctx,
            "--json",
        ]);
        assert_eq!(
            clean_lean_audit.get("formal_pass").and_then(JsonVal::as_bool),
            Some(true)
        );

        let thm_main_audit = run_cli_ok_json(&[
            "genius-audit-lean",
            "--module",
            "FormalSpectral",
            "--decl",
            "FormalSpectral.thm_main_formal",
            "--lean-bin",
            mock_lean.to_str().unwrap(),
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--occ",
            &thm_main_id.to_string(),
            "--context-sha256",
            &thm_main_ctx,
            "--json",
        ]);
        assert_eq!(
            thm_main_audit.get("formal_pass").and_then(JsonVal::as_bool),
            Some(true)
        );

        // Because `lem:helper` is still unverified, `thm:main` is STILL excluded from `--mode proof`
        // AND transitive dependency demotion caps `thm:main` below Tier 1 until `lem:helper` is verified!
        let proof_mid = run_cli_ok_json(&[
            "genius-query",
            hosted_bpack.to_str().unwrap(),
            "ρ₂ ≤ α",
            "--mode",
            "proof",
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--json",
        ]);
        assert!(
            !proof_mid
                .get("selected_claim_ids")
                .and_then(JsonVal::as_arr)
                .unwrap()
                .iter()
                .filter_map(JsonVal::as_u64)
                .any(|id| id == thm_main_id),
            "thm:main must stay excluded from proof mode while prerequisite lem:helper is unverified"
        );

        // Run `genius-frontier` scoped to `--targets <thm_main_id>` via CLI and MCP `babelea_genius_frontier`!
        let frontier_cli = run_cli_ok_json(&[
            "genius-frontier",
            hosted_bpack.to_str().unwrap(),
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--targets",
            &thm_main_id.to_string(),
            "--limit",
            "10",
            "--json",
        ]);
        let frontier_mcp = call_mcp_tool(
            &mut mcp_engine,
            3,
            "babelea_genius_frontier",
            &format!(r#"{{"targets":["{thm_main_id}"],"limit":10}}"#),
        );
        assert_eq!(frontier_cli, frontier_mcp);

        let actions = frontier_cli
            .get("actions")
            .and_then(JsonVal::as_arr)
            .expect("frontier actions");
        assert!(!actions.is_empty(), "frontier must identify unverified prerequisite");
        assert_eq!(
            actions[0].get("occ_id").and_then(JsonVal::as_u64),
            Some(lem_helper_id),
            "lem:helper must rank #1 at verification frontier to restore thm:main"
        );
        assert_eq!(
            actions[0].get("action_kind").and_then(JsonVal::as_str),
            Some("check")
        );
        assert!(
            actions[0].get("restored").and_then(JsonVal::as_u64).unwrap_or(0) >= 1,
            "verifying lem:helper must restore downstream thm:main"
        );

        // 3c. Now audit & verify `lem:helper` via `genius-audit-lean`, completing the premise closure!
        let lem_audit = run_cli_ok_json(&[
            "genius-audit-lean",
            "--module",
            "FormalSpectral",
            "--decl",
            "FormalSpectral.lem_helper_formal",
            "--lean-bin",
            mock_lean.to_str().unwrap(),
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--occ",
            &lem_helper_id.to_string(),
            "--context-sha256",
            &lem_helper_ctx,
            "--json",
        ]);
        assert_eq!(lem_audit.get("formal_pass").and_then(JsonVal::as_bool), Some(true));

        // Now `genius-query` in `--mode proof` AND `--min-tier 1` (CLI & MCP) MUST include `thm:main`
        // (along with atomic prerequisites `asm:pos` and `lem:helper`) while STILL excluding `lean_sorry_id`!
        let proof_after_cli = run_cli_ok_json(&[
            "genius-query",
            hosted_bpack.to_str().unwrap(),
            "ρ₂ ≤ α",
            "--mode",
            "proof",
            "--budget",
            "400",
            "--ledger",
            hosted_ledger.to_str().unwrap(),
            "--min-tier",
            "1",
            "--json",
        ]);
        let proof_after_mcp = call_mcp_tool(
            &mut mcp_engine,
            4,
            "babelea_genius_query",
            r#"{"query":"ρ₂ ≤ α","mode":"proof","budget_tokens":400,"min_tier":1}"#,
        );
        assert_eq!(proof_after_cli, proof_after_mcp);

        let proof_selected: Vec<u64> = proof_after_cli
            .get("selected_claim_ids")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .iter()
            .filter_map(JsonVal::as_u64)
            .collect();
        let proof_included: Vec<u64> = proof_after_cli
            .get("included_occ_ids")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .iter()
            .filter_map(JsonVal::as_u64)
            .collect();
        assert_eq!(proof_selected, vec![thm_main_id]);
        assert!(
            proof_included.contains(&asm_pos_id) && proof_included.contains(&lem_helper_id),
            "proof bundle must atomically lift mandatory prerequisites asm:pos & lem:helper"
        );
        assert!(
            !proof_included.contains(&lean_sorry_id),
            "sorry-tainted Lean theorem must never enter proof mode"
        );
    }

    // -----------------------------------------------------------------------
    // Step 4: Cross-Paper `genius-compose` (CLI & MCP `babelea_genius_compose`)
    // -----------------------------------------------------------------------
    // Compose `asm:pos` (`4 <= x` in `2503.11001v1_spectral.tex`, lifted via `thm:main` or directly)
    // against `thm:upper` (`y < 4` in `paper_upper_cap.tex`):
    // - Without aliases, `x` and `y` belong to disjoint papers -> not `unsat`, `unmapped_vars` lists both.
    let roots_csv = format!("{asm_pos_id},{thm_upper_id}");
    let compose_unaliased = run_cli_ok_json(&[
        "genius-compose",
        hosted_bpack.to_str().unwrap(),
        "--roots",
        &roots_csv,
        "--json",
    ]);
    assert_ne!(
        compose_unaliased.get("status").and_then(JsonVal::as_str),
        Some("unsat"),
        "disjoint cross-paper variables must not collide without explicit alias"
    );
    let unmapped = compose_unaliased
        .get("unmapped_vars")
        .and_then(JsonVal::as_arr)
        .expect("unmapped_vars");
    assert_eq!(unmapped.len(), 2);

    // - With explicit cross-paper alias equating `x` and `y` -> `status == "unsat"` and exact 1-minimal MUC!
    let aliases_arg = format!(r#"[[ "{asm_pos_id}:x", "{thm_upper_id}:y" ]]"#);
    let compose_unsat_cli = run_cli_ok_json(&[
        "genius-compose",
        hosted_bpack.to_str().unwrap(),
        "--roots",
        &roots_csv,
        "--aliases",
        &aliases_arg,
        "--json",
    ]);
    let compose_unsat_mcp = call_mcp_tool(
        &mut mcp_engine,
        5,
        "babelea_genius_compose",
        &format!(
            r#"{{"roots":["{asm_pos_id}","{thm_upper_id}"],"aliases":"[[\"{asm_pos_id}:x\",\"{thm_upper_id}:y\"]]"}}"#
        ),
    );
    assert_eq!(compose_unsat_cli, compose_unsat_mcp);
    assert_eq!(
        compose_unsat_cli.get("status").and_then(JsonVal::as_str),
        Some("unsat")
    );
    assert_eq!(
        compose_unsat_cli.get("is_unsat").and_then(JsonVal::as_bool),
        Some(true)
    );
    let mut muc_ids: Vec<u64> = compose_unsat_cli
        .get("muc_occ_ids")
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_u64)
        .collect();
    muc_ids.sort_unstable();
    let mut expected_muc = vec![asm_pos_id, thm_upper_id];
    expected_muc.sort_unstable();
    assert_eq!(muc_ids, expected_muc, "1-minimal MUC must pinpoint exact conflicting occurrences");

    // -----------------------------------------------------------------------
    // Step 5: MCP Path Traversal & Symlink Escape Confinement
    // -----------------------------------------------------------------------
    let traversal_raw = rpc_with_default_tok(
        &mut mcp_engine,
        r#"{"jsonrpc":"2.0","id":90,"method":"tools/call","params":{"name":"babelea_genius_query","arguments":{"query":"spectral","ledger_path":"../outside.jsonl"}}}"#,
    )
    .unwrap();
    let traversal_resp = parse_json(&traversal_raw).unwrap();
    assert_eq!(
        traversal_resp
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(JsonVal::as_bool),
        Some(true),
        "../ ledger_path traversal via tools/call must be rejected with isError=true"
    );

    let direct_traversal_raw = rpc_with_default_tok(
        &mut mcp_engine,
        r#"{"jsonrpc":"2.0","id":901,"method":"babelea_genius_query","params":{"query":"spectral","ledger_path":"../outside.jsonl"}}"#,
    )
    .unwrap();
    let direct_traversal_resp = parse_json(&direct_traversal_raw).unwrap();
    assert!(
        direct_traversal_resp.get("error").is_some(),
        "direct RPC ../ ledger_path traversal must return JSON-RPC error"
    );

    #[cfg(unix)]
    {
        let outside_ledger = tmp.path().join("outside_secret.jsonl");
        fs::write(&outside_ledger, "").unwrap();
        let sym_inside = hosted_bpack.parent().unwrap().join("symlink_escape.jsonl");
        std::os::unix::fs::symlink(&outside_ledger, &sym_inside).unwrap();

        let sym_raw = rpc_with_default_tok(
            &mut mcp_engine,
            r#"{"jsonrpc":"2.0","id":91,"method":"tools/call","params":{"name":"babelea_genius_query","arguments":{"query":"spectral","ledger_path":"symlink_escape.jsonl"}}}"#,
        )
        .unwrap();
        let sym_resp = parse_json(&sym_raw).unwrap();
        assert_eq!(
            sym_resp
                .get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonVal::as_bool),
            Some(true),
            "symlinked ledger_path inside bound directory must be rejected"
        );
        let _ = fs::remove_file(&sym_inside);
    }

    // -----------------------------------------------------------------------
    // Step 6: Fail-Closed Secret Check & Live `HostedGateway` HTTP / MCP / Badge
    // -----------------------------------------------------------------------
    assert!(
        resolve_hosted_secret_from_env("BABELEA_NONEXISTENT_SECRET_ENV_G6_TEST").is_err(),
        "resolve_hosted_secret_from_env must fail closed when env var is missing"
    );
    let fail_closed_cli = Command::new(babelea_bin())
        .args([
            "genius-serve-hosted",
            hosted_bpack.to_str().unwrap(),
            "--bind",
            "127.0.0.1:0",
            "--secret-env",
            "BABELEA_NONEXISTENT_SECRET_ENV_G6_TEST",
        ])
        .env_remove("BABELEA_NONEXISTENT_SECRET_ENV_G6_TEST")
        .output()
        .expect("run genius-serve-hosted without secret");
    assert!(
        !fail_closed_cli.status.success(),
        "genius-serve-hosted CLI must exit non-zero when HMAC secret env var is unset"
    );

    // 6a. Library helper `start_hosted_gateway_from_packs` seeding `.bpack` + `.bsrc` + `TrustLedger`.
    let mut serve_opts = HostedServeOptions::new(
        vec![hosted_bpack.clone()],
        b"g6-super-secret-hmac-key-2026".to_vec(),
    );
    serve_opts.ledger_path = Some(hosted_ledger.clone());
    let mut gateway =
        start_hosted_gateway_from_packs(&serve_opts).expect("start_hosted_gateway_from_packs");
    let gw_addr = gateway.local_addr();

    // Live `GET /healthz`
    let (health_code, health_body) = send_raw_http(
        gw_addr,
        &format!("GET /healthz HTTP/1.1\r\nHost: {gw_addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(health_code, 200);
    let health_json = parse_json(&health_body).expect("healthz JSON");
    assert_eq!(health_json.get("status").and_then(JsonVal::as_str), Some("ok"));
    assert_eq!(health_json.get("shard_count").and_then(JsonVal::as_u64), Some(1));
    assert!(
        health_json
            .get("shard_sha256")
            .and_then(JsonVal::as_str)
            .is_some_and(|h| h.len() == 64),
        "healthz must expose 64-hex shard_sha256"
    );
    assert!(
        health_json
            .get("ledger_head_sha256")
            .and_then(JsonVal::as_str)
            .is_some_and(|h| h.len() == 64),
        "healthz must expose 64-hex ledger_head_sha256"
    );

    // Live `POST /mcp` (`initialize` + `tools/call` `babelea_query`)
    let mcp_init_body = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
    let (mcp_init_code, mcp_init_resp) = send_raw_http(
        gw_addr,
        &format!(
            "POST /mcp HTTP/1.1\r\nHost: {gw_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{mcp_init_body}",
            mcp_init_body.len()
        ),
    );
    assert_eq!(mcp_init_code, 200);
    let mcp_init_json = parse_json(&mcp_init_resp).expect("POST /mcp initialize JSON");
    assert!(mcp_init_json.get("result").is_some());

    let mcp_q_body = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"Spectral Convergence contraction","top_k":5}}}"#;
    let (mcp_q_code, mcp_q_resp) = send_raw_http(
        gw_addr,
        &format!(
            "POST /mcp HTTP/1.1\r\nHost: {gw_addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{mcp_q_body}",
            mcp_q_body.len()
        ),
    );
    assert_eq!(mcp_q_code, 200);
    assert!(
        !mcp_q_resp.contains(RESTRICTED_BODY_SENTINEL)
            && !mcp_q_resp.contains(PRIVATE_OPENREVIEW_SENTINEL)
    );
    let mcp_q_json = parse_json(&mcp_q_resp).expect("POST /mcp babelea_query JSON");
    assert!(mcp_q_json.get("result").is_some());

    // Live `GET /v1/claims/<occ_id>/badge` reflecting the recorded Tier-1 `FormalPass` receipt!
    #[cfg(unix)]
    {
        let (badge_code, badge_body) = send_raw_http(
            gw_addr,
            &format!(
                "GET /v1/claims/{thm_main_id}/badge HTTP/1.1\r\nHost: {gw_addr}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(badge_code, 200);
        let badge_json = parse_json(&badge_body).expect("claim badge JSON");
        assert_eq!(badge_json.get("schemaVersion").and_then(JsonVal::as_u64), Some(1));
        assert_eq!(
            badge_json.get("label").and_then(JsonVal::as_str),
            Some("Babelea-Genius")
        );
        assert_eq!(
            badge_json.get("message").and_then(JsonVal::as_str),
            Some("formal verified"),
            "claim badge must reflect Tier-1 FormalPass receipt seeded from TrustLedger: {badge_body}"
        );
        assert_eq!(
            badge_json.get("color").and_then(JsonVal::as_str),
            Some("brightgreen")
        );
    }

    gateway.shutdown();

    // 6b. Also verify CLI `babelea genius-serve-hosted` subprocess lifecycle end-to-end!
    #[cfg(unix)]
    {
        let mut child = Command::new(babelea_bin())
            .args([
                "genius-serve-hosted",
                hosted_bpack.to_str().unwrap(),
                "--bind",
                "127.0.0.1:0",
                "--ledger",
                hosted_ledger.to_str().unwrap(),
                "--workers",
                "2",
            ])
            .env(DEFAULT_HOSTED_SECRET_ENV, "cli-hosted-hmac-secret-2026")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn genius-serve-hosted");

        let mut stdout_reader = BufReader::new(child.stdout.take().expect("child stdout"));
        let mut banner = String::new();
        stdout_reader
            .read_line(&mut banner)
            .expect("read listening banner");
        let addr_str = banner
            .trim()
            .strip_prefix("babelea genius-serve-hosted listening on http://")
            .unwrap_or_else(|| panic!("unexpected banner from genius-serve-hosted: {banner}"));
        let cli_addr: SocketAddr = addr_str.parse().expect("parse CLI listen SocketAddr");

        let (cli_badge_code, cli_badge_body) = send_raw_http(
            cli_addr,
            &format!(
                "GET /v1/claims/{thm_main_id}/badge HTTP/1.1\r\nHost: {cli_addr}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert_eq!(cli_badge_code, 200);
        let cli_badge_json = parse_json(&cli_badge_body).unwrap();
        assert_eq!(
            cli_badge_json.get("message").and_then(JsonVal::as_str),
            Some("formal verified")
        );

        if let Some(mut child_stdin) = child.stdin.take() {
            let _ = writeln!(child_stdin, "shutdown");
            let _ = child_stdin.flush();
        }
        let status = child.wait().expect("wait for genius-serve-hosted clean shutdown");
        assert!(status.success(), "genius-serve-hosted should exit 0 on clean shutdown");
    }
}

#[test]
fn multi_shard_partitioning_and_stale_context_invalidation_work_end_to_end() {
    let tmp = TempTestDir::new("multishard_stale");
    let src_dir = tmp.path().join("papers");
    fs::create_dir_all(&src_dir).expect("create papers dir");

    fs::write(
        src_dir.join("p0_assumptions.tex"),
        r#"\begin{assumption}
\label{asm:shared}
Assume $\alpha > 0$.
\end{assumption}
"#,
    )
    .unwrap();

    fs::write(
        src_dir.join("p1.tex"),
        r#"\documentclass{article}
\title{Paper One Multi-Shard}
\begin{document}
\input{p0_assumptions}
\begin{theorem}
\label{thm:p1}
Assuming \Cref{asm:shared}, spectral bound $\rho_{2} \le \alpha$.
\end{theorem}
\end{document}
"#,
    )
    .unwrap();

    fs::write(
        src_dir.join("p2.md"),
        "# Paper Two Multi-Shard\n\nTheorem 2.1: Secondary operator estimate $\\gamma_{1} \\le \\delta$ across extended Hilbert spaces with explicit constants.\n",
    )
    .unwrap();

    let out_bpack = tmp.path().join("sharded").join("multi.bpack");
    let ledger_path = tmp.path().join("sharded").join("multi.trust.jsonl");

    // Force `K > 1` shards via `--max-shard-bytes 80`.
    let build_rep = run_cli_ok_json(&[
        "genius-build",
        src_dir.to_str().unwrap(),
        out_bpack.to_str().unwrap(),
        "--max-shard-bytes",
        "80",
        "--json",
    ]);
    assert!(
        build_rep.get("num_shards").and_then(JsonVal::as_u64).unwrap_or(0) >= 2,
        "expected multi-shard partitioning with --max-shard-bytes 80: {}",
        build_rep.to_json_string()
    );

    let loaded_v1 =
        babelea::genius_pipeline::load_genius_corpus_from_paths(&out_bpack, None, None, None)
            .expect("load multi-shard corpus");
    let (thm_p1_id, thm_p1_ctx_v1) = loaded_v1
        .corpus
        .occurrence_ids()
        .into_iter()
        .find_map(|id| {
            let o = loaded_v1.corpus.get_occurrence(id)?;
            if o.text.contains(r"\rho_{2} \le \alpha") {
                let hex = babelea::serve::bproof::hex_encode_32(loaded_v1.context_map.get(&id)?);
                Some((id, hex))
            } else {
                None
            }
        })
        .expect("locate thm:p1 in multi-shard corpus");

    // Record a Tier-1 FormalPass receipt pinned to `thm_p1_ctx_v1`.
    let _ = run_cli_ok_json(&[
        "genius-verify-receipt",
        ledger_path.to_str().unwrap(),
        "--occ",
        &thm_p1_id.to_string(),
        "--context-sha256",
        &thm_p1_ctx_v1,
        "--outcome",
        "formal_pass",
        "--plan-sha256",
        "1111111111111111111111111111111111111111111111111111111111111111",
        "--artifact-sha256",
        "2222222222222222222222222222222222222222222222222222222222222222",
        "--json",
    ]);

    // Verify `thm:p1` passes `--mode proof --min-tier 1` on multi-shard corpus (and via MCP!).
    let mut mcp_engine = OverlayEngine::open(&out_bpack, None).expect("open multi-shard bpack");
    let mcp_proof_v1 = call_mcp_tool(
        &mut mcp_engine,
        10,
        "babelea_genius_query",
        r#"{"query":"ρ₂ ≤ α","mode":"proof","min_tier":1}"#,
    );
    assert_eq!(
        mcp_proof_v1
            .get("selected_claim_ids")
            .and_then(JsonVal::as_arr)
            .unwrap()
            .iter()
            .filter_map(JsonVal::as_u64)
            .collect::<Vec<_>>(),
        vec![thm_p1_id]
    );

    // Now mutate the upstream standing assumption (`\alpha > 0` -> `\alpha > 1`) without changing
    // `thm:p1`'s own text (`occ_id` stays identical if byte span/text match, or let's verify
    // stale_context invalidation when an older wrong `context_sha256` receipt exists for the new occ_id!).
    fs::write(
        src_dir.join("p0_assumptions.tex"),
        r#"\begin{assumption}
\label{asm:shared}
Assume $\alpha > 1$.
\end{assumption}
"#,
    )
    .unwrap();

    let _ = run_cli_ok_json(&[
        "genius-build",
        src_dir.to_str().unwrap(),
        out_bpack.to_str().unwrap(),
        "--max-shard-bytes",
        "80",
        "--json",
    ]);

    let loaded_v2 = babelea::genius_pipeline::load_genius_corpus_from_paths(
        &out_bpack,
        Some(&ledger_path),
        None,
        None,
    )
    .expect("load rebuilt corpus with old ledger");
    let (thm_p1_id_v2, thm_p1_ctx_v2) = loaded_v2
        .corpus
        .occurrence_ids()
        .into_iter()
        .find_map(|id| {
            let o = loaded_v2.corpus.get_occurrence(id)?;
            if o.text.contains(r"\rho_{2} \le \alpha") {
                let hex = babelea::serve::bproof::hex_encode_32(loaded_v2.context_map.get(&id)?);
                Some((id, hex))
            } else {
                None
            }
        })
        .expect("locate thm:p1 v2");
    assert_eq!(thm_p1_id, thm_p1_id_v2, "unchanged theorem span keeps deterministic occ_id");
    assert_ne!(
        thm_p1_ctx_v1, thm_p1_ctx_v2,
        "upstream assumption drift must change premise-closure context_sha256"
    );
    let summary_v2 = loaded_v2.trust_summaries.get(&thm_p1_id_v2).unwrap();
    assert!(
        summary_v2.stale_context,
        "TrustLedger receipt pinned to old context_sha256 must be flagged stale_context"
    );

    // Because the FormalPass receipt is now stale, `--mode proof` and `--min-tier 1` MUST exclude `thm:p1`!
    let proof_v2 = run_cli_ok_json(&[
        "genius-query",
        out_bpack.to_str().unwrap(),
        "ρ₂ ≤ α",
        "--mode",
        "proof",
        "--ledger",
        ledger_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        proof_v2
            .get("selected_claim_ids")
            .and_then(JsonVal::as_arr)
            .map(<[JsonVal]>::len),
        Some(0),
        "stale FormalPass receipt must not qualify for proof mode after premise drift"
    );
}


#[test]
fn counterexample_mode_btomb_tombstones_and_hosted_vote_replay_work_end_to_end() {
    let tmp = TempTestDir::new("counterexample_btomb_votes");
    let src_dir = tmp.path().join("corpus");
    fs::create_dir_all(&src_dir).unwrap();

    fs::write(
        src_dir.join("flawed_paper.tex"),
        r#"\documentclass{article}
\title{Flawed Contraction Conjecture}
\begin{document}
\begin{lemma}
\label{lem:flawed}
Conjectured step size $\eta \le 2$ converges universally.
\end{lemma}
\begin{theorem}
\label{thm:downstream}
Assuming \Cref{lem:flawed}, global rate $\eta \le 1$ holds without regularization.
\end{theorem}
\end{document}
"#,
    )
    .unwrap();

    fs::write(
        src_dir.join("sound_paper.tex"),
        r#"\documentclass{article}
\title{Sound Contraction Bound}
\begin{document}
\begin{theorem}
\label{thm:sound}
Verified damped step size $\eta \le 1$ converges monotonically.
\end{theorem}
\end{document}
"#,
    )
    .unwrap();

    let bpack = tmp.path().join("out").join("ce.bpack");
    let ledger = default_trust_ledger_path(&bpack);

    let _ = run_cli_ok_json(&[
        "genius-build",
        src_dir.to_str().unwrap(),
        bpack.to_str().unwrap(),
        "--json",
    ]);

    let loaded =
        babelea::genius_pipeline::load_genius_corpus_from_paths(&bpack, None, None, None).unwrap();
    let mut lem_flawed = None;
    let mut thm_downstream = None;
    let mut thm_sound = None;
    for id in loaded.corpus.occurrence_ids() {
        let o = loaded.corpus.get_occurrence(id).unwrap();
        let hex = babelea::serve::bproof::hex_encode_32(loaded.context_map.get(&id).unwrap());
        if o.doc_id == "flawed_paper.tex" && o.text.contains(r"\eta \le 2") {
            lem_flawed = Some((id, hex));
        } else if o.doc_id == "flawed_paper.tex" && o.text.contains("without regularization") {
            thm_downstream = Some((id, hex));
        } else if o.doc_id == "sound_paper.tex" {
            thm_sound = Some((id, hex));
        }
    }
    let (flawed_id, flawed_ctx) = lem_flawed.unwrap();
    let (down_id, down_ctx) = thm_downstream.unwrap();
    let (sound_id, sound_ctx) = thm_sound.unwrap();

    // Give `thm:downstream` and `thm:sound` FormalPass receipts, then REFUTE `lem:flawed`
    // and endorse `thm:sound` in TrustLedger.
    for (oid, ctx) in [(down_id, &down_ctx), (sound_id, &sound_ctx)] {
        let _ = run_cli_ok_json(&[
            "genius-verify-receipt",
            ledger.to_str().unwrap(),
            "--occ",
            &oid.to_string(),
            "--context-sha256",
            ctx,
            "--outcome",
            "formal_pass",
            "--plan-sha256",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "--artifact-sha256",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "--json",
        ]);
    }
    let _ = run_cli_ok_json(&[
        "genius-verify-receipt",
        ledger.to_str().unwrap(),
        "--occ",
        &flawed_id.to_string(),
        "--context-sha256",
        &flawed_ctx,
        "--outcome",
        "refuted",
        "--plan-sha256",
        "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        "--artifact-sha256",
        "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        "--json",
    ]);
    let _ = run_cli_ok_json(&[
        "genius-endorse",
        ledger.to_str().unwrap(),
        "--occ",
        &sound_id.to_string(),
        "--context-sha256",
        &sound_ctx,
        "--actor",
        "github:reviewer42:mit.edu",
        "--kind",
        "endorse",
        "--artifact-sha256",
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "--repo-commit",
        "abcdef1234567",
        "--note",
        "Reproduced contraction plot",
        "--json",
    ]);

    // Transitive dependency demotion: `thm:downstream` depends on refuted `lem:flawed`, so
    // `--mode proof` MUST exclude both `lem:flawed` and `thm:downstream` while keeping `thm:sound`!
    let proof_q = run_cli_ok_json(&[
        "genius-query",
        bpack.to_str().unwrap(),
        "η ≤ 1",
        "--mode",
        "proof",
        "--ledger",
        ledger.to_str().unwrap(),
        "--json",
    ]);
    let proof_sel: Vec<u64> = proof_q
        .get("selected_claim_ids")
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_u64)
        .collect();
    assert_eq!(proof_sel, vec![sound_id]);

    // `--mode counterexample --top-k 1` boosts refuted/challenged claims above unchallenged claims!
    let ce_q = run_cli_ok_json(&[
        "genius-query",
        bpack.to_str().unwrap(),
        "step size converges",
        "--mode",
        "counterexample",
        "--top-k",
        "1",
        "--ledger",
        ledger.to_str().unwrap(),
        "--json",
    ]);
    let ce_sel: Vec<u64> = ce_q
        .get("selected_claim_ids")
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_u64)
        .collect();
    assert_eq!(ce_sel, vec![flawed_id]);

    // Verify HostedGateway vote replay seeds the refutation & endorsement votes over loopback cleanly!
    let mut serve_opts = HostedServeOptions::new(
        vec![bpack.clone()],
        b"g6-vote-replay-hmac-secret-2026".to_vec(),
    );
    serve_opts.ledger_path = Some(ledger.clone());
    let mut gw = start_hosted_gateway_from_packs(&serve_opts).expect("start HostedGateway with votes");
    let addr = gw.local_addr();
    let (sound_code, sound_badge) = send_raw_http(
        addr,
        &format!("GET /v1/claims/{sound_id}/badge HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(sound_code, 200);
    assert_eq!(
        parse_json(&sound_badge)
            .unwrap()
            .get("message")
            .and_then(JsonVal::as_str),
        Some("formal verified")
    );
    let (flawed_code, flawed_badge) = send_raw_http(
        addr,
        &format!("GET /v1/claims/{flawed_id}/badge HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(flawed_code, 200);
    let flawed_msg = parse_json(&flawed_badge)
        .unwrap()
        .get("message")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    assert!(
        flawed_msg.contains("dispute"),
        "refuted claim badge in HostedGateway must reflect seeded dispute, got: {flawed_msg}"
    );
    gw.shutdown();

    // Tombstone `thm:sound` in `.btomb` via `MultiShardResearchStore::tombstone_occurrence`
    // and verify `genius-query` immediately respects `.btomb`!
    let mut store = babelea::research::MultiShardResearchStore::open(&bpack).unwrap();
    assert!(store.tombstone_occurrence(sound_id).unwrap());

    let proof_after_tomb = run_cli_ok_json(&[
        "genius-query",
        bpack.to_str().unwrap(),
        "η ≤ 1",
        "--mode",
        "proof",
        "--ledger",
        ledger.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        proof_after_tomb
            .get("selected_claim_ids")
            .and_then(JsonVal::as_arr)
            .map(<[JsonVal]>::len),
        Some(0),
        ".btomb tombstoned occurrence must be excluded from genius-query"
    );
}

#[test]
fn unbound_mcp_engine_and_invalid_cli_arguments_fail_closed() {
    // 1. Unbound in-memory OverlayEngine (no bound `.bpack` path) must fail closed on all 3 MCP tools.
    let tmp = TempTestDir::new("cli_validation");
    let seed_doc = tmp.path().join("seed.md");
    fs::write(&seed_doc, "# Seed\n\nTheorem 1: $x \\le y$.\n").unwrap();
    let seed_bp = tmp.path().join("seed.bpack");
    let _ = run_cli_ok_json(&[
        "genius-build",
        seed_doc.to_str().unwrap(),
        seed_bp.to_str().unwrap(),
        "--json",
    ]);
    let in_mem_bpack = babelea::bpack::Bpack::from_bytes(fs::read(&seed_bp).unwrap()).unwrap();
    let mut unbound = OverlayEngine::from_bpack(in_mem_bpack);
    assert!(unbound.bpack_path().is_none());
    for (idx, (tool, args)) in [
        ("babelea_genius_query", r#"{"query":"spectral"}"#),
        ("babelea_genius_frontier", r#"{}"#),
        ("babelea_genius_compose", r#"{"roots":["1"]}"#),
    ]
    .into_iter()
    .enumerate()
    {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"{tool}","arguments":{args}}}}}"#,
            200 + idx
        );
        let raw = rpc_with_default_tok(&mut unbound, &req).unwrap();
        let resp = parse_json(&raw).unwrap();
        assert_eq!(
            resp.get("result")
                .and_then(|r| r.get("isError"))
                .and_then(JsonVal::as_bool),
            Some(true),
            "unbound MCP engine must reject {tool}"
        );
    }

    // 2. CLI fail-closed validation checks.
    let dummy_bpack = tmp.path().join("missing.bpack");

    assert!(!run_cli(&[
        "genius-build",
        tmp.path().to_str().unwrap(),
        dummy_bpack.to_str().unwrap(),
        "--mode",
        "invalid-mode",
    ])
    .status
    .success());

    assert!(!run_cli(&[
        "genius-query",
        dummy_bpack.to_str().unwrap(),
        "x <= y",
        "--min-tier",
        "4",
    ])
    .status
    .success());

    // `genius-audit-lean --ledger` without `--occ` / `--context-sha256` fails closed.
    let ledger = tmp.path().join("audit.jsonl");
    assert!(!run_cli(&[
        "genius-audit-lean",
        "--module",
        "M",
        "--decl",
        "M.d",
        "--ledger",
        ledger.to_str().unwrap(),
    ])
    .status
    .success());

    // Empty secret env var value (`""`) fails closed on `genius-serve-hosted`.
    let empty_secret_out = Command::new(babelea_bin())
        .args([
            "genius-serve-hosted",
            dummy_bpack.to_str().unwrap(),
            "--secret-env",
            "BABELEA_EMPTY_SECRET_G6",
        ])
        .env("BABELEA_EMPTY_SECRET_G6", "   ")
        .output()
        .unwrap();
    assert!(!empty_secret_out.status.success());
}


#[test]
fn adversarial_hosted_bootstrap_survives_rate_capacity_one_and_short_secret_rejected() {
    use babelea::genius_pipeline::{
        build_genius_shards, default_trust_ledger_path, resolve_hosted_secret_from_env,
        start_hosted_gateway_from_packs, GeniusBuildConfig, HostedServeOptions,
    };
    use babelea::tokenizer::O200kTokenizer;
    use babelea::trust::{
        apply_community_endorsement_file, ActorIdentity, ActorRole, CommunityEndorseRequest,
        EndorseActionKind,
    };

    // 1. Short (< 16 bytes) HMAC secret in env must fail closed.
    let env_name = format!("BABELEA_SHORT_SECRET_TEST_{}", std::process::id());
    std::env::set_var(&env_name, "too-short");
    assert!(
        resolve_hosted_secret_from_env(&env_name).is_err(),
        "secrets shorter than 16 bytes must be rejected"
    );
    std::env::remove_var(&env_name);

    // 2. Seeding 20 historical votes from the SAME principal when rate_capacity == 1
    //    must succeed in-memory without triggering HTTP 429 self-DoS at startup!
    let dir = std::env::temp_dir().join(format!("babelea_g6_adv_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let src_dir = dir.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(
        src_dir.join("paper.tex"),
        "\\begin{theorem}\\label{thm:1}For $x > 0$, $x + 1 > 1$.\\end{theorem}\n",
    )
    .unwrap();
    // Place an oversized dummy non-OpenReview JSON file (> 64 KiB) to verify bounded sniffer skips cleanly.
    std::fs::write(src_dir.join("dataset.json"), format!("{{\"data\": \"{}\"}}", "a".repeat(90_000)))
        .unwrap();

    let out_bpack = dir.join("out.bpack");
    let tok = O200kTokenizer::new();
    let cfg = GeniusBuildConfig::new(src_dir.to_string_lossy().into_owned(), out_bpack.to_string_lossy().into_owned());
    let rep = build_genius_shards(&cfg, &tok).unwrap();
    assert_eq!(rep.openreview_forums, 0);

    let ledger_path = default_trust_ledger_path(&out_bpack);
    for k in 0..10u64 {
        let req = CommunityEndorseRequest {
            occ_ids: vec![1000 + k],
            scope: "default".to_string(),
            context_sha256: [0x22; 32],
            actor: ActorIdentity::new("github", "same_researcher", None, ActorRole::Researcher).unwrap(),
            action: EndorseActionKind::Endorse,
            artifact_sha256: Some([0x33; 32]),
            repo_commit: Some("abcdef1234567".to_string()),
            counterexample_span: None,
            note: Some("verified".to_string()),
        };
        apply_community_endorsement_file(&ledger_path, &req).unwrap();
    }

    let mut opts = HostedServeOptions::new(
        vec![out_bpack],
        b"0123456789abcdef0123456789abcdef".to_vec(),
    );
    opts.ledger_path = Some(ledger_path);
    opts.rate_capacity = 1;
    opts.rate_refill_per_sec = 0.01;

    let mut gw = start_hosted_gateway_from_packs(&opts)
        .expect("in-memory ledger seeding must not consume public rate-limit tokens");
    assert!(gw.port() > 0);
    gw.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
}
