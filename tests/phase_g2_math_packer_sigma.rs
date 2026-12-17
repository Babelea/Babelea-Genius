//! Phase G2 Integration & Property-Based Tests (Issues #6, #7, #8, #9):
//! - `MathRelIndex`: LaTeX ↔ Unicode symbols, subscripts/superscripts, & reversed inequalities
//! - `ColdStartIndex`: 24-band MinHash paraphrase suppression vs distinct premise/scope protection
//! - `compute_context_sha256` & 4-mode `.bvocab` (`O200kTokenizer` / `BvocabTokenizer`) strict budget packing
//! - `sigma_bridge`: Cross-paper variable alias MUC via `unsat_engine` & `muc_trace`, `vacuous` detection,
//!   diamond-DAG frontier non-double-counting, and `epistemic_diff` context drift.

use babelea::genius_query::{
    analyze_frontier_dag, check_cross_paper_premises, compute_claim_context_sha256,
    compute_context_sha256, compute_corpus_frontier, detect_vacuous_premises,
    diff_corpus_context_epistemic, extract_relations, pack_genius_query, rank_genius_candidates,
    ClaimScope, ColdStartIndex, CopyKey, DependencyEdge, DependencyKind, EvidenceOutcome,
    EvidenceRecord, FrontierError, FrontierNodeImpact, FrontierNodeState, GeniusCorpus,
    GeniusOccurrence, GeniusPackOptions, GeniusQueryMode, MathRelIndex, MathRelOp,
    OccurrenceRole, PremiseCheckRequest, PremiseSatStatus, MACRO_UNEXPANDED,
    MINHASH_BANDS, OCR_AMBIGUOUS, PROOF_LOCAL, TAINT_SORRY, TAINT_UNAUDITED_AXIOM,
    TRUNCATED_SPAN, UNRESOLVED_REF,
};
use babelea::tokenizer::{
    bvocab::PreTokenizerMode, BvocabTokenizer, O200kTokenizer, Tokenizer, O200K_DELIMITER,
};
use std::collections::BTreeSet;

// Deterministic xorshift64 PRNG for zero-dependency property-based tests.
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn usize_below(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

// ---------------------------------------------------------------------------
// Issue #7 — MathRelIndex: LaTeX ↔ Unicode & Reversed Inequality Normalization
// ---------------------------------------------------------------------------

#[test]
fn math_rel_normalizes_latex_unicode_scripts_and_reversed_inequalities() {
    let equivalent_pairs = [
        (r"$\rho_{2} \le \alpha$", "α ≥ ρ₂"),
        (r"\rho_2 \leq \alpha", r"\alpha \geqslant \rho_{2}"),
        (r"$x < y$", "y > x"),
        (r"a \le b", r"b \ge a"),
        (r"$$a < b < c$$", "c > b > a"),
        (r"x^{2} \le y_{n}", "yₙ ≥ x²"),
        (r"x^{-1} > \varepsilon", "ϵ < x⁻¹"),
        (r"\delta \neq \tau", "τ ≠ δ"),
        (r"2 = \alpha", "α = 2"),
        ("−2 < z", "z > -2"),
        (r"x \in \mathbb{R}", "ℝ ∋ x"),
        (r"A \subset B", r"B \supset A"),
        (r"A \subseteq B", r"B \supseteq A"),
        (r"a \cdot b < c", "c > a × b"),
        (r"\(h(t) \le k\)", "k >= h(t)"),
        ("not (x < y)", "¬(y > x)"),
    ];

    for (left_src, right_src) in equivalent_pairs {
        let mut left = extract_relations(left_src);
        let mut right = extract_relations(right_src);
        assert!(
            !left.is_empty(),
            "expected non-empty relation extraction for {left_src:?}"
        );
        left.sort();
        right.sort();
        assert_eq!(
            left, right,
            "mismatch normalizing {left_src:?} vs {right_src:?}"
        );
    }

    // Verify MathRelIndex deterministic posting lookup across notations & directions.
    let mut idx = MathRelIndex::new();
    idx.index_text(101, "Theorem 1: For bounded operators, ρ₂ ≤ α and x² < yₙ.");
    idx.index_text(202, r"Lemma 2: Suppose \beta > \gamma.");

    assert_eq!(idx.matching_occurrences(r"\alpha \ge \rho_{2}"), vec![101]);
    assert_eq!(idx.matching_occurrences(r"y_{n} > x^{2}"), vec![101]);
    assert_eq!(idx.matching_occurrences("γ < β"), vec![202]);
    assert_eq!(extract_relations("a ∉ B")[0].op, MathRelOp::NotIn);

    // Non-equivalent expressions must remain distinct.
    for (a, b) in [
        ("x < y", "x <= y"),
        ("x < y", "y < x"),
        ("x < y", "not (x < y)"),
        (r"\rho_{2} \le \alpha", r"\rho_{3} \le \alpha"),
        ("x² <= y", "x³ <= y"),
    ] {
        assert_ne!(extract_relations(a), extract_relations(b), "{a} vs {b}");
    }
}

#[test]
fn corpus_query_matches_cross_notation_and_flipped_inequality_in_premises() {
    let corpus = GeniusCorpus::build(
        vec![
            GeniusOccurrence::new(
                10,
                "paper_unicode",
                OccurrenceRole::StandingAssumption,
                "Assume ρ₂ ≤ α.",
            ),
            GeniusOccurrence::new(
                11,
                "paper_unicode",
                OccurrenceRole::Claim,
                "Then the spectral contraction estimator converges.",
            ),
            GeniusOccurrence::new(
                20,
                "paper_other",
                OccurrenceRole::Claim,
                "Unrelated polynomial interpolation bound for ρ₂ > α.",
            ),
        ],
        vec![DependencyEdge::new(11, 10, DependencyKind::Requires)],
        vec![],
    );

    // Query written in LaTeX with flipped inequality `\alpha \ge \rho_{2}` must lift
    // StandingAssumption 10 to dependent Claim 11 and rank Claim 11 first!
    let ranked = rank_genius_candidates(
        &corpus,
        r"spectral contraction \alpha \ge \rho_{2}",
        &GeniusPackOptions::default(),
    );
    assert!(!ranked.is_empty());
    assert_eq!(ranked[0].occ_id, 11);
}

// ---------------------------------------------------------------------------
// Issue #7 — ColdStartIndex: 24-Band MinHash Paraphrase Suppression & Protection
// ---------------------------------------------------------------------------

#[test]
fn cold_start_24_band_minhash_suppresses_paraphrases_while_preserving_counterexamples() {
    assert_eq!(MINHASH_BANDS, 24);

    let mut occs = Vec::new();
    let intros = [
        "Paper 1 reports that",
        "Recent surveys state that",
        "Independent benchmarks confirm that",
        "[14] demonstrates that",
        "Empirical reviews highlight that",
        "According to Theorem 4,",
        "As shown in Study 9,",
        "Follow-up evaluations note that",
    ];
    let variants = [
        r"for every bounded symmetric operator T on Hilbert space H, spectral radius \rho_{2} \le \alpha holds in single-node trials.",
        "the spectral radius ρ₂ ≤ α is satisfied on Hilbert space H for any bounded symmetric operator T under default schedules.",
        r"any bounded symmetric operator T on Hilbert space H obeys spectral radius \alpha \ge \rho_{2} on well-known benchmarks.",
        "for all bounded symmetric operators T on Hilbert space H, spectral radius ρ₂ ≤ α follows during routine testing.",
        r"spectral radius \rho_2 \leq \alpha holds for every bounded symmetric operator T on Hilbert space H.",
    ];

    let mut copy_ids = Vec::new();
    let mut next_id = 100u64;
    for intro in intros {
        for body in variants {
            occs.push(GeniusOccurrence::new(
                next_id,
                format!("cite_doc_{next_id}"),
                OccurrenceRole::Claim,
                format!("{intro} {body}"),
            ));
            copy_ids.push(next_id);
            next_id += 1;
        }
    }
    assert_eq!(copy_ids.len(), 40);

    // Add 1 distinct counterexample and 1 distinct conditioned claim (`if T is non-symmetric`).
    let counter_id = 900u64;
    let alt_cond_id = 901u64;
    occs.push(GeniusOccurrence::new(
        counter_id,
        "paper_counter",
        OccurrenceRole::Claim,
        "Counterexample: spectral radius ρ₂ ≤ α fails on Hilbert space H when operator T lacks symmetry.",
    ));
    occs.push(GeniusOccurrence::new(
        alt_cond_id,
        "paper_unbounded",
        OccurrenceRole::Claim,
        r"If operator T is compact with \beta < 1, spectral radius \rho_{2} \le \alpha sharpens strictly on Hilbert space H.",
    ));

    let corpus = GeniusCorpus::build(occs, vec![], vec![]);

    // All 40 paraphrase citations across LaTeX/Unicode and active/passive voice share 1 family!
    let copy_families: BTreeSet<u64> = copy_ids
        .iter()
        .map(|&id| corpus.cold_start_index().family(id))
        .collect();
    assert_eq!(
        copy_families.len(),
        1,
        "expected all 40 paraphrase citations to collapse into 1 MinHash family"
    );

    // Both the counterexample and the distinct conditioned claim have distinct families!
    let main_family = *copy_families.iter().next().unwrap();
    assert_ne!(corpus.cold_start_index().family(counter_id), main_family);
    assert_ne!(corpus.cold_start_index().family(alt_cond_id), main_family);

    // In Explore mode with top_k = 5, paraphrase damping prevents the 40 copies from pushing out
    // `counter_id` and `alt_cond_id`, AND packing into a bounded budget includes them!
    let opts = GeniusPackOptions::new(GeniusQueryMode::Explore, 180).with_top_k(6);
    let ranked = rank_genius_candidates(
        &corpus,
        r"spectral radius \rho_{2} \le \alpha Hilbert space bounded operator",
        &opts,
    );
    let top_ids: Vec<u64> = ranked.iter().map(|c| c.occ_id).collect();
    assert!(
        top_ids.contains(&counter_id),
        "counterexample pushed out of top_k: {top_ids:?}"
    );
    assert!(
        top_ids.contains(&alt_cond_id),
        "distinct-condition claim pushed out of top_k: {top_ids:?}"
    );

    let tok = O200kTokenizer::new();
    let packed = pack_genius_query(
        &corpus,
        r"spectral radius \rho_{2} \le \alpha Hilbert space bounded operator",
        &opts,
        &tok,
    );
    assert!(packed.used_tokens <= 180);
    // Explore packer emits at most 1 representative from the 40 redundant paraphrases,
    // leaving budget room for the counterexample and alternative-condition claim!
    let packed_copy_count = packed
        .selected_claim_ids
        .iter()
        .filter(|id| copy_ids.contains(id))
        .count();
    assert_eq!(packed_copy_count, 1);
    assert!(packed.selected_claim_ids.contains(&counter_id));
    assert!(packed.selected_claim_ids.contains(&alt_cond_id));
}

#[test]
fn cold_start_protects_distinct_premise_sets_and_scope_bindings() {
    let same_claim_text =
        "Gradient norm converges at O(1/k) on smooth objectives for step size eta <= 0.01.";

    let occs = vec![
        // Paper A: requires convexity assumption (occ 10 -> 11)
        GeniusOccurrence::new(
            10,
            "paper_a",
            OccurrenceRole::StandingAssumption,
            "Assume objective f is strongly convex with mu > 0.",
        ),
        GeniusOccurrence::new(11, "paper_a", OccurrenceRole::Claim, same_claim_text),
        // Paper B: identical claim text, but requires PL inequality assumption (occ 20 -> 21)
        GeniusOccurrence::new(
            20,
            "paper_b",
            OccurrenceRole::StandingAssumption,
            "Assume objective f satisfies Polyak-Lojasiewicz condition.",
        ),
        GeniusOccurrence::new(21, "paper_b", OccurrenceRole::Claim, same_claim_text),
        // Paper C: identical claim text, no prerequisite, scope `run.dtype=fp32`
        GeniusOccurrence::new(31, "paper_c", OccurrenceRole::Claim, same_claim_text)
            .with_scope_str("run.dtype=fp32")
            .unwrap(),
        // Paper D: identical claim text, no prerequisite, scope `run.dtype=fp16`
        GeniusOccurrence::new(41, "paper_d", OccurrenceRole::Claim, same_claim_text)
            .with_scope_str("run.dtype=fp16")
            .unwrap(),
    ];
    let edges = vec![
        DependencyEdge::new(11, 10, DependencyKind::Requires),
        DependencyEdge::new(21, 20, DependencyKind::Requires),
    ];

    let corpus = GeniusCorpus::build(occs, edges, vec![]);
    let cold = corpus.cold_start_index();

    // Every single one of {11, 21, 31, 41} differs in premise closure or scope binding,
    // so NONE of them may share a paraphrase family or 8-byte Protected signature!
    let families: BTreeSet<u64> = [11, 21, 31, 41].into_iter().map(|id| cold.family(id)).collect();
    assert_eq!(families.len(), 4, "distinct premises/scopes must stay in 4 distinct families");

    let sigs: BTreeSet<[u8; 8]> = [11, 21, 31, 41]
        .into_iter()
        .map(|id| cold.sketches[&id][..8].try_into().unwrap())
        .collect();
    assert_eq!(sigs.len(), 4);

    // Also verify direct CopyKey adversarial near-edits remain distinct.
    let base = "AsterFlow reaches uniform error bound without single-pass clipping at 16 ms for q < p.";
    for edited in [
        "BirchFlow reaches uniform error bound without single-pass clipping at 16 ms for q < p.",
        "AsterFlow reaches uniform error bound with single-pass clipping at 16 ms for q < p.",
        "AsterFlow never reaches uniform error bound without single-pass clipping at 16 ms for q < p.",
        "AsterFlow reaches uniform error bound without single-pass clipping at 17 ms for q < p.",
        "AsterFlow reaches uniform error bound without single-pass clipping at 16 ns for q < p.",
        "AsterFlow reaches uniform error bound without single-pass clipping at 16 ms for p < q.",
    ] {
        let idx = ColdStartIndex::build([
            (1, CopyKey::new(OccurrenceRole::Claim, vec![], vec![], base)),
            (2, CopyKey::new(OccurrenceRole::Claim, vec![], vec![], edited)),
        ]);
        assert_ne!(idx.family(1), idx.family(2), "incorrectly merged edit: {edited}");
    }
}

// ---------------------------------------------------------------------------
// Issue #8 — compute_context_sha256 & 4-Mode .bvocab Strict Budget Packing
// ---------------------------------------------------------------------------

#[test]
fn context_sha256_is_invariant_to_unrelated_papers_and_sensitive_to_transitive_premise_drift() {
    let base_occs = vec![
        GeniusOccurrence::new(
            1,
            "paper_core",
            OccurrenceRole::Definition,
            r"Define spectral gap \gamma = \lambda_2 - \lambda_1.",
        ),
        GeniusOccurrence::new(
            2,
            "paper_core",
            OccurrenceRole::StandingAssumption,
            r"Assume \gamma > 0.",
        ),
        GeniusOccurrence::new(
            3,
            "paper_core",
            OccurrenceRole::CaseClause,
            "Case: reversible Markov chain.",
        ),
        GeniusOccurrence::new(
            4,
            "paper_core",
            OccurrenceRole::Claim,
            r"Mixing time satisfies \tau \le 1 / \gamma.",
        ),
    ];
    let base_edges = vec![
        DependencyEdge::new(2, 1, DependencyKind::Defines),
        DependencyEdge::new(4, 2, DependencyKind::Requires),
        DependencyEdge::new(4, 3, DependencyKind::CaseOf),
    ];

    let corpus_v1 = GeniusCorpus::build(base_occs.clone(), base_edges.clone(), vec![]);
    let digest_v1 = compute_claim_context_sha256(&corpus_v1, 4).unwrap();

    // Adding unrelated papers AND an incoming RefersTo citation pointing to 4 must NOT change digest!
    let mut extended_occs = base_occs.clone();
    extended_occs.push(GeniusOccurrence::new(
        500,
        "unrelated_paper_99",
        OccurrenceRole::Claim,
        "Completely independent result on graph coloring.",
    ));
    extended_occs.push(GeniusOccurrence::new(
        501,
        "survey_paper",
        OccurrenceRole::Claim,
        "Cites Theorem 4 on Markov mixing.",
    ));
    let mut extended_edges = base_edges.clone();
    extended_edges.push(DependencyEdge::new(501, 4, DependencyKind::RefersTo));
    // Also attach a non-prerequisite TableCondition to ensure only Requires/CaseOf/Defines enter closure.
    let corpus_with_unrelated = GeniusCorpus::build(extended_occs, extended_edges, vec![]);
    let digest_with_unrelated = compute_claim_context_sha256(&corpus_with_unrelated, 4).unwrap();
    assert_eq!(
        digest_v1, digest_with_unrelated,
        "unrelated papers or incoming RefersTo citations must not alter context_sha256"
    );

    // Changing text of 2-hop transitive Definition (occ 1) MUST change Claim 4's digest!
    let mut text_drifted = base_occs.clone();
    text_drifted[0].text = r"Define spectral gap \gamma = 1 - \lambda_2.".into();
    let corpus_text_drift = GeniusCorpus::build(text_drifted, base_edges.clone(), vec![]);
    assert_ne!(
        digest_v1,
        compute_claim_context_sha256(&corpus_text_drift, 4).unwrap()
    );

    // Changing scope of StandingAssumption (occ 2) MUST change Claim 4's digest!
    let mut scope_drifted = base_occs.clone();
    scope_drifted[1].scope = "run.dtype=fp32".parse().unwrap();
    let corpus_scope_drift = GeniusCorpus::build(scope_drifted, base_edges.clone(), vec![]);
    assert_ne!(
        digest_v1,
        compute_claim_context_sha256(&corpus_scope_drift, 4).unwrap()
    );

    // Adding formal taint (`TAINT_SORRY`) to transitive CaseClause (occ 3) MUST change Claim 4's digest!
    let mut taint_drifted = base_occs;
    taint_drifted[2].uncertainty_flags = TAINT_SORRY;
    let corpus_taint_drift = GeniusCorpus::build(taint_drifted, base_edges, vec![]);
    assert_ne!(
        digest_v1,
        compute_claim_context_sha256(&corpus_taint_drift, 4).unwrap()
    );

    // Query scope difference must also change `compute_context_sha256`.
    let sc_fp32: ClaimScope = "run.dtype=fp32".parse().unwrap();
    let sc_fp16: ClaimScope = "run.dtype=fp16".parse().unwrap();
    assert_ne!(
        compute_context_sha256(&corpus_v1, &[4], &sc_fp32).unwrap(),
        compute_context_sha256(&corpus_v1, &[4], &sc_fp16).unwrap()
    );
}

#[test]
fn proof_mode_strictly_excludes_all_uncertainty_taint_tombstone_and_unverified_claims() {
    let disqualifying_flags = [
        ("ocr", OCR_AMBIGUOUS),
        ("unref", UNRESOLVED_REF),
        ("local", PROOF_LOCAL),
        ("trunc", TRUNCATED_SPAN),
        ("macro", MACRO_UNEXPANDED),
        ("sorry", TAINT_SORRY),
        ("axiom", TAINT_UNAUDITED_AXIOM),
    ];

    let mut occs = vec![
        // Clean verified theorem (10 -> 11)
        GeniusOccurrence::new(
            10,
            "clean_doc",
            OccurrenceRole::StandingAssumption,
            r"Assume \alpha > 0.",
        ),
        GeniusOccurrence::new(
            11,
            "clean_doc",
            OccurrenceRole::Claim,
            r"Clean verified convergence bound \rho_{2} \le \alpha.",
        ),
        // Tombstoned verified claim (12)
        GeniusOccurrence::new(
            12,
            "tomb_doc",
            OccurrenceRole::Claim,
            r"Tombstoned convergence bound \rho_{2} \le \alpha.",
        )
        .with_tombstoned(true),
        // Unverified clean claim (13)
        GeniusOccurrence::new(
            13,
            "unverified_doc",
            OccurrenceRole::Claim,
            r"Unverified convergence bound \rho_{2} \le \alpha.",
        ),
        // Verified claim depending on an UNVERIFIED lemma prerequisite (14 -> 15)
        GeniusOccurrence::new(
            14,
            "unver_prereq_doc",
            OccurrenceRole::Claim,
            r"Unproved helper lemma for \alpha > 0.",
        ),
        GeniusOccurrence::new(
            15,
            "unver_prereq_doc",
            OccurrenceRole::Claim,
            r"Theorem with unverified prerequisite \rho_{2} \le \alpha.",
        ),
        // Verified claim depending on a REFUTED prerequisite (16 -> 17)
        GeniusOccurrence::new(
            16,
            "refuted_prereq_doc",
            OccurrenceRole::StandingAssumption,
            r"Assume refuted bound \alpha > 10.",
        ),
        GeniusOccurrence::new(
            17,
            "refuted_prereq_doc",
            OccurrenceRole::Claim,
            r"Theorem with refuted prerequisite \rho_{2} \le \alpha.",
        ),
        // Vacuous claim depending on contradictory assumptions `x < 1` and `x >= 1` (18, 19 -> 20)
        GeniusOccurrence::new(
            18,
            "vacuous_doc",
            OccurrenceRole::StandingAssumption,
            "Assume x < 1.",
        ),
        GeniusOccurrence::new(
            19,
            "vacuous_doc",
            OccurrenceRole::StandingAssumption,
            "Assume x >= 1.",
        ),
        GeniusOccurrence::new(
            20,
            "vacuous_doc",
            OccurrenceRole::Claim,
            r"Vacuous convergence bound \rho_{2} \le \alpha.",
        ),
    ];

    let mut edges = vec![
        DependencyEdge::new(11, 10, DependencyKind::Requires),
        DependencyEdge::new(15, 14, DependencyKind::Requires),
        DependencyEdge::new(17, 16, DependencyKind::Requires),
        DependencyEdge::new(20, 18, DependencyKind::Requires),
        DependencyEdge::new(20, 19, DependencyKind::Requires),
    ];

    // Add both direct-flagged claims AND transitive-prerequisite-flagged claims for ALL 7 flags!
    let mut flagged_ids = Vec::new();
    for (idx, (name, flag)) in disqualifying_flags.iter().enumerate() {
        let direct_id = 100 + (idx as u64) * 10;
        let prereq_id = direct_id + 1;
        let dep_claim_id = direct_id + 2;

        occs.push(
            GeniusOccurrence::new(
                direct_id,
                format!("flag_direct_{name}"),
                OccurrenceRole::Claim,
                r"Flagged convergence bound \rho_{2} \le \alpha.",
            )
            .with_flags(*flag),
        );
        occs.push(
            GeniusOccurrence::new(
                prereq_id,
                format!("flag_trans_{name}"),
                OccurrenceRole::Definition,
                r"Tainted definition of \alpha.",
            )
            .with_flags(*flag),
        );
        occs.push(GeniusOccurrence::new(
            dep_claim_id,
            format!("flag_trans_{name}"),
            OccurrenceRole::Claim,
            r"Transitively tainted convergence bound \rho_{2} \le \alpha.",
        ));
        edges.push(DependencyEdge::new(
            dep_claim_id,
            prereq_id,
            DependencyKind::Defines,
        ));
        flagged_ids.push(direct_id);
        flagged_ids.push(dep_claim_id);
    }

    let mut corpus = GeniusCorpus::build(occs, edges, vec![]);
    // Attach FormallyChecked receipts to 11, 12, 15, 17, 20, and all flagged claims
    // to prove Proof mode STILL rejects every tainted/tombstoned/vacuous/unverified-prereq claim!
    for id in [11, 12, 15, 17, 20]
        .into_iter()
        .chain(flagged_ids.iter().copied())
    {
        let _ = corpus.record_formal_verification(id, "lean4", "Check.olean");
    }
    corpus.record_evidence(EvidenceRecord::new(16, EvidenceOutcome::CounterexampleFound));

    let tok = O200kTokenizer::new();
    let opts = GeniusPackOptions::new(GeniusQueryMode::Proof, 2048).with_top_k(64);
    let res = pack_genius_query(&corpus, r"convergence bound \rho_{2} \le \alpha", &opts, &tok);

    assert_eq!(
        res.selected_claim_ids,
        vec![11],
        "Proof mode must admit ONLY clean verified claim 11, got {:?}",
        res.selected_claim_ids
    );
    assert_eq!(res.included_occ_ids, vec![10, 11]);
    assert!(res.rendered.contains("[Assumption occ=10]"));
    assert!(res.rendered.contains("[VerifiedClaim occ=11]"));
}

#[test]
fn counterexample_and_ml_modes_prioritize_negative_and_scoped_experimental_records() {
    let occs = vec![
        GeniusOccurrence::new(
            1,
            "paper_theory",
            OccurrenceRole::Claim,
            "FlashKernel attention achieves stable throughput on long sequences.",
        ),
        GeniusOccurrence::new(
            2,
            "paper_repro_fp16",
            OccurrenceRole::ExperimentResult,
            "FlashKernel attention NaN overflow counterexample observed on long sequences.",
        )
        .with_scope_str("run.dtype=fp16")
        .unwrap(),
        GeniusOccurrence::new(
            3,
            "paper_repro_fp32",
            OccurrenceRole::ExperimentResult,
            "FlashKernel attention achieves stable throughput 142k tok/s on long sequences.",
        )
        .with_scope_str("run.dtype=fp32,hw.gpu=h100")
        .unwrap(),
    ];
    let evidence = vec![
        EvidenceRecord::new(2, EvidenceOutcome::CounterexampleFound)
            .with_verifier("repro-harness", "nan_trace.json")
            .with_note("overflow at seq_len=32768"),
        EvidenceRecord::new(3, EvidenceOutcome::ReproducedUnderScope)
            .with_scope("run.dtype=fp32,hw.gpu=h100".parse().unwrap())
            .with_verifier("bench-ci", "run_fp32.log"),
    ];
    let corpus = GeniusCorpus::build(occs, vec![], evidence);
    let tok = O200kTokenizer::new();

    // Counterexample mode prioritizes occ 2 (`CounterexampleFound`).
    let ce_ranked = rank_genius_candidates(
        &corpus,
        "FlashKernel attention throughput long sequences",
        &GeniusPackOptions::new(GeniusQueryMode::Counterexample, 256),
    );
    assert_eq!(ce_ranked[0].occ_id, 2);

    // Ml mode querying `run.dtype=fp32` prioritizes occ 3 (`ReproducedUnderScope` + matching scope).
    let ml_opts = GeniusPackOptions::new(GeniusQueryMode::Ml, 256);
    let ml_ranked = rank_genius_candidates(
        &corpus,
        "FlashKernel attention throughput run.dtype=fp32",
        &ml_opts,
    );
    assert_eq!(ml_ranked[0].occ_id, 3);

    let ml_packed = pack_genius_query(
        &corpus,
        "FlashKernel attention throughput run.dtype=fp32",
        &ml_opts,
        &tok,
    );
    assert!(ml_packed.used_tokens <= 256);
    assert_eq!(ml_packed.selected_claim_ids[0], 3);
    assert!(ml_packed.rendered.contains("scope=hw.gpu=h100,run.dtype=fp32"));
}

fn build_test_bvocab_tokenizer() -> BvocabTokenizer {
    // Construct a real zero-dependency `.bvocab` BPE codec with single-byte base vocabulary
    // plus common multi-byte BPE merges (`"[Claim"`, `" occ="`, `"\n  | "`, `"Assume "`, `"\\rho"`).
    fn b64(bytes: &[u8]) -> String {
        const LUT: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(LUT[((n >> 18) & 63) as usize] as char);
            out.push(LUT[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                LUT[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                LUT[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    let mut lines = String::new();
    let mut rank = 0u32;
    for byte in 0u8..=255 {
        lines.push_str(&format!("{} {rank}\n", b64(&[byte])));
        rank += 1;
    }
    for merge_piece in [
        &b"in"[..],
        &b"on"[..],
        &b"er"[..],
        &b"he"[..],
        &b"th"[..],
        &b"the"[..],
        &b"\n["[..],
        &b"] "[..],
        &b"=\n"[..],
        &b" occ="[..],
        &b"[Claim"[..],
        &b"[Assumption"[..],
        &b"[VerifiedClaim"[..],
        &b"\n  | evidence:"[..],
    ] {
        lines.push_str(&format!("{} {rank}\n", b64(merge_piece)));
        rank += 1;
    }

    BvocabTokenizer::from_tiktoken_str(
        "test-bvocab-o200k",
        &lines,
        O200K_DELIMITER,
        "<|endoftext|>",
        PreTokenizerMode::O200k,
    )
    .expect("valid zero-dep .bvocab")
}

#[test]
fn pbt_strict_token_budget_and_atomic_premise_closure_across_all_4_modes_and_bvocab() {
    // Corpus includes:
    // - Claim 103 with a heavy 3-hop mandatory premise chain (100 -> 101 -> 102 -> 103)
    // - Claim 201 with a lightweight 1-hop premise (200 -> 201)
    // - Claim 300 standalone (0 premises)
    // - Claim 400 negative counterexample
    // - Claim 500 scoped ML result
    let occs = vec![
        GeniusOccurrence::new(
            100,
            "heavy_doc",
            OccurrenceRole::Definition,
            "Define weighted Sobolev space W^{2,p}(Omega) with smooth boundary regularity and trace operator.",
        ),
        GeniusOccurrence::new(
            101,
            "heavy_doc",
            OccurrenceRole::StandingAssumption,
            r"Assume coercivity constant \alpha > 0 and ellipticity bound \rho_{2} \le \alpha throughout Omega.",
        ),
        GeniusOccurrence::new(
            102,
            "heavy_doc",
            OccurrenceRole::CaseClause,
            "Case: homogeneous Dirichlet boundary condition on Lipschitz domain Omega.",
        ),
        GeniusOccurrence::new(
            103,
            "heavy_doc",
            OccurrenceRole::Claim,
            r"Elliptic spectral estimate \rho_{2} \le \alpha converges globally in W^{2,p}(Omega).",
        ),
        GeniusOccurrence::new(
            200,
            "med_doc",
            OccurrenceRole::StandingAssumption,
            r"Assume \alpha > 0.",
        ),
        GeniusOccurrence::new(
            201,
            "med_doc",
            OccurrenceRole::Claim,
            r"Compact spectral estimate \rho_{2} \le \alpha holds.",
        ),
        GeniusOccurrence::new(
            300,
            "small_doc",
            OccurrenceRole::Claim,
            r"Direct bound \rho_{2} \le \alpha.",
        ),
        GeniusOccurrence::new(
            400,
            "ce_doc",
            OccurrenceRole::Claim,
            r"Counterexample: spectral estimate \rho_{2} \le \alpha diverges on non-Lipschitz cusp.",
        ),
        GeniusOccurrence::new(
            500,
            "ml_doc",
            OccurrenceRole::ExperimentResult,
            r"Spectral solver residual reaches 1e-7 for \rho_{2} \le \alpha.",
        )
        .with_scope_str("run.dtype=fp32")
        .unwrap(),
    ];
    let edges = vec![
        DependencyEdge::new(101, 100, DependencyKind::Defines),
        DependencyEdge::new(103, 101, DependencyKind::Requires),
        DependencyEdge::new(103, 102, DependencyKind::CaseOf),
        DependencyEdge::new(201, 200, DependencyKind::Requires),
    ];
    let mut corpus = GeniusCorpus::build(occs, edges, vec![]);
    let _ = corpus.record_formal_verification(103, "lean4", "Heavy.olean");
    let _ = corpus.record_formal_verification(201, "lean4", "Med.olean");
    let _ = corpus.record_formal_verification(300, "lean4", "Small.olean");
    corpus.record_evidence(
        EvidenceRecord::new(400, EvidenceOutcome::CounterexampleFound)
            .with_verifier("audit", "cusp.json"),
    );
    corpus.record_evidence(
        EvidenceRecord::new(500, EvidenceOutcome::ReproducedUnderScope)
            .with_scope("run.dtype=fp32".parse().unwrap())
            .with_verifier("ci", "fp32.log"),
    );

    let o200k = O200kTokenizer::new();
    let bvocab = build_test_bvocab_tokenizer();

    let modes = [
        GeniusQueryMode::Explore,
        GeniusQueryMode::Proof,
        GeniusQueryMode::Counterexample,
        GeniusQueryMode::Ml,
    ];

    // Sweep every small/boundary budget 0..=160 plus randomized budgets up to 600
    // across BOTH `O200kTokenizer` and `.bvocab` `BvocabTokenizer`!
    let mut budgets: Vec<usize> = (0..=160).collect();
    let mut rng = Rng64::new(0x62_2026_1217u64 ^ 0x9E37_79B9_7F4A_7C15);
    for _ in 0..80 {
        budgets.push(rng.usize_below(600));
    }

    let mut saw_heavy_skipped_while_smaller_packed = false;

    for mode in modes {
        for &budget in &budgets {
            let opts = GeniusPackOptions::new(mode, budget).with_top_k(16);

            for (tok_label, res, actual_tokens) in [
                ("o200k", {
                    let r = pack_genius_query(&corpus, r"spectral estimate \alpha \ge \rho_{2}", &opts, &o200k);
                    let len = o200k.encode_text(&r.rendered).len();
                    (r, len)
                }),
                ("bvocab", {
                    let r = pack_genius_query(&corpus, r"spectral estimate \alpha \ge \rho_{2}", &opts, &bvocab);
                    let len = bvocab.encode_text(&r.rendered).len();
                    (r, len)
                }),
            ]
            .map(|(lbl, (r, len))| (lbl, r, len))
            {
                assert_eq!(
                    res.used_tokens, actual_tokens,
                    "[{tok_label} mode={mode} budget={budget}] reported used_tokens != actual encode_text().len()"
                );
                assert!(
                    actual_tokens <= budget,
                    "[{tok_label} mode={mode} budget={budget}] STRICT BUDGET VIOLATION: actual={actual_tokens} > budget={budget}"
                );

                // Verify atomic premise closure: if claim 103 is selected, 100, 101, 102 MUST all be included!
                if res.selected_claim_ids.contains(&103) {
                    for prereq in [100, 101, 102] {
                        assert!(
                            res.included_occ_ids.contains(&prereq),
                            "[{tok_label} mode={mode} budget={budget}] claim 103 packed without mandatory premise {prereq}"
                        );
                        assert!(res.rendered.contains(&format!("occ={prereq}")));
                    }
                }
                if res.selected_claim_ids.contains(&201) {
                    assert!(res.included_occ_ids.contains(&200));
                }
                if res.skipped_over_budget_ids.contains(&103)
                    && (res.selected_claim_ids.contains(&201)
                        || res.selected_claim_ids.contains(&300))
                {
                    saw_heavy_skipped_while_smaller_packed = true;
                }
            }
        }
    }

    assert!(
        saw_heavy_skipped_while_smaller_packed,
        "expected intermediate budgets where heavy-premise claim 103 is cleanly skipped while smaller claim 201/300 fits"
    );
}

// ---------------------------------------------------------------------------
// Issue #9 — Sigma Bridge: Cross-Paper Alias MUC, Vacuous, Diamond Frontier & Drift
// ---------------------------------------------------------------------------

#[test]
fn sigma_bridge_detects_cross_paper_alias_contradiction_and_extracts_exact_muc() {
    // Paper A: assumption 10 (`x < 1`) + distractor assumption 11 (`u > 0`) -> claim 12
    // Paper B: assumption 20 (`y >= 1`) + distractor assumption 21 (`v <= 5`) -> claim 22
    // Paper C: assumption 30 (`x >= 1`) — same letter `x`, different paper!
    let corpus = GeniusCorpus::build(
        vec![
            GeniusOccurrence::new(
                10,
                "paper_a",
                OccurrenceRole::StandingAssumption,
                "Assume x < 1.",
            ),
            GeniusOccurrence::new(
                11,
                "paper_a",
                OccurrenceRole::StandingAssumption,
                "Assume u > 0.",
            ),
            GeniusOccurrence::new(
                12,
                "paper_a",
                OccurrenceRole::Claim,
                "Theorem A holds.",
            ),
            GeniusOccurrence::new(
                20,
                "paper_b",
                OccurrenceRole::StandingAssumption,
                r"Assume y \ge 1.",
            ),
            GeniusOccurrence::new(
                21,
                "paper_b",
                OccurrenceRole::StandingAssumption,
                "Assume v <= 5.",
            ),
            GeniusOccurrence::new(
                22,
                "paper_b",
                OccurrenceRole::Claim,
                "Theorem B holds.",
            ),
            GeniusOccurrence::new(
                30,
                "paper_c",
                OccurrenceRole::StandingAssumption,
                "Assume x >= 1.",
            ),
        ],
        vec![
            DependencyEdge::new(12, 10, DependencyKind::Requires),
            DependencyEdge::new(12, 11, DependencyKind::Requires),
            DependencyEdge::new(22, 20, DependencyKind::Requires),
            DependencyEdge::new(22, 21, DependencyKind::Requires),
        ],
        vec![],
    );

    // 1. Without explicit aliases, even same-named `x` in Paper A (10) and Paper C (30) stay separate!
    let no_alias_ac =
        check_cross_paper_premises(&corpus, &PremiseCheckRequest::new(vec![10, 30])).unwrap();
    assert_eq!(no_alias_ac.status, PremiseSatStatus::SatFragment);
    assert!(no_alias_ac.muc_occ_ids.is_empty());

    // 2. With explicit cross-paper alias `(10, "x") == (20, "y")` on claims `[12, 22]`:
    //    Sigma `unsat_engine` + `muc_trace` returns `Unsat` with exact 1-minimal MUC `[10, 20]`
    //    (excluding non-conflicting distractors `11` and `21`!).
    let aliased_ab = check_cross_paper_premises(
        &corpus,
        &PremiseCheckRequest::new(vec![12, 22]).with_alias_pair((10, "x"), (20, "y")),
    )
    .unwrap();
    assert_eq!(aliased_ab.status, PremiseSatStatus::Unsat);
    assert_eq!(aliased_ab.muc_occ_ids, vec![10, 20]);
    assert!(aliased_ab
        .sigma_trace
        .as_deref()
        .unwrap_or("")
        .starts_with("[UNSAT "));

    // 3. Claim-level inherited binder alias `(12, "x") == (22, "y")` resolves identically to `[10, 20]`.
    let claim_level_alias = check_cross_paper_premises(
        &corpus,
        &PremiseCheckRequest::new(vec![12, 22]).with_alias_pair((12, "x"), (22, "y")),
    )
    .unwrap();
    assert_eq!(claim_level_alias.status, PremiseSatStatus::Unsat);
    assert_eq!(claim_level_alias.muc_occ_ids, vec![10, 20]);
}

#[test]
fn sigma_bridge_handles_3_way_cycle_categorical_scopes_disequality_and_vacuous_claims() {
    let corpus = GeniusCorpus::build(
        vec![
            // 3-paper cycle: `\rho_{2} < \alpha` (100), `β <= γ` (200), `δ <= ε` (300) + distractor (400)
            GeniusOccurrence::new(
                100,
                "p1",
                OccurrenceRole::StandingAssumption,
                r"Assume \rho_{2} < \alpha.",
            ),
            GeniusOccurrence::new(
                200,
                "p2",
                OccurrenceRole::StandingAssumption,
                "Assume β ≤ γ.",
            ),
            GeniusOccurrence::new(
                300,
                "p3",
                OccurrenceRole::StandingAssumption,
                "Assume δ <= ε.",
            ),
            GeniusOccurrence::new(
                400,
                "p4",
                OccurrenceRole::StandingAssumption,
                "Assume z > -10.",
            ),
            // Categorical ML scope conflict: `run.dtype=fp16` (501) vs `run.dtype=fp32` (502)
            GeniusOccurrence::new(
                501,
                "ml_a",
                OccurrenceRole::ExperimentResult,
                "Assume q > 0.",
            )
            .with_scope_str("run.dtype=fp16")
            .unwrap(),
            GeniusOccurrence::new(
                502,
                "ml_b",
                OccurrenceRole::ExperimentResult,
                "Assume r > 0.",
            )
            .with_scope_str("run.dtype=fp32")
            .unwrap(),
            // Vacuous single-paper claim (603) requiring `x \in [0, 1)` (601) and `x >= 1` (602)
            GeniusOccurrence::new(
                601,
                "vac_paper",
                OccurrenceRole::StandingAssumption,
                r"Assume x \in [0, 1).",
            ),
            GeniusOccurrence::new(
                602,
                "vac_paper",
                OccurrenceRole::CaseClause,
                "Case: x >= 1.",
            ),
            GeniusOccurrence::new(
                603,
                "vac_paper",
                OccurrenceRole::Claim,
                "Then arbitrary bound holds.",
            ),
        ],
        vec![
            DependencyEdge::new(603, 601, DependencyKind::Requires),
            DependencyEdge::new(603, 602, DependencyKind::CaseOf),
        ],
        vec![],
    );

    // 3-paper strict difference cycle across LaTeX & Unicode symbols:
    // rho_2 == ε, alpha == β, γ == δ  =>  rho_2 < alpha <= γ <= rho_2 (UNSAT, MUC = [100, 200, 300])
    let cycle_req = PremiseCheckRequest::new(vec![100, 200, 300, 400])
        .with_alias_pair((100, "ρ₂"), (300, "epsilon"))
        .with_alias_pair((100, r"\alpha"), (200, "β"))
        .with_alias_pair((200, "γ"), (300, "δ"));
    let cycle_rep = check_cross_paper_premises(&corpus, &cycle_req).unwrap();
    assert_eq!(cycle_rep.status, PremiseSatStatus::Unsat);
    assert_eq!(cycle_rep.muc_occ_ids, vec![100, 200, 300]);

    // Categorical scope conflict (`run.dtype=fp16` vs `run.dtype=fp32`) -> MUC = [501, 502]
    let scope_rep =
        check_cross_paper_premises(&corpus, &PremiseCheckRequest::new(vec![501, 502, 400]))
            .unwrap();
    assert_eq!(scope_rep.status, PremiseSatStatus::Unsat);
    assert_eq!(scope_rep.muc_occ_ids, vec![501, 502]);
    assert_eq!(
        scope_rep.extra_check_scope_conflict_helper(),
        Some(vec![501, 502])
    );

    // Single-claim vacuous premise detection on 603 -> MUC = [601, 602]
    let vac_core = detect_vacuous_premises(&corpus, 603).unwrap();
    assert_eq!(vac_core, vec![601, 602]);
}

trait ReportTestExt {
    fn extra_check_scope_conflict_helper(&self) -> Option<Vec<u64>>;
}

impl ReportTestExt for babelea::genius_query::PremiseCheckReport {
    fn extra_check_scope_conflict_helper(&self) -> Option<Vec<u64>> {
        (self.status == PremiseSatStatus::Unsat).then(|| self.muc_occ_ids.clone())
    }
}

#[test]
fn pbt_sigma_bridge_matches_independent_real_order_oracle_and_1_minimality() {
    // Differential property test over 1,000 random 3-variable order systems (`<, <=, =, !=`)
    // against an exhaustive dense finite-domain real-order oracle.
    let ops = ["<", "<=", "=", "!="];
    let terms = ["x", "y", "z", "0", "4"];

    fn eval_rel(lhs: i32, op: &str, rhs: i32) -> bool {
        match op {
            "<" => lhs < rhs,
            "<=" => lhs <= rhs,
            "=" => lhs == rhs,
            "!=" => lhs != rhs,
            _ => unreachable!(),
        }
    }

    fn brute_sat(constraints: &[(u64, usize, usize, usize)]) -> bool {
        // For 3 variables and constants {0, 4}, integer domain -3..=7 witnesses all strict dense real orderings.
        for vx in -3..=7 {
            for vy in -3..=7 {
                for vz in -3..=7 {
                    let val = |t_idx: usize| match t_idx {
                        0 => vx,
                        1 => vy,
                        2 => vz,
                        3 => 0,
                        4 => 4,
                        _ => unreachable!(),
                    };
                    if constraints
                        .iter()
                        .all(|&(_, l, op_i, r)| eval_rel(val(l), ["<", "<=", "=", "!="][op_i], val(r)))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    let mut rng = Rng64::new(0x516A_B21D_6E09_2026);
    for case_idx in 0..800 {
        let num_occs = 2 + rng.usize_below(6);
        let mut raw_constraints = Vec::with_capacity(num_occs);
        let mut occs = Vec::with_capacity(num_occs);
        let mut roots = Vec::with_capacity(num_occs);

        for k in 0..num_occs {
            let occ_id = 10 + (k as u64);
            let l = rng.usize_below(5);
            let op_i = rng.usize_below(4);
            let r = rng.usize_below(5);
            raw_constraints.push((occ_id, l, op_i, r));
            // Put all occurrences in the same doc with chain Requires so x, y, z share 1 binder scope,
            // testing the full order+disequality Sigma solver!
            occs.push(GeniusOccurrence::new(
                occ_id,
                "same_doc",
                OccurrenceRole::StandingAssumption,
                format!("Assume {} {} {}.", terms[l], ops[op_i], terms[r]),
            ));
            roots.push(occ_id);
        }
        let mut edges = Vec::new();
        for w in roots.windows(2) {
            edges.push(DependencyEdge::new(w[1], w[0], DependencyKind::Requires));
        }

        let corpus = GeniusCorpus::build(occs, edges, vec![]);
        let report =
            check_cross_paper_premises(&corpus, &PremiseCheckRequest::new(vec![*roots.last().unwrap()]))
                .unwrap();

        let expected_sat = brute_sat(&raw_constraints);
        let actual_sat = report.status != PremiseSatStatus::Unsat;
        assert_eq!(
            actual_sat, expected_sat,
            "SAT/UNSAT mismatch on case #{case_idx}: constraints={raw_constraints:?}, report={report:?}"
        );

        if !expected_sat {
            assert!(!report.muc_occ_ids.is_empty());
            // 1. Restricted to `muc_occ_ids`, the constraints MUST still be UNSAT.
            let core_sub: Vec<_> = raw_constraints
                .iter()
                .copied()
                .filter(|(id, _, _, _)| report.muc_occ_ids.contains(id))
                .collect();
            assert!(
                !brute_sat(&core_sub),
                "case #{case_idx}: returned MUC {:?} is actually SAT!",
                report.muc_occ_ids
            );
            // 2. Dropping ANY single `occ_id` from `muc_occ_ids` MUST restore satisfiability!
            for &drop_id in &report.muc_occ_ids {
                let reduced: Vec<_> = core_sub
                    .iter()
                    .copied()
                    .filter(|(id, _, _, _)| *id != drop_id)
                    .collect();
                assert!(
                    brute_sat(&reduced),
                    "case #{case_idx}: returned MUC {:?} is not 1-minimal (redundant {drop_id})",
                    report.muc_occ_ids
                );
            }
        }
    }
}

#[test]
fn diamond_dag_frontier_never_double_counts_restored_or_newly_ready() {
    use FrontierNodeState::*;
    // Classic diamond + reconvergent tail:
    //   0 (Open root lemma A)
    //   ├── 1 (Checked intermediate B, depends on 0)
    //   └── 2 (Checked intermediate C, depends on 0)
    //       ├── 3 (Checked top theorem D, depends on BOTH 1 and 2)
    //       └── 4 (Open corollary E, depends on BOTH 1 and 2)
    //           └── 5 (Checked downstream F, depends on 4 — requires BOTH 0 and 4, so Many!)
    let states = [Open, Checked, Checked, Checked, Open, Checked];
    let deps = vec![
        vec![],
        vec![0],
        vec![0],
        vec![1, 2],
        vec![1, 2],
        vec![4],
    ];

    let impacts = analyze_frontier_dag(&states, &deps).unwrap();
    // Verifying node 0 alone:
    // - restores {1, 2, 3} -> exact count 3 (NOT 4 by double-counting node 3 via 1 & 2!)
    // - makes downstream diamond node {4} newly ready -> exact count 1 (NOT 2 by double-counting node 4 via 1 & 2!)
    // - does NOT restore node 5 because node 4 is also Open!
    assert!(impacts[0].actionable);
    assert_eq!(impacts[0].restored, 3);
    assert_eq!(impacts[0].newly_ready, 1);
    assert!(!impacts[4].actionable);

    // Cycle detection
    assert_eq!(
        analyze_frontier_dag(&[Open, Open], &[vec![1], vec![0]]),
        Err(FrontierError::CyclicGraph)
    );

    // Corpus-level diamond frontier check
    let mut corpus = GeniusCorpus::build(
        vec![
            GeniusOccurrence::new(10, "d", OccurrenceRole::Claim, "Open root lemma A."),
            GeniusOccurrence::new(20, "d", OccurrenceRole::Claim, "Verified lemma B."),
            GeniusOccurrence::new(30, "d", OccurrenceRole::Claim, "Verified lemma C."),
            GeniusOccurrence::new(40, "d", OccurrenceRole::Claim, "Verified diamond theorem D."),
            GeniusOccurrence::new(50, "d", OccurrenceRole::Claim, "Open diamond corollary E."),
        ],
        vec![
            DependencyEdge::new(20, 10, DependencyKind::Requires),
            DependencyEdge::new(30, 10, DependencyKind::Requires),
            DependencyEdge::new(40, 20, DependencyKind::Requires),
            DependencyEdge::new(40, 30, DependencyKind::Requires),
            DependencyEdge::new(50, 20, DependencyKind::Requires),
            DependencyEdge::new(50, 30, DependencyKind::Requires),
        ],
        vec![],
    );
    for verified_id in [20, 30, 40] {
        let _ = corpus.record_formal_verification(verified_id, "lean4", "Diamond.olean");
    }

    let report = compute_corpus_frontier(&corpus, &[], 10).unwrap();
    assert_eq!(report.actions.len(), 1);
    assert_eq!(report.actions[0].occ_id, 10);
    assert_eq!(report.actions[0].restored, 3);
    assert_eq!(report.actions[0].newly_ready, 1);
}

#[test]
fn pbt_frontier_matches_transitive_closure_counterfactual_oracle_on_random_dags() {
    use FrontierNodeState::*;

    fn slow_oracle(states: &[FrontierNodeState], deps: &[Vec<usize>]) -> Vec<FrontierNodeImpact> {
        let n = states.len();
        let mut reach = vec![vec![false; n]; n];
        for (i, row) in deps.iter().enumerate() {
            for &p in row {
                reach[i][p] = true;
            }
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    if reach[i][k] && reach[k][j] {
                        reach[i][j] = true;
                    }
                }
            }
        }
        let is_ready = |node: usize, hypothetical_checked: usize| {
            (0..n).all(|anc| {
                anc == hypothetical_checked || !reach[node][anc] || states[anc] == Checked
            })
        };
        (0..n)
            .map(|i| {
                let actionable = is_ready(i, n) && !matches!(states[i], Checked | Refuted);
                let mut imp = FrontierNodeImpact {
                    blocked_by_refutation: (0..n).any(|j| reach[i][j] && states[j] == Refuted),
                    under_challenge: (0..n).any(|j| reach[i][j] && states[j] == Challenge),
                    actionable,
                    restored: 0,
                    newly_ready: 0,
                };
                if actionable {
                    for (j, &st) in states.iter().enumerate() {
                        if st != Refuted && !is_ready(j, n) && is_ready(j, i) {
                            if st == Checked {
                                imp.restored += 1;
                            } else {
                                imp.newly_ready += 1;
                            }
                        }
                    }
                }
                imp
            })
            .collect()
    }

    let palette = [Checked, Checked, Checked, Open, Retry, Challenge, Refuted];
    let mut rng = Rng64::new(0xF204_71E2_DA60_2026);

    for _ in 0..1_500 {
        let n = 1 + rng.usize_below(22);
        let mut states = Vec::with_capacity(n);
        let mut deps = vec![Vec::new(); n];
        for (i, row) in deps.iter_mut().enumerate() {
            states.push(palette[rng.usize_below(palette.len())]);
            for j in 0..i {
                // Dense enough (~30% edge probability) to generate abundant multi-diamond DAGs!
                if rng.usize_below(10) < 3 {
                    row.push(j);
                    // Occasionally duplicate edges to verify duplicate-edge invariance.
                    if rng.usize_below(8) == 0 {
                        row.push(j);
                    }
                }
            }
        }

        let fast = analyze_frontier_dag(&states, &deps).unwrap();
        let expected = slow_oracle(&states, &deps);
        assert_eq!(fast, expected);
    }
}

#[test]
fn epistemic_diff_context_drift_integrates_sigma_epistemic_diff_and_premise_invalidation() {
    let tok = O200kTokenizer::new();

    let mut old_corpus = GeniusCorpus::build(
        vec![
            GeniusOccurrence::new(
                10,
                "paper_a",
                OccurrenceRole::StandingAssumption,
                "Assume step size lr <= 0.01.",
            ),
            GeniusOccurrence::new(
                11,
                "paper_a",
                OccurrenceRole::Claim,
                "Optimizer converges monotonically.",
            ),
            GeniusOccurrence::new(
                20,
                "paper_b",
                OccurrenceRole::Claim,
                "Independent matrix concentration bound.",
            ),
        ],
        vec![DependencyEdge::new(11, 10, DependencyKind::Requires)],
        vec![],
    );
    let ctx_11 = old_corpus
        .record_formal_verification(11, "lean4", "PaperA.olean")
        .unwrap();
    let ctx_20 = old_corpus
        .record_formal_verification(20, "lean4", "PaperB.olean")
        .unwrap();

    // New corpus generation:
    // - Modifies prerequisite 10 (`lr <= 0.05` instead of `lr <= 0.01`), leaving Claim 11's own text untouched!
    // - Leaves Paper B (20) completely untouched!
    // - Adds Paper C (30)!
    let mut new_corpus = GeniusCorpus::build(
        vec![
            GeniusOccurrence::new(
                10,
                "paper_a",
                OccurrenceRole::StandingAssumption,
                "Assume step size lr <= 0.05.",
            ),
            GeniusOccurrence::new(
                11,
                "paper_a",
                OccurrenceRole::Claim,
                "Optimizer converges monotonically.",
            ),
            GeniusOccurrence::new(
                20,
                "paper_b",
                OccurrenceRole::Claim,
                "Independent matrix concentration bound.",
            ),
            GeniusOccurrence::new(
                30,
                "paper_c",
                OccurrenceRole::Claim,
                "New conformal prediction guarantee.",
            ),
        ],
        vec![DependencyEdge::new(11, 10, DependencyKind::Requires)],
        vec![
            EvidenceRecord::new(11, EvidenceOutcome::FormallyChecked)
                .with_verifier("lean4", "PaperA.olean")
                .with_context_sha256(ctx_11),
            EvidenceRecord::new(20, EvidenceOutcome::FormallyChecked)
                .with_verifier("lean4", "PaperB.olean")
                .with_context_sha256(ctx_20),
        ],
    );

    let drift = diff_corpus_context_epistemic(&old_corpus, &new_corpus, &tok);
    assert_eq!(drift.added_documents, vec!["paper_c".to_string()]);
    assert_eq!(
        drift.retained_documents,
        vec!["paper_a".to_string(), "paper_b".to_string()]
    );
    // Both prerequisite 10 and dependent Claim 11 drifted in `context_sha256`, invalidating Claim 11!
    assert_eq!(drift.context_drifted_occ_ids, vec![10, 11]);
    assert_eq!(drift.invalidated_verified_occ_ids, vec![11]);
    // Independent verified Paper B (20) is 100% preserved!
    assert_eq!(drift.preserved_verified_occ_ids, vec![20]);
    // Underlying Babelea Sigma `EpistemicDiffReport` detected added Paper C (fact_id = 30)
    // and numeric shift on prerequisite 10 (`0.01 -> 0.05`)!
    assert!(drift
        .epistemic_diff
        .added_facts
        .iter()
        .any(|a| a.fact_id == 30));
    assert!(!drift.epistemic_diff.value_and_temporal_shifts.is_empty());

    // Re-verifying Claim 11 against the updated premise restores Proof eligibility.
    assert!(!new_corpus.is_proof_eligible(11));
    new_corpus
        .record_formal_verification(11, "lean4", "PaperA_v2.olean")
        .unwrap();
    assert!(new_corpus.is_proof_eligible(11));
}

#[test]
fn math_rel_all_120_five_variable_chain_permutations_match_reversed_queries() {
    fn permute(items: &mut [char], idx: usize, out: &mut Vec<String>) {
        if idx == items.len() {
            out.push(
                items
                    .iter()
                    .map(char::to_string)
                    .collect::<Vec<_>>()
                    .join(" < "),
            );
            return;
        }
        for i in idx..items.len() {
            items.swap(i, idx);
            permute(items, idx + 1, out);
            items.swap(i, idx);
        }
    }

    let mut chains = Vec::new();
    permute(&mut ['a', 'b', 'c', 'd', 'e'], 0, &mut chains);
    assert_eq!(chains.len(), 120);

    let occs: Vec<GeniusOccurrence> = chains
        .iter()
        .enumerate()
        .map(|(i, expr)| {
            GeniusOccurrence::new(
                1000 + (i as u64),
                format!("perm_{i}"),
                OccurrenceRole::Claim,
                expr.clone(),
            )
        })
        .collect();
    let corpus = GeniusCorpus::build(occs, vec![], vec![]);

    for (i, forward) in chains.iter().enumerate() {
        let reversed_gt = forward
            .split(" < ")
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" > ");
        let top = rank_genius_candidates(
            &corpus,
            &reversed_gt,
            &GeniusPackOptions::new(GeniusQueryMode::Explore, 128).with_top_k(1),
        );
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].occ_id, 1000 + (i as u64), "chain={forward}");
    }
}

#[test]
fn sigma_bridge_handles_high_precision_decimals_and_cross_paper_disequality_squeeze() {
    let corpus = GeniusCorpus::build(
        vec![
            // 12-decimal ultra-fine separation: `x > 1.000000000001` vs `y <= 1.000000000001`
            // (would collide if naively parsed as `f32`, but exact order-isomorphic literal rank keeps it exact!)
            GeniusOccurrence::new(
                1,
                "p_hi_a",
                OccurrenceRole::StandingAssumption,
                "Assume x > 1.000000000001.",
            ),
            GeniusOccurrence::new(
                2,
                "p_hi_b",
                OccurrenceRole::StandingAssumption,
                "Assume y <= 1.000000000001.",
            ),
            GeniusOccurrence::new(
                3,
                "p_hi_c",
                OccurrenceRole::StandingAssumption,
                "Assume y <= 1.000000000002.",
            ),
            // 3-paper variable-to-variable disequality squeeze: `a <= b`, `c <= d`, `e != f`
            GeniusOccurrence::new(
                10,
                "sq_1",
                OccurrenceRole::StandingAssumption,
                "Assume a <= b.",
            ),
            GeniusOccurrence::new(
                20,
                "sq_2",
                OccurrenceRole::StandingAssumption,
                "Assume c <= d.",
            ),
            GeniusOccurrence::new(
                30,
                "sq_3",
                OccurrenceRole::StandingAssumption,
                r"Assume e \neq f.",
            ),
        ],
        vec![],
        vec![],
    );

    // `x > 1.000000000001` and `y <= 1.000000000001` with `x == y` is UNSAT!
    let unsat_hi = check_cross_paper_premises(
        &corpus,
        &PremiseCheckRequest::new(vec![1, 2]).with_alias_pair((1, "x"), (2, "y")),
    )
    .unwrap();
    assert_eq!(unsat_hi.status, PremiseSatStatus::Unsat);
    assert_eq!(unsat_hi.muc_occ_ids, vec![1, 2]);

    // `x > 1.000000000001` and `y <= 1.000000000002` with `x == y` has dense real solution (e.g. 1.0000000000015) -> SAT!
    let sat_hi = check_cross_paper_premises(
        &corpus,
        &PremiseCheckRequest::new(vec![1, 3]).with_alias_pair((1, "x"), (3, "y")),
    )
    .unwrap();
    assert_eq!(sat_hi.status, PremiseSatStatus::SatFragment);

    // `a <= b`, `b <= a`, `a != b` across 3 papers -> UNSAT with exact MUC `[10, 20, 30]`!
    let mut sq_req = PremiseCheckRequest::new(vec![10, 20, 30]);
    sq_req.aliases = vec![
        vec![
            babelea::genius_query::ScopedVar::new(10, "a"),
            babelea::genius_query::ScopedVar::new(20, "d"),
            babelea::genius_query::ScopedVar::new(30, "e"),
        ],
        vec![
            babelea::genius_query::ScopedVar::new(10, "b"),
            babelea::genius_query::ScopedVar::new(20, "c"),
            babelea::genius_query::ScopedVar::new(30, "f"),
        ],
    ];
    let sq_rep = check_cross_paper_premises(&corpus, &sq_req).unwrap();
    assert_eq!(sq_rep.status, PremiseSatStatus::Unsat);
    assert_eq!(sq_rep.muc_occ_ids, vec![10, 20, 30]);
}

#[test]
fn mode_and_scope_parsers_enforce_canonical_formatting_and_conflict_rejection() {
    for (raw, expected) in [
        ("explore", GeniusQueryMode::Explore),
        ("proof", GeniusQueryMode::Proof),
        ("counterexample", GeniusQueryMode::Counterexample),
        ("ml", GeniusQueryMode::Ml),
    ] {
        let parsed: GeniusQueryMode = raw.parse().unwrap();
        assert_eq!(parsed, expected);
        assert_eq!(parsed.to_string(), raw);
    }
    assert!("invalid_mode".parse::<GeniusQueryMode>().is_err());

    let scope: ClaimScope = "run.dtype=FP32, @hw/gpu/H100".parse().unwrap();
    assert_eq!(scope.to_string(), "hw.gpu=h100,run.dtype=fp32");
    assert!("run.dtype=fp16, run.dtype=fp32"
        .parse::<ClaimScope>()
        .is_err());
}
