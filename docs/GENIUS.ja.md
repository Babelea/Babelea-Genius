# Babelea-Genius v0.4.0 — 技術仕様書および運用ハンドブック

[English (`docs/GENIUS.md`)](GENIUS.md) | **日本語** · [Babelea Σ コア仕様 (`docs/SPEC.md`)](SPEC.md)

**Babelea-Genius**（`v0.4.0`）は、デフォルト外部依存クレート `0`（Rust 1.85+ 標準ライブラリのみ）の **Babelea Σ** コアを拡張し、**arXiv / LaTeX / `ar5iv` HTML**、**Lean 4 / Mathlib4**、**OpenReview**、および **3 階層・検証裏付けコミュニティ信頼台帳（`TrustLedger`）** を単一の決定論的トークン空間アーキテクチャへ統合した学術・形式検証ナレッジ基盤です。

---

## 1. 全体アーキテクチャ（Phases G1–G5）

1. **Phase G1 — 学術論文・形式証明中間表現とマルチシャード永続化 (`src/ingest/html_clean.rs`, `src/research/`)**:
   - **線形時間 $O(|\text{HTML}|)$ 科学 HTML 正規化 (`html_clean.rs`)**: 上限 `MAX_RESEARCH_HTML_BYTES = 32 MiB`・実体参照先読み `MAX_ENTITY_LOOKAHEAD = 12` により、50,000 段超の敵対的未閉じタグでも二次時間爆発を起こさずに処理します。`katex-html`、`MJX_Assistive_MathML`、`mjx-assistive-mml`、`MathJax_Preview`、`aria-hidden="true"`、`ltx_role_QED` 等の視覚・支援技術用重複 DOM を除去し、`ar5iv` / LaTeXML（`<math alttext="...">`）および KaTeX / MathJax（`<annotation encoding="application/x-tex">`）から単一の正規 `$LaTeX$` / `$$LaTeX$$` スパンと定理参照アンカー（`HtmlTheoremAnchor`）を復元し、`IngestGate` 検疫と直結します。
   - **`ResearchDocIR` (`research/ir.rs`)**: マルチファイル LaTeX（`\begin{document}` 自動検出、深さ上限 `MAX_IMPORT_DEPTH = 16` の単一行 `\input{...}` / `\include{...}`、`..`・絶対パス・`~`・Windows ドライブレター・NUL バイト・循環 `\input` の fail-closed 拒否）、任意 TeX 実行を伴わない非再帰ゼロ引数プリアンブル記号マクロ展開（`MAX_PREAMBLE_BYTES = 32 KiB`）、クロスファイル `\label` → `By \Cref{...}` / `% babelea:requires` 前提辺（`DependencyKind::Requires`）と情報参照 `\ref`（`DependencyKind::RefersTo`）の分離、および決定論的 64-bit `occ_id` 採番を行います。
   - **Lean 4 字句・構造解析と推移的汚染伝播 (`research/lean.rs`, `LEAN_EXTRACTOR_ID = "research-lean/1"`)**: `namespace`（ドット区切り `namespace A.B` 対応）・`section`・`mutual`・`end` スコープを追跡します。`--` 行コメント、ネストした `/- ... -/` ブロックコメント、文字リテラル（導関数 `(f + g)'` と誤認しない判定）、ギュイメ識別子 `«...»`、通常文字列 `"..."`、raw 文字列 `r#"..."#` を除外しつつ、`s!"..."` / `m!"..."` / `f!"..."` 補間内の `{expr}` 式（最大深さ `MAX_INTERP_DEPTH = 64`）を再帰走査します。未証明ホール `UNPROVED_HOLE`（`sorry`, `admit`, `sorryAx`）および未監査公理・エスケープ `UNTRUSTED_AXIOM`（`axiom`, `constant`, `opaque`, `extern`, `implemented_by`, `native_decide`）を `Requires` 辺に沿って単調不動点伝播させます。
2. **Phase G2 — 数式関係索引・前提閉包・4 モード予算パッカ・Σ ソルバ統合 (`src/genius_query/`)**:
   - **`MathRelIndex` (`math_rel.rs`)**: ギリシャ文字、黒板太字（`\mathbb{R}` ↔ `ℝ`）、上下付き添字（`\rho_{2}` ↔ `\rho_2` ↔ `ρ₂`, `x^{-1}` ↔ `x⁻¹`）、および左右反転・連鎖不等式（`x < y` ↔ `y > x`, `a \le b` ↔ `b \ge a`, `A \supset B` ↔ `B \subset A`）を単一の正規形 `MathRelation`（`MathRelOp`: `Lt`, `Le`, `Eq`, `Ne`, `In`, `NotIn`, `Subset`, `SubsetEq`, `Approx`, `Equiv`）へ写像する転置インデックスです。
   - **`ColdStartIndex` (`cold_start.rs`)**: 24 バンド MinHash LSH（`MINHASH_BANDS = 24`, `BUCKET_LIMIT = 64`）により有名定理の言い換え反復引用を減衰させつつ、役割・推移的前提条件・実験スコープ束縛（`CopyKey`）・極性・定数・単位が異なる出現は厳格に保護します。
   - **前提閉包ダイジェスト (`context.rs`)**: `compute_context_sha256` が必須前提辺（`Requires`, `CaseOf`, `Defines`）のトポロジカル閉包に対する SHA-256 を算出します。無関係な論文の追加には不変であり、推移的前提の本文・スコープ・tombstone・汚染フラグが 1 ビットでも変化すると決定論的に変化します。
   - **4 モード厳密トークン予算パッカ (`packer.rs`)**: `Tokenizer`（`.bvocab` / `O200kTokenizer`）空間でレンダリング文字列全体の実トークン数を検証し、`used_tokens <= budget_tokens` を **1 トークンの超過も許さず保証** します（前提閉包が収まらない候補はアトミックにロールバック）：
     - `explore`: `ColdStartIndex` 反復引用減衰を適用した俯瞰探索。
     - `proof`: tombstone 済み主張、全不確実性・汚染フラグ（`ALL_PROOF_DISQUALIFYING_FLAGS`）、`vacuous` 前提、未検証・反証済み前提を持つ主張を完全除外。
     - `counterexample`: 反証・異議（`Refutes` / `Challenges`）および負例エビデンスを最優先化。
     - `ml`: `run.dtype=fp32` 等の実験条件スコープ付き再現性レコードを優先化。
   - **Babelea Σ ブリッジ (`sigma_bridge.rs`)**: 独自ソルバを重複実装せず、12 桁固定小数順序制約・論文横断の明示的変数エイリアス（`ScopedVar { binder_occ, symbol }`）・カテゴリカルスコープ束縛を既存の Babelea Σ `TypedConstraintAtom` / `DifferenceConstraint`（`check_neighborhood_satisfiability` + `extract_minimal_unsat_core`）へ直接ローワリングし、1-極小 MUC 抽出、`vacuous` 前提検出、およびダイヤモンド合流 DAG で二重計上しないフロンティア解析（`FrontierReport`: `restored` / `newly_ready`）を実行します。
3. **Phase G3 — SHA-256 ハッシュ連鎖 `TrustLedger` と 3 階層 Sybil 耐性評価 (`src/trust/`)**。
4. **Phase G4 — ライセンス準拠コーパス同期パイプライン (`src/corpus/`)**。
5. **Phase G5 — ホステッド HTTP/1.1 & Streamable MCP サーバー基盤 (`src/hosted/`)**。

---

## 2. `.bres` v1 バイナリワイヤ形式とマルチシャード永続化

各研究シャードは原子的書き込み（一時ファイル → `sync_all` → `rename`）で生成され、オープン時に相互ダイジェストを fail-closed 検証する 3 ファイル組で構成されます：

- `<shard>.bsrc`: 抽出済み UTF-8 本文コーパス（`doc_id` 昇順の各 `ResearchDocIR::extracted` を `\n\n` で連結）。
- `<shard>.bpack`: `FactId == occ_id` の 1 対 1 密 ID 整列を保証したゼロコピー `mmap` `.bpack` v2 トークン・ポスティング索引。
- `<shard>.bres`: 出現役割・不確実性/汚染フラグ・スコープパス・依存グラフ辺を格納し SHA-256（`Hasher256`）で保護された構造サイドカー。

### 2.1 `.bres` v1 バイトレイアウト（リトルエンディアン）

すべての要素数・文字列長は `u32` リトルエンディアン（`put_len` / `put_str`: 4 バイト長＋UTF-8 バイト列）で符号化されます。

| セクション / フィールド | サイズ / 型 | 内容 |
|---|---|---|
| `magic` | `[u8; 8]` | 固定マジック `BRES\x01\x00\x00\x00`（`BRES_MAGIC`）。 |
| `expected_bpack_sha256` | `[u8; 32]` | 対になる `<shard>.bpack` 全バイト列の SHA-256 ダイジェスト。 |
| `expected_bsrc_sha256` | `[u8; 32]` | 対になる `<shard>.bsrc` 全 UTF-8 バイト列の SHA-256 ダイジェスト。 |
| `num_docs` | `u32` (LE) | `doc_id` 狭義昇順にソートされた `ResearchDocIR` 文書数。 |
| `docs[0..num_docs]` | 可変長 | `DocRecord` の連続配列（下記参照）。 |
| `trailer_sha256` | `[u8; 32]` | 先頭から `0..(len - 32)` までの全バイトに対する末尾 SHA-256 チェックサム。 |

各 **`DocRecord`** の内部構造：

1. `doc_id`: `len: u32` + UTF-8 バイト列（非空・狭義昇順）。
2. `source_sha256`: `[u8; 32]` 元ソースファイルの SHA-256。
3. `extracted_sha256`: `[u8; 32]` `extracted` の SHA-256（`.bsrc` 内の対応スライス `[doc_base .. doc_base + doc_len]` と照合）。
4. `extractor_id`: `len: u32` + UTF-8 バイト列（例：`"research-latex/1"`, `"research-lean/1"`）。
5. `structure_version`: `u32`（`STRUCTURE_VERSION = 1`）。
6. `doc_len`: `u32`（`<shard>.bsrc` 内での `extracted` バイト長）。
7. `num_occs`: `u32` に続く `num_occs` 個の **`OccurrenceRecord`**：
   - `occ_id`: `u64`（ドメイン分離 SHA-256 の下位 64-bit LE）。
   - `byte_span.0`: `u32`, `byte_span.1`: `u32`（`extracted` 内の半開 UTF-8 バイト区間 `s0 < s1`）。
   - `role`: `u8`（`0=Theorem`, `1=Lemma`, `2=Proposition`, `3=Corollary`, `4=Assumption`, `5=Definition`, `6=Proof`, `7=Prose`, `8=CaseClause`, `9=TableCell`, `10=ExperimentResult`）。
   - `uncertainty_flags`: `u16` ビットマスク（§2.2 参照）。
   - `scope_depth`: `u32`（`<= 256`）＋ `scope_depth` 個の長さプレフィックス付き UTF-8 `scope_path` セグメント。
8. `num_edges`: `u32` に続く `num_edges` 個の **`EdgeRecord`**：
   - `from_occ`: `u64`, `to_occ`: `u64`
   - `kind`: `u8`（`0=Requires`, `1=Defines`, `2=CaseOf`, `3=ExceptionTo`, `4=ProofLocal`, `5=RefersTo`, `6=TableCondition`）。

### 2.2 不確実性・形式証明汚染ビットマスク（`u16`）

| ビット値 | 定数名 | 意味 |
|---:|---|---|
| `1 << 0` (`0x0001`) | `OCR_AMBIGUOUS` | `\u{FFFD}` 置換文字または OCR 数式破損を検出。 |
| `1 << 1` (`0x0002`) | `UNRESOLVED_REF` | 未解決の `\ref` / `\Cref` / `% babelea:requires` / HTML アンカー / Lean 記号。 |
| `1 << 2` (`0x0004`) | `PROOF_LOCAL` | 証明内部ステップ（`\begin{proof}` や Lean `example`）。外部前提として引用不可。 |
| `1 << 3` (`0x0008`) | `TRUNCATED_SPAN` | 未閉じ環境または切り詰められたスパン。 |
| `1 << 4` (`0x0010`) | `MACRO_UNEXPANDED` | 引数付きまたは未信頼の未展開 TeX マクロが残存。 |
| `1 << 5` (`0x0020`) | `UNPROVED_HOLE` / `TAINT_SORRY` | 直接または `Requires` 推移的な Lean 4 `sorry` / `admit` / `sorryAx`。 |
| `1 << 6` (`0x0040`) | `UNTRUSTED_AXIOM` / `TAINT_UNAUDITED_AXIOM` | 直接または `Requires` 推移的な Lean 4 `axiom` / `constant` / `opaque` / `extern` / `implemented_by` / `native_decide`。 |

### 2.3 マルチシャード分割（`ShardConfig` & `MultiShardResearchStore`）

`ShardConfig::default()`（`max_docs_per_shard = 4,096`, `max_extracted_bytes_per_shard = 64 MiB`, `max_occurrences_per_shard = 250,000`）を超える大規模コーパスは自動的に複数シャードへ分割され、`K > 1` の場合は `BmanifestV3` 形式の `<anchor>.bmanifest` が生成されます。`OverlayEngine` はシャード群をネイティブに一括マウントし、シャードを跨ぐ `Requires` 前提閉包と `.btomb` / メモリ上 tombstone をリアルタイムに `proof_eligible` と Block-Max WAND 検索へ反映します。

---

## 3. 3 階層 `TrustLedger` スキーマと Sybil 耐性・降格規則

`TrustLedger`（`src/trust/ledger.rs`）は追記専用の正規化ソート済みキー JSONL 台帳（`TRUST_LEDGER_VERSION = 1`）です。各行 `k`（`epoch = 1..=N`）は `BABELEA-GENIUS-TRUST-LEDGER-V1\0` でドメイン分離され、SHA-NI 高速化 `Hasher256` で連鎖されます：

- Genesis（`epoch == 1`）：`previous_sha256 = "0000...0000"`（`GENESIS_PREV_SHA256`）。
- `epoch == k > 1`：`previous_sha256 = records[k - 2].record_sha256`。
- `verify_chain()` は $O(N)$ で 1 バイトの改ざん、非正規空白、エポック欠番・順序入替、`previous_sha256` 不整合、`plan_sha256` / `artifact_sha256` のゼロハッシュ（`[0u8; 32]`）、証跡のない `BackedDispute` を fail-closed で拒否します。

### 3.1 正規化 `TrustRecord` JSONL スキーマ例

```json
{
  "actor": {
    "org_domain": "kyoto-u.ac.jp",
    "principal_id": "0000-0002-1825-0097",
    "provider": "orcid",
    "role": "researcher"
  },
  "epoch": 1,
  "kind": {
    "artifact_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854",
    "note": "Reproduced Table 2 under fp32 seed=42",
    "repo_commit": "bdfac2e",
    "type": "backed_endorsement"
  },
  "previous_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "record_sha256": "<64文字小文字hex-sha256>",
  "recorded_at": 1797494400,
  "target": {
    "context_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "occ_ids": [12849018293847102],
    "scope": "claim",
    "type": "claim_occurrences"
  },
  "version": 1
}
```

### 3.2 3 階層 Sybil 耐性スコアリングと自動失効・推移的降格（`src/trust/scoring.rs`）

| 階層 | Enum 識別子 | スコア算出と Sybil 防御規則 | `proof_eligible` への影響 |
|---|---|---|---|
| **Tier 1** | `DeterministicProof` | `(principal, plan_sha256)` 単位で最新結果に重複排除：`FormalPass (+2.0)` + `Reproduced (+1.0)` − `Refuted (3.0)`。ホスト CLI `genius-verify-receipt` / 管理者のみ発行可能（公開 MCP からの偽装は fail-closed 遮断）。 | **あり**（`FormalPass` / `Reproduced` で適格化、`Refuted` で即座に剥奪）。 |
| **Tier 2** | `BackedTrust` | OpenReview `PeerReviewBaseline` ＋ 証跡ハッシュ/反例スパン付き `BackedEndorsement` / `BackedDispute`。`<provider>:<principal_id>` 単位で最新アクション優先。`org_domain` 単位で $\sqrt{\text{count}}$ 平方根減衰（`org_domain` 未指定者も単一 `"__unaffiliated__"` バケットへ集約し属性省略による減衰バイパスを阻止）。 | **あり**（未解決の `BackedDispute` は `disputed_or_refuted = true` / `proof_eligible = false` に降格）。 |
| **Tier 3** | `CommunityHype` | Principal 単位でべき等な `LightweightUpvote` を $\ln(1 + \text{count})$ で対数スケーリングした注目度指標。 | **一切なし**（$100{,}000$ 件超のボット Upvote があっても `tier1_score`, `tier2_score`, `proof_eligible` は 1 ビットも変動しない）。 |

- **前提閉包ドリフト自動失効（`stale_context`）**: 前提仮定の編集等により現在の `context_sha256` がレシート記録時の `context_sha256` から変化した場合、自動的に `stale_context = true` となり再検証されるまで `proof_eligible = false` に遷移します。
- **推移的依存降格**: 循環耐性 BFS により、上位前提（例：`Theorem 3`）に `Refuted` レシートまたは未解決の Tier-2 `BackedDispute` が記録されると、それに依存するすべての下流系（`Corollary 3.1` 等）が自動的に `disputed_or_refuted = true` / `proof_eligible = false` に降格し、無関係な兄弟定理（`Theorem 1` 等）は維持されます。

---

## 4. コーパスライセンス行列と再配信強制ゲート（`src/corpus/`）

取り込まれる全レコードには `LicenseProvenance`（`SpdxLicenseKind`, `license_uri`, `attribution_url`, `attribution_credit`, `hosted_fulltext_permitted`）が必須付与されます。

| コーパス種別 | 上流条件 / ライセンス URI | `SpdxLicenseKind` | `HostedPublicShard`（公開ホステッド配信）の挙動 | `LocalPersonalBuild`（ローカル個人ビルド）の挙動 |
|---|---|---|---|---|
| **OpenReview 投稿メタデータ** | `readers` に `"everyone"` を含み `nonreaders`/`ddate` なし | `CC0-1.0` | 正規フォーラム URL（`https://openreview.net/forum?id=<forum>`）付きで保持 | 完全保持 |
| **OpenReview 査読・著者反論・Meta-Review・Decision** | `readers` に `"everyone"` を含む（AC/PC 非公開ノートと配下返信ツリーは完全破棄） | `CC-BY-4.0` | `noteId` URL と署名グループクレジット付きで議論スレッド木を完全保持 | 完全保持 |
| **arXiv 許容ライセンス論文** | `CC BY`, `CC BY-SA`, `CC0`, Public Domain（`PermissiveRedistributable`） | `CC-BY-4.0` / `CC-BY-SA-4.0` / `CC0-1.0` | LaTeX / `ar5iv` 本文・定理主張・証明の全文スパンを保持 | 完全保持 |
| **arXiv 非独占配布ライセンス / NC / ND / 不明** | `arxiv.org/licenses/nonexclusive-distrib/1.0`, `CC BY-NC*`, `CC BY-ND*`, `<license>` 欠落（`RestrictedNonExclusive`） | `arXiv-NonExclusive-1.0` / `CcRestricted` / `UnknownRestricted` | **保護対象の本文散文・定理本文・証明を構造的に完全除去**し、`CC0-1.0` 書誌メタデータ＋構造アンカー ID（`Theorem 1`, `Section 2`）＋記号 `(name, arity)` シグネチャ＋外部ポインタ `https://arxiv.org/abs/<id>` のみを出力 | ローカル利用者による明示指定時のみ全文インデックス構築を許可 |
| **Lean 4 / Mathlib4** | 標準 Mathlib4 / Lake リポジトリ | `Apache-2.0` | 全形式宣言、`import` DAG、`MathlibShardManifest`、`#print axioms` 監査レシートを完全保持 | 完全保持 |

### Lean 4 カーネル公理監査器 `KernelAxiomAuditor`（`src/corpus/mathlib.rs`）

モジュール名・宣言名の識別子インジェクション検証後、隔離一時ディレクトリに `import <Module>\n#print axioms <DeclName>\n` を生成し、タイムアウト（`DEFAULT_LEAN_AUDIT_TIMEOUT = 30s`）と出力上限（`DEFAULT_LEAN_MAX_OUTPUT_BYTES = 256 KiB`）付きで `lean` カーネルを実行します。終了コード `0`・エラー診断ゼロ・対象宣言の出力確認・観測公理がすべて標準公理 `STANDARD_LEAN4_AXIOMS`（`Classical.choice`, `Quot.sound`, `propext`）または非 `sorryAx` 明示許可リストに含まれる場合のみ `FormalKernelOutcome::FormalPass` を発行します（`sorryAx` は無条件拒否）。

---

## 5. ホステッド HTTP API & `SignedActorToken` 認証契約（`src/hosted/`）

`HostedGateway`（既定値：ワーカースレッド `8`、接続待機キュー上限 `256`［飽和時 `503` + `Retry-After: 1`］、ヘッダ上限 `16 KiB`［`431`］、ボディ上限 `1 MiB`［`413`］、ソケット Read/Write タイムアウト `5s`、`TokenBucketRateLimiter` `capacity = 60`, `refill_per_sec = 10.0`［枯渇時 `429` + `Retry-After`］）は、マルチシャード `OverlayEngine` の並列読み取りと署名付き信頼更新を提供します。

### 5.1 `SignedActorToken` ワイヤ形式（`Authorization: Bearer <token>`）

```text
bg1.<base64url_nopad(canonical_claims_json)>.<64文字小文字hex_hmac_sha256>
```

- **署名対象と検証**: `"bg1." || payload_b64url` の ASCII バイト列に対し、純 Rust RFC 2104 `hmac_sha256(auth_secret, signing_input)` で MAC を算出し、`std::hint::black_box` を用いた 32 バイト定数時間比較 `ct_eq_32` で検証します。
- **`ActorClaims` ペイロード項目**: `provider`（`"github"` | `"orcid"` | `"openreview"`）、`principal_id`、`display_handle`、`verified_org`（文字列または `null`）、`issued_at_unix`（未来許容スキュー最大 `60s`）、`expires_at_unix`、`is_admin`（`POST /v1/admin/receipts` に必須）。
- **なりすまし完全遮断**: クエリパラメータ（`?actor=...`, `?--actor=...`）、ヘッダ（`X-Actor`）、または JSON ボディ内の自己申告 `actor` / `provider` / `principal_id` が署名トークン内のクレームと不一致の場合、`403 Forbidden`（`spoofed_actor_forbidden`）で即座に遮断します。

### 5.2 ホステッド HTTP エンドポイント一覧

| メソッド & パス | 認証要件 | 機能概要 |
|---|---|---|
| `GET /healthz` | 公開 | アトミックな `SnapshotGeneration`（`status`, `service`, `epoch`, `shard_count`, `shard_sha256`, `ledger_head_sha256`）を返却。 |
| `POST /mcp` | 公開（読み取り専用） | Streamable HTTP / JSON-RPC 2.0 MCP エンドポイント（バッチ最大 32 件、`Accept: text/event-stream` SSE 対応、ゼロ I/O `BproofCertificate` 発行）。状態変更・破壊的 RPC（`upsert`, `tombstone`, `compact`, `web_search`, `out_proof_path` 等）はすべて `403` / `-32003` で遮断。 |
| `POST /v1/votes` | `Bearer` (`SignedActorToken`) | `(provider, principal_id, target)` 単位でべき等に `BackedEndorsement`（非ゼロ `artifact_sha256` ＋ `repo_or_log_ref` 必須）、`BackedDispute`（`counterexample_note` 必須＋任意スパン/ハッシュ）、または `Upvote` を記録し、`AuditLog` に連鎖追記。 |
| `DELETE /v1/votes` | `Bearer` (`SignedActorToken`) | 指定 `{ "paper_id": "...", "occ_id": "..." }`（ボディまたはクエリ文字列）に対する自身の投票を取り消し、`vote.revoke` を `AuditLog` に記録。 |
| `POST /v1/admin/receipts` | `Bearer` (`is_admin: true`) | Tier-1 `formal_proof`（`verifier`, `axiom_clean`, `artifact_sha256`）、`reproduction`（`runner_ref`, `artifact_sha256`）、または `peer_review` ベースラインを登録（非管理者は `403 insufficient_scope`）。 |
| `GET /v1/papers/<id>/trust` | 公開 | 論文単位の 1 リクエスト信頼集約：OpenReview ベースライン、公理クリーン/汚染別 Tier-1 件数、Tier-2 賛否、Tier-3 Upvote、`claim_dispute_warnings`、およびスナップショット世代を返却。 |
| `GET /v1/claims/<occ_id>/badge` | 公開 | Shields.io Endpoint 準拠 JSON（`schemaVersion: 1`, `label: "Babelea-Genius"`, `message`: `"disputed"` \| `"formal verified"` \| `"reproduced (N)"` \| `"unverified"`, `color`）を返却。 |
| `GET /v1/audit` | 公開 | ジェネシス `[0u8; 32]` から `verify_audit_chain()` を実行し、`verified_entries`, `latest_epoch`, `head_sha256`, 全監査エントリを返却。 |

---

## 6. エンドツーエンド運用ワークフロー（CLI & MCP）

### 6.1 コーパス構築・厳密 Proof 検索・論文横断 MUC・フロンティア解析

```bash
# 1. arXiv LaTeX/ar5iv + Lean 4 コーパスからマルチシャード研究ストアを構築
babelea genius-build ./corpora/arxiv_mathlib ./shards/genius.bpack \
  --mode hosted-public

# 2. 厳格 Proof モードで 512 トークン予算内に前提閉包ごとパッキング
babelea genius-query ./shards/genius.bpack "spectral gap \lambda_2 > 0" \
  --mode proof --budget 512 --top-k 16 --json

# 3. 2 本の論文間で変数エイリアス (PaperA x == PaperB \eta) を束縛して MUC 矛盾検査
babelea genius-compose ./shards/genius.bpack \
  --roots 1049281726354,8827364519283 \
  --aliases '[[{"binder_occ":"1049281726354","symbol":"x"},{"binder_occ":"8827364519283","symbol":"\\eta"}]]' \
  --json

# 4. ダイヤモンド DAG フロンティア上の高レバレッジ未検証前提をランキング
babelea genius-frontier ./shards/genius.bpack --limit 10 --json

# 5. Lean 4 / Mathlib4 宣言を #print axioms でカーネル監査し Tier-1 レシート発行
babelea genius-audit-lean \
  --work-dir ./corpora/mathlib4 \
  --module Mathlib.Algebra.Group.Basic \
  --decl mul_inv_cancel \
  --ledger ./shards/genius.trust.jsonl --json
```

### 6.2 `TrustLedger` 検証とホステッドゲートウェイ運用

```bash
# JSONL ハッシュチェーンのオフライン完全性検証
babelea genius-trust-verify ./shards/genius.trust.jsonl --json

# マルチスレッド HostedGateway の起動
BABELEA_GENIUS_AUTH_SECRET="$(openssl rand -hex 32)" \
  babelea genius-serve-hosted ./shards/genius.bpack \
  --bind 127.0.0.1:8080 \
  --workers 8 \
  --ledger ./shards/genius.trust.jsonl

# 署名付き Bearer トークンによる Tier-2 BackedEndorsement 投票
curl -sS -X POST http://127.0.0.1:8080/v1/votes \
  -H "Authorization: Bearer ${RESEARCHER_BG1_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{
    "paper_id": "2503.12345v2",
    "occ_id": "12849018293847102",
    "kind": "BackedEndorsement",
    "artifact_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854",
    "repo_or_log_ref": "https://github.com/example/repro-2503-12345/actions/runs/991",
    "note": "Linux x86_64 環境でビット完全再現を確認"
  }'

# 論文単位の信頼度集約と Shields.io 主張バッジの取得
curl -sS http://127.0.0.1:8080/v1/papers/2503.12345v2/trust
curl -sS http://127.0.0.1:8080/v1/claims/12849018293847102/badge
```

### 6.3 統合 MCP サーバーツール（`babelea serve` & `POST /mcp`）

| MCP ツール | 必須引数 | 任意引数 | セキュリティ・パス隔離 |
|---|---|---|---|
| `babelea_genius_query` | `query` | `mode`, `budget_tokens`, `top_k`, `ledger_path`, `min_tier`, `scope` | バウンド `.bpack` ディレクトリ内に厳密隔離（`resolve_bound_sidecar_path`）、`used_tokens <= budget_tokens` 保証。 |
| `babelea_genius_frontier` | *(なし)* | `ledger_path`, `targets`, `limit` | バウンド `.bres` + `.jsonl` 上の O(V+E) ダイヤモンド非二重計上フロンティア算出。 |
| `babelea_genius_compose` | `roots` | `aliases`, `scopes` | 論文横断の変数エイリアス・スコープ制約を Babelea Σ `unsat_engine` MUC へ帰着。 |
| `babelea_genius_trust_inspect` | `occ_id` | `scope`, `context_sha256`, `min_tier`, `paper_id`, `deps`, `ledger_path` | $O(N)$ SHA-256 チェーン監査と 3 階層 Sybil 耐性 `TrustSummary` 取得。 |
| `babelea_genius_endorse` | `occ_id`, `context_sha256`, `actor`, `action` | `scope`, `artifact_sha256`, `repo_commit`, `counterexample_span`, `note`, `ledger_path` | Tier-2/3 専用、`HostVerifier` なりすまし・Tier-1 レシート偽装を fail-closed 拒否。 |
