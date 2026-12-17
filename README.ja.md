<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea-Genius" width="128" height="128" />
</p>

<h1 align="center">Babelea-Genius</h1>

<p align="center">
  <strong>決定論的トークン空間・学術＆形式検証ナレッジエンジン</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/Babelea/Babelea-Genius/actions/workflows/ci.yml"><img src="https://github.com/Babelea/Babelea-Genius/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Rust-1.85%2B-orange.svg" alt="Rust 1.85+" />
  <img src="https://img.shields.io/badge/Default%20Deps-0%20External%20Crates-success.svg" alt="外部依存クレート 0" />
</p>

<p align="center"><a href="README.md">English</a> | <strong>日本語</strong> · <a href="docs/GENIUS.ja.md">Genius 技術仕様・運用ハンドブック</a> · <a href="docs/SPEC.md">Babelea Σ コア仕様</a></p>

---

**Babelea-Genius**（`v0.4.0`）は、デフォルトビルドにおける外部依存クレート `0`（ニューラル埋め込み重み `0`・エンジン内 LLM 呼び出し `0`）の **Babelea v0.4.0 (Σ)** コア上に構築された、**学術論文・形式証明・公開査読・検証裏付け信頼台帳のための決定論的トークン空間ナレッジエンジン**です。

従来のベクトル RAG が数式構造や前提条件のスコープを平坦化し、未検証プレプリントとカーネル検証済み定理を区別できないのに対し、Babelea-Genius は**定理・前提 DAG**、**Lean 4 カーネルの公理・`sorry` 汚染伝播と `#print axioms` レシート**、**論文単位の再配信ライセンス境界**、および **Sybil 耐性を持つ 3 階層検証信頼スコア**を決定論的に保持・統合します。

- **arXiv / LaTeX / `ar5iv` HTML**: 線形時間 $O(N)$ の科学論文 HTML 数式復元、マルチファイル LaTeX（`\input`, `\Cref` `Requires` 前提 DAG）の中間表現 `ResearchDocIR`、および論文別ライセンス再配信ゲート（`PermissiveRedistributable` vs `RestrictedNonExclusive`）。
- **Lean 4 / Mathlib4 (`Apache-2.0`)**: コメント・文字列補間対応の字句・構造解析、`sorry` / `axiom` / `native_decide` の推移的汚染（taint）伝播、`import` DAG 一括インデクサ、および隔離 `lean` カーネル `#print axioms` 監査器（`KernelAxiomAuditor`）。
- **OpenReview (`CC0-1.0` / `CC-BY-4.0`)**: API v2 / 旧 v1 両対応の公開フォーラム接続（`readers: ["everyone"]` 厳格強制・非公開サブツリー遮断）、査読〜著者反論スレッド木再構築、Tier-2 査読ベースライン自動算出。
- **3 階層・検証裏付けコミュニティ信頼台帳**: ハードウェア SHA-NI 高速化 SHA-256 ハッシュチェーン `TrustLedger` により、**Tier 1（`DeterministicProof`：形式証明・CI 再現）**、**Tier 2（`BackedTrust`：OpenReview 査読＋証跡付き賛否・組織ドメイン $\sqrt{n}$ 減衰）**、**Tier 3（`CommunityHype`：`proof_eligible` から完全隔離された注目度）** を厳密に分離します。

## アーキテクチャ概要（Phases G1–G5）

| フェーズ | モジュール | 主な機能と保証 |
|---|---|---|
| **G1: 学術・形式証明 IR と `.bres` 永続化** | `src/ingest/html_clean.rs`<br>`src/research/` | $O(N)$ `ar5iv` / LaTeXML / KaTeX / MathJax 単一 `$LaTeX$` 復元＋`IngestGate` 検疫統合。マルチファイル LaTeX `ResearchDocIR`（`\input` パストラバーサル拒否、ゼロ引数マクロ安全展開、`\Cref` `DependencyKind::Requires` 前提 DAG、11 種 `OccurrenceRole`、7 種不確実性・汚染ビットフラグ）。Lean 4 `sorry`/`axiom`/`native_decide` 推移的汚染伝播。マルチシャード `.bres` + `.bsrc` + `.bpack` 永続化（`MultiShardResearchStore`, `ShardConfig`, `BmanifestV3`）。 |
| **G2: 数式関係索引・厳密予算パッカ・Σ ブリッジ** | `src/genius_query/` | `MathRelIndex`（LaTeX↔Unicode ギリシャ文字・黒板太字・添字正規化、反転・連鎖不等式 `x < y` ↔ `y > x` 正規化）。24 バンド MinHash LSH `ColdStartIndex` による反復引用（パラフレーズ）抑制。推移的前提閉包ダイジェスト `context_sha256`。4 モード `.bvocab` / `O200kTokenizer` 厳密トークン予算パッカ（`explore`, `proof`, `counterexample`, `ml`：`used_tokens <= budget_tokens` 100% 厳守＆アトミック前提閉包）。論文横断の変数エイリアス MUC・`vacuous` 前提検出・非二重計上ダイヤモンド DAG フロンティア解析（Babelea Σ `unsat_engine` / `muc_trace` 直結）。 |
| **G3: 3 階層 `TrustLedger` と Sybil 耐性** | `src/trust/` | SHA-NI 高速化 `Hasher256` による正規化 JSONL SHA-256 連鎖台帳 `TrustLedger`（$O(N)$ fail-closed `verify_chain()`、`context_sha256` 変化時の `stale_context` 自動失効）。3 階層 `TrustSummary`：**Tier 1 `DeterministicProof`**（`FormalPass`, `Reproduced`, `Refuted`）、**Tier 2 `BackedTrust`**（OpenReview ベースライン＋証跡ハッシュ/反例スパン付き投票・Principal 最新アクション重複排除・`org_domain` 単位 $\sqrt{n}$ 減衰）、**Tier 3 `CommunityHype`**（$\ln(1+n)$ 対数トレンド・`proof_eligible` 完全不干渉）、および前提グラフ上の推移的依存降格。 |
| **G4: ライセンス準拠コーパスパイプライン** | `src/corpus/` | OpenReview API v2/v1 コネクタ（`readers: ["everyone"]` 強制、`CC0-1.0` 書誌＋`CC-BY-4.0` 査読帰属）。arXiv OAI-PMH / Atom 論文別ライセンス判定ゲート（`HostedPublicShard` では非 CC 論文の本文散文を構造的に完全除去し、`CC0-1.0` 書誌＋定理/節アンカー ID＋記号シグネチャ＋原典 URL のみを保持）。Mathlib4 `import` DAG 一括インデクサ＋`lean` カーネル `#print axioms` 検証ランナー（`KernelAxiomAuditor`）。 |
| **G5: ホステッド HTTP/MCP ゲートウェイ** | `src/hosted/` | 純 Rust 有界スレッドプール HTTP/1.1 & Streamable MCP `HostedGateway`（`GET /healthz`, `POST /mcp`, `POST /v1/votes`, `DELETE /v1/votes`, `POST /v1/admin/receipts`, `GET /v1/papers/<id>/trust`, `GET /v1/claims/<occ_id>/badge`, `GET /v1/audit`）。純 Rust RFC 2104 HMAC-SHA256 `SignedActorToken`（`GitHub` / `Orcid` / `OpenReview`、定数時間 `ct_eq_32`、`--actor` なりすまし `403` 遮断）。トークンバケット型レート制限（`429` + `Retry-After`）。SHA-256 連鎖監査ログ `AuditLog`。 |

## インストール

**Rust 1.85 以降**（2021 Edition）が必要です。既存の CLI バイナリ、Rust クレート import、C ABI（`libbabelea`）、および Hermes / Claude Code 連携スクリプトとの 100% 後方互換性を維持するため、パッケージ名は `babelea` のまま提供されます。

```bash
# 外部依存クレート 0 のデフォルトビルド（CLI / stdio & HTTP MCP サーバー）
cargo install --git https://github.com/Babelea/Babelea-Genius --no-default-features

# Rust ライブラリとして追加
cargo add babelea --git https://github.com/Babelea/Babelea-Genius --no-default-features
```

*（注：内蔵のゼロ依存 `O200kTokenizer` / `.bvocab` トークナイザに加え、`tiktoken-rs` ラッパーが必要な場合のみ `--features tiktoken` を有効化できます。）*

## 統合 CLI サブコマンド一覧

`babelea` バイナリには、学術コーパス構築・数式検索・論文横断 MUC 検証・Lean 4 カーネル監査・信頼台帳運用・ホステッド配信を統合した 10 個の `genius-*` サブコマンドが搭載されています。

| サブコマンド | 役割 |
|---|---|
| `babelea genius-build` | LaTeX / `ar5iv` HTML / Markdown / Lean 4 ソースからライセンスゲート（`HostedPublicShard` / `LocalPersonalBuild`）付きでマルチシャード `.bpack` + `.bsrc` + `.bres`（`MultiShardResearchStore`）を構築。 |
| `babelea genius-query` | 4 モード（`explore`, `proof`, `counterexample`, `ml`）の数式正規化検索（`MathRelIndex` + `ColdStartIndex`）と厳密トークン予算・前提閉包パッキング（`used_tokens <= budget_tokens`）を実行。 |
| `babelea genius-compose` | 論文横断の変数エイリアス（`ScopedVar`）および実験スコープ束縛を Babelea Σ `unsat_engine` にローワリングし、矛盾時に 1-極小 MUC 出現 ID 集合を抽出。 |
| `babelea genius-frontier` | ダイヤモンド合流 DAG で二重計上を起こさない検証フロンティア解析を実行し、未検証前提ごとの `restored` / `newly_ready` 件数を算出。 |
| `babelea genius-audit-lean` | Lean 4 / Mathlib4 リポジトリの `import` DAG と `MathlibShardManifest` を索引化し、隔離 `lean` カーネルで `#print axioms` 監査（`KernelAxiomAuditor`）を実行（`sorryAx` と未許可独自公理を拒否）。 |
| `babelea genius-serve-hosted` | 読み取り専用マルチシャード `OverlayEngine` 上でマルチスレッド HTTP/1.1 & Streamable MCP `HostedGateway`（`SignedActorToken` 認証・レート制限・`AuditLog` 付き）を起動。 |
| `babelea genius-trust-verify` | `<ledger.jsonl>` の正規化 JSONL エンコーディング・単調連番 `epoch`・SHA-256 ハッシュチェーン完全性を $O(N)$ fail-closed で検証。 |
| `babelea genius-trust-inspect` | 指定 `occ_id` の 3 階層 Sybil 耐性 `TrustSummary`、`context_sha256` 変更に伴う `stale_context` 失効、`--min-tier 1\|2\|3` 判定、および推移的依存降格を検査。 |
| `babelea genius-endorse` | コミュニティによる Tier-2（非ゼロ `artifact_sha256` または `counterexample_span` 必須の `endorse` / `dispute`）または Tier-3（`upvote`）レコードを `<ledger.jsonl>` に追記。 |
| `babelea genius-verify-receipt` | ホスト検証器専用コマンドとして、非ゼロ `plan_sha256`・`artifact_sha256` を束縛した Tier-1 決定論的レシート（`formal_pass`, `reproduced`, `refuted`, `check_failed`）を追記。 |

### クイックスタート

```bash
# 1. マルチシャード研究ストア (.bpack + .bsrc + .bres) の構築
babelea genius-build ./corpus/papers ./store/research.bpack --mode hosted-public

# 2. 厳格 Proof モードでの数式クエリ（sorry/axiom 汚染・OCR 曖昧・未解決参照を完全除外）
babelea genius-query ./store/research.bpack "\rho_2 \le 1 - \varepsilon" \
  --mode proof --budget 512 --json

# 3. Tier-1 形式検証レシートの記録と 3 階層信頼スコアの検査
babelea genius-verify-receipt ./store/research.trust.jsonl \
  --occ 12849018293847102 --scope theorem \
  --context-sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 \
  --outcome formal_pass \
  --plan-sha256 4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a \
  --artifact-sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b854 \
  --json

babelea genius-trust-inspect ./store/research.trust.jsonl \
  --occ 12849018293847102 --min-tier 1 --json
```

## MCP ツール（`babelea serve` & ホステッド `POST /mcp`）

`babelea serve <pack.bpack>`（stdio JSON-RPC 2.0）および `babelea genius-serve-hosted`（Streamable HTTP `POST /mcp`）では、既存の Babelea / Σ ツール群に加えて以下の 5 つの Genius MCP ツールを公開します（64-bit ID は V8 安全形式で処理され、MCP 経由の Tier-1 レシート偽装は fail-closed で遮断されます）：

- **`babelea_genius_query`**: 4 モード（`explore`, `proof`, `counterexample`, `ml`）の数式正規化検索と厳密トークン予算・前提閉包パッキング。
- **`babelea_genius_frontier`**: ダイヤモンド DAG 上の未検証前提に対する `restored` / `newly_ready` 影響度ランキング算出。
- **`babelea_genius_compose`**: 論文横断の前提合成、スコープ付き変数エイリアス解決、`vacuous` 前提検出、および 1-極小 MUC 矛盾コア抽出。
- **`babelea_genius_trust_inspect`**: バウンド `.bpack` ディレクトリ内の `<stem>.trust.jsonl` ハッシュチェーン検証と 3 階層 Sybil 耐性 `TrustSummary` 取得。
- **`babelea_genius_endorse`**: パス閉じ込め済みの Tier-2（`endorse` / `dispute`）および Tier-3（`upvote`）投票追記（`HostVerifier` なりすましや `formal_pass` 偽装は厳格拒否）。

```json
{
  "mcpServers": {
    "babelea-genius": {
      "command": "babelea",
      "args": [
        "serve",
        "~/.babelea/research.bpack",
        "--wal",
        "~/.babelea/research.bwal",
        "--auto-compact",
        "2048"
      ]
    }
  }
}
```

## 実測 `--release` ベンチマークと保証値

| 指標 / ベンチマーク | 実測検証値 | 備考 |
|---|---:|---|
| **デフォルト外部依存クレート数** | **`0`** | 純 Rust 1.85 `std`（`--no-default-features`）・ハードウェア SHA-NI `Hasher256` |
| **7 次元 Babelea Σ 総合スコア** | **`100.00%`** | 認識論的 Diff/Merge・MUC・Bproof・予算遵守の決定論的 7D ベンチマーク |
| **`Bproof` オフライン検証レイテンシ (`p50`)** | **`4.78 µs`** | ゼロ I/O Merkle ページ＆スパン真正性検証（`verify_bproof_offline`） |
| **5,000 ファクト検索＋パッキング (`p50`)** | **`109 µs`** | Block-Max WAND ＋ 劣モジュラ・トークン予算パッキング |
| **LoCoMo**（`1,978` 問・500 トークン予算） | **`88.1%` / `91.6%` / `96.4%`** | `TURN` / `MEAN` / `SESSION`（`o200k_base`・ニューラル重み `0`） |
| **LongMemEval-S**（`479` 問・500 トークン予算） | **`96.9%` / `97.9%` / `98.2%`** | `TURN` / `MEAN` / `SESSION`（`o200k_base`・ニューラル重み `0`） |

## ドキュメント

- [**Babelea-Genius 技術仕様書・運用ハンドブック (JA)**](docs/GENIUS.ja.md) — `.bres` バイナリワイヤ形式、3 階層 `TrustLedger` スキーマ＆Sybil/汚染規則、コーパスライセンス行列、ホステッド HTTP API & `SignedActorToken` 認証契約、E2E CLI/MCP ワークフロー。
- [**Babelea-Genius Specification & Operator Handbook (EN)**](docs/GENIUS.md) — 英語版詳細技術仕様書・運用ハンドブック。
- [**Babelea コアアーキテクチャ仕様**](docs/SPEC.md) — `.bpack` v2、`.bmem` v3、3 階層 LSM `OverlayEngine`、Babelea Σ 内部仕様。
- [**ハーネス連携ガイド**](integrations/README.md) — Hermes Agent、Claude Code、MCP セットアップ。
- [**変更履歴**](CHANGELOG.md) · [**貢献ガイド**](CONTRIBUTING.md) · [**セキュリティポリシー**](SECURITY.md)

## ライセンス

[MIT](LICENSE)
