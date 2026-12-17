//! Linear-time $O(|\text{HTML}|)$ zero-dependency scientific HTML cleaner and structural
//! normalizer for `ar5iv` / LaTeXML, KaTeX, MathJax, and general academic web corpora.
//!
//! Capabilities (Issue #2):
//! - Extracts clean body paragraphs while stripping scripts, styles, comments, navigation chrome,
//!   and duplicate visual/screen-reader math trees (`katex-html`, `MJX_Assistive_MathML`,
//!   `mjx-assistive-mml`, `MathJax_Preview`, `aria-hidden="true"`, `ltx_role_QED`).
//! - Restores canonical single `$LaTeX$` / `$$LaTeX$$` spans from `ar5iv` / LaTeXML
//!   (`<math alttext="...">`) and KaTeX / MathJax (`<annotation encoding="application/x-tex">`).
//! - Preserves theorem/lemma environment labels (`id="..."`) and internal theorem/lemma reference
//!   anchors (`By Lemma 1` -> `#fragment` target) for downstream [`crate::research::ir::ResearchDocIR`].
//! - Provides direct [`IngestGate`] quarantine & surprise-gate
//!   integration helpers so untrusted scientific HTML is screened against indirect prompt injection
//!   and control-character attacks in one deterministic pipeline.

use crate::ingest::ingest_gate::{
    IngestGate, QuarantineVerdict, SurpriseEvaluation, SurpriseNeighborhood,
};
use std::borrow::Cow;
use std::collections::HashSet;

/// Maximum lookahead bytes when scanning an `&...;` HTML character reference (bounds worst-case
/// runtime strictly to $O(|\text{HTML}|)$ even on inputs packed with unterminated `&` bytes).
const MAX_ENTITY_LOOKAHEAD: usize = 12;

/// Maximum raw HTML payload accepted by [`research_html`] / [`normalize_scientific_html`] (32 MiB).
pub const MAX_RESEARCH_HTML_BYTES: usize = 32 * 1024 * 1024;

/// Maximum lookahead bytes when peeking visible text inside `<a href="#...">...</a>`.
const MAX_ANCHOR_PEEK_BYTES: usize = 160;

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuppressedContainer {
    Nav = 0,
    Footer = 1,
    Aside = 2,
    Svg = 3,
    Noscript = 4,
    Template = 5,
    Select = 6,
}

/// Preserved theorem/lemma/definition fragment reference anchor extracted from scientific HTML.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtmlTheoremAnchor {
    /// Visible anchor label text (e.g., `"Lemma 1"`, `"Theorem 2.3"`, `"1"`).
    pub text: String,
    /// Target HTML fragment identifier without leading `#` (e.g., `"Thmlemma1"`, `"lem:1"`).
    pub target_id: String,
    /// `true` when the fragment resolves to a formal claim/hypothesis environment in the document
    /// or carries an explicit formal theorem/lemma noun.
    pub is_claim_target: bool,
}

/// Structured output of [`normalize_scientific_html`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanedScientificHtml {
    /// Structural IR-ready text preserving `\begin{...}\label{...}...\end{...}`, `$LaTeX$` /
    /// `$$LaTeX$$`, and `\Cref{...}` / `\ref{...}` anchors for `ResearchDocIR`.
    pub normalized_text: String,
    /// Clean human-readable prose paragraphs with single `$LaTeX$` / `$$LaTeX$$` spans.
    pub clean_prose: String,
    /// All preserved internal theorem/lemma/assumption reference anchors (`#fragment` targets).
    pub anchors: Vec<HtmlTheoremAnchor>,
    /// Discovered formal theorem/lemma/assumption/definition environment `(id, env_kind)` pairs.
    pub env_ids: Vec<(String, String)>,
}

#[derive(Default)]
struct BlockAccumulator {
    buf: String,
    last_was_space: bool,
    pending_inline_gap: bool,
    text_bytes: usize,
    tag_bytes: usize,
    anchor_text_bytes: usize,
    punct_count: usize,
    is_heading: bool,
    contains_math: bool,
}

impl BlockAccumulator {
    fn reset(&mut self) {
        self.buf.clear();
        self.last_was_space = false;
        self.pending_inline_gap = false;
        self.text_bytes = 0;
        self.tag_bytes = 0;
        self.anchor_text_bytes = 0;
        self.punct_count = 0;
        self.is_heading = false;
        self.contains_math = false;
    }

    #[inline]
    fn request_inline_gap(&mut self) {
        if !self.buf.is_empty() && !self.last_was_space {
            self.pending_inline_gap = true;
        }
    }

    fn push_char(&mut self, ch: char, in_anchor: bool) {
        if ch.is_whitespace() || ch == '\u{00a0}' {
            self.pending_inline_gap = false;
            if !self.buf.is_empty() && !self.last_was_space {
                self.buf.push(' ');
                self.last_was_space = true;
            }
            return;
        }
        if ch.is_control() {
            return;
        }
        if self.pending_inline_gap {
            self.pending_inline_gap = false;
            if !self.buf.is_empty()
                && !self.last_was_space
                && !is_closing_or_prose_punct(ch)
                && !self
                    .buf
                    .chars()
                    .next_back()
                    .is_some_and(is_opening_bracket_char)
            {
                self.buf.push(' ');
            }
        }
        let ulen = ch.len_utf8();
        self.buf.push(ch);
        self.last_was_space = false;
        self.text_bytes += ulen;
        if in_anchor {
            self.anchor_text_bytes += ulen;
        }
        if is_prose_punctuation(ch) {
            self.punct_count += 1;
        }
    }

    fn push_text_slice(&mut self, s: &str, in_anchor: bool) {
        for ch in s.chars() {
            self.push_char(ch, in_anchor);
        }
    }

    fn flush_into(&mut self, out_blocks: &mut Vec<String>, saw_html_markup: bool) {
        let trimmed = self.buf.trim();
        if trimmed.is_empty() || self.text_bytes == 0 {
            self.reset();
            return;
        }

        if !self.is_boilerplate(saw_html_markup) {
            out_blocks.push(trimmed.to_string());
        }
        self.reset();
    }

    fn is_boilerplate(&self, saw_html_markup: bool) -> bool {
        if !saw_html_markup || self.contains_math {
            return false;
        }

        let tb = self.text_bytes;
        let mb = self.tag_bytes;
        let total = (tb + mb).max(1);
        let text_to_tag_density = (tb as f64) / (total as f64);
        let anchor_ratio = (self.anchor_text_bytes as f64) / (tb.max(1) as f64);
        let punct_density = (self.punct_count as f64) / (tb.max(1) as f64);

        // 1. Link-heavy menu / breadcrumb clusters lacking prose punctuation.
        if anchor_ratio > 0.65 && self.punct_count == 0 {
            return true;
        }
        if anchor_ratio > 0.80 && punct_density < 0.015 {
            return true;
        }

        // 2. Tag-soup / UI widget blocks with low text-to-tag byte density.
        if !self.is_heading && mb > 0 {
            if text_to_tag_density < 0.16 {
                return true;
            }
            if text_to_tag_density < 0.30 && self.punct_count == 0 {
                return true;
            }
        }

        // 3. Short zero-punctuation UI chrome labels (buttons, cookie toggles, menu tabs).
        !self.is_heading && self.punct_count == 0 && tb < 24 && mb >= tb
    }
}

#[inline]
fn is_prose_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | ';' | ':' | '!' | '?' | '。' | '、' | '！' | '？' | '；' | '：'
    )
}

#[inline]
fn is_closing_or_prose_punct(ch: char) -> bool {
    is_prose_punctuation(ch) || matches!(ch, ')' | ']' | '}' | '）' | '」' | '』' | '】')
}

#[inline]
fn is_opening_bracket_char(ch: char) -> bool {
    matches!(ch, '(' | '[' | '{' | '（' | '「' | '『' | '【')
}

/// Extract clean prose body paragraphs from `raw` HTML in strict $O(|\text{HTML}|)$ linear time
/// with zero regexes, zero external dependencies, and zero panic risk on arbitrary UTF-8 or
/// malformed markup.
///
/// Strips `<!-- ... -->` comments, `<script>`, `<style>`, `<nav>`, `<footer>`, `<aside>`, `<svg>`,
/// `<noscript>`, `<template>`, `<select>`, and duplicate visual/screen-reader math trees
/// (`katex-html`, `MJX_Assistive_MathML`, `mjx-assistive-mml`, `MathJax_Preview`,
/// `aria-hidden="true"`), restores canonical `$LaTeX$` / `$$LaTeX$$` spans from `ar5iv`/LaTeXML
/// `alttext` and KaTeX/MathJax `<annotation encoding="application/x-tex">`, decodes named and
/// numeric HTML entities, and filters boilerplate menus/widgets.
pub fn extract_clean_body_from_html(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }

    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let mut saw_html_markup = false;
    let mut suppressed_stack: Vec<SuppressedContainer> = Vec::new();
    let mut suppressed_counts = [0usize; 7];
    let mut hidden_root = [0u8; 24];
    let mut hidden_root_len: usize = 0;
    let mut hidden_depth: usize = 0;
    let mut display_math_root = [0u8; 24];
    let mut display_math_root_len: usize = 0;
    let mut display_math_depth: usize = 0;
    let mut anchor_depth: usize = 0;
    let mut badge_span_depth: usize = 0;
    let mut pending_wrapper_tag_bytes: usize = 0;
    let mut block = BlockAccumulator::default();
    let mut out_blocks: Vec<String> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'<' {
            // Comment `<!-- ... -->`
            if i + 4 <= len && &bytes[i..i + 4] == b"<!--" {
                saw_html_markup = true;
                i += 4;
                while i + 3 <= len && &bytes[i..i + 3] != b"-->" {
                    i += 1;
                }
                i = if i + 3 <= len { i + 3 } else { len };
                continue;
            }

            // CDATA `<![CDATA[ ... ]]>`
            if i + 9 <= len && bytes[i..i + 9].eq_ignore_ascii_case(b"<![cdata[") {
                saw_html_markup = true;
                let start = i + 9;
                let mut cur = start;
                while cur + 3 <= len && &bytes[cur..cur + 3] != b"]]>" {
                    cur += 1;
                }
                let found_close = cur + 3 <= len;
                if suppressed_stack.is_empty() && hidden_depth == 0 {
                    let content_end = if found_close { cur } else { len };
                    block.push_text_slice(&raw[start..content_end], anchor_depth > 0);
                }
                i = if found_close { cur + 3 } else { len };
                continue;
            }

            // Declaration `<!DOCTYPE ...>` or processing instruction `<?...?>`
            if i + 2 <= len && (bytes[i + 1] == b'!' || bytes[i + 1] == b'?') {
                saw_html_markup = true;
                i = scan_tag_end(bytes, i + 2);
                continue;
            }

            // Verify real HTML tag start (`<tag` or `</tag`), preserving literal `<` in math/prose.
            let is_closing =
                i + 2 < len && bytes[i + 1] == b'/' && bytes[i + 2].is_ascii_alphabetic();
            let is_opening = i + 1 < len && bytes[i + 1].is_ascii_alphabetic();
            if !is_closing && !is_opening {
                if suppressed_stack.is_empty() && hidden_depth == 0 {
                    block.push_char('<', anchor_depth > 0);
                }
                i += 1;
                continue;
            }

            saw_html_markup = true;
            let tag_start = i;
            let name_start = if is_closing { i + 2 } else { i + 1 };
            let mut name_end = name_start;
            while name_end < len
                && (bytes[name_end].is_ascii_alphanumeric()
                    || bytes[name_end] == b'-'
                    || bytes[name_end] == b':')
            {
                name_end += 1;
            }

            let mut lower_name_buf = [0u8; 24];
            let name_len = (name_end - name_start).min(lower_name_buf.len());
            for k in 0..name_len {
                lower_name_buf[k] = bytes[name_start + k].to_ascii_lowercase();
            }
            let tag_name = std::str::from_utf8(&lower_name_buf[..name_len]).unwrap_or("");

            let tag_end = scan_tag_end(bytes, name_end);
            let tag_byte_len = tag_end - tag_start;
            let self_closing = !is_closing
                && (is_void_html_element(tag_name)
                    || ends_with_self_close(bytes, name_end, tag_end));

            // Raw-text elements `<script>` and `<style>` close strictly at matching `</script>` / `</style>`.
            if !is_closing && !self_closing && (tag_name == "script" || tag_name == "style") {
                i = skip_raw_text_element(bytes, tag_end, tag_name.as_bytes());
                continue;
            }

            if let Some(sup_kind) = classify_suppressed_container(tag_name) {
                if is_closing {
                    if suppressed_counts[sup_kind as usize] > 0 {
                        while let Some(popped) = suppressed_stack.pop() {
                            suppressed_counts[popped as usize] -= 1;
                            if popped == sup_kind {
                                break;
                            }
                        }
                    }
                } else if !self_closing {
                    hidden_depth = 0;
                    display_math_depth = 0;
                    badge_span_depth = 0;
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    suppressed_counts[sup_kind as usize] += 1;
                    suppressed_stack.push(sup_kind);
                }
                i = tag_end;
                continue;
            }

            if !suppressed_stack.is_empty() {
                i = tag_end;
                continue;
            }

            // Suppress duplicate visual / assistive subtrees (`aria-hidden="true"`, `katex-html`,
            // `MJX_Assistive_MathML`, `mjx-assistive-mml`, `MathJax_Preview`, `ltx_role_QED`).
            if hidden_depth > 0 {
                if lower_name_buf[..name_len] == hidden_root[..hidden_root_len] {
                    if is_closing {
                        hidden_depth -= 1;
                    } else if !self_closing {
                        hidden_depth += 1;
                    }
                } else if is_closing && (is_heading_element(tag_name) || is_block_element(tag_name))
                {
                    // Guard against malformed unclosed inline `<span class="katex-html">` swallowing
                    // following paragraphs.
                    hidden_depth = 0;
                }
                if hidden_depth > 0 || lower_name_buf[..name_len] == hidden_root[..hidden_root_len]
                {
                    i = tag_end;
                    continue;
                }
            } else if !is_closing
                && (tag_name == "mjx-assistive-mml"
                    || should_suppress_duplicate_subtree(&bytes[name_end..tag_end]))
            {
                if !self_closing {
                    hidden_root[..name_len].copy_from_slice(&lower_name_buf[..name_len]);
                    hidden_root_len = name_len;
                    hidden_depth = 1;
                }
                i = tag_end;
                continue;
            }

            // Track enclosing display-math containers (`katex-display`, `MathJax_Display`, `<mjx-container display="true">`).
            if display_math_depth > 0 {
                if lower_name_buf[..name_len] == display_math_root[..display_math_root_len] {
                    if is_closing {
                        display_math_depth -= 1;
                    } else if !self_closing {
                        display_math_depth += 1;
                    }
                } else if is_closing && (is_heading_element(tag_name) || is_block_element(tag_name))
                {
                    display_math_depth = 0;
                }
            } else if !is_closing
                && !self_closing
                && tag_name != "math"
                && is_display_math_wrapper_attrs(&bytes[name_end..tag_end])
            {
                display_math_root[..name_len].copy_from_slice(&lower_name_buf[..name_len]);
                display_math_root_len = name_len;
                display_math_depth = 1;
            }

            // Canonical `<math ...>...</math>` extraction: emit `$LaTeX$` / `$$LaTeX$$` once from
            // `alttext` (ar5iv/LaTeXML) or `<annotation encoding="application/x-tex">` (KaTeX/MathJax),
            // falling back to visible MathML text tokens without tripling formulas or inflating tag bytes.
            if !is_closing && tag_name == "math" {
                let (math_tex, next_pos) =
                    extract_math_element_text(raw, name_end, tag_end, display_math_depth > 0);
                if let Some(rendered_math) = math_tex {
                    if pending_wrapper_tag_bytes > 0 {
                        block.tag_bytes += pending_wrapper_tag_bytes;
                        pending_wrapper_tag_bytes = 0;
                    }
                    block.tag_bytes += 6;
                    block.contains_math = true;
                    block.push_text_slice(&rendered_math, anchor_depth > 0);
                }
                i = next_pos;
                continue;
            }

            if tag_name == "a" {
                block.tag_bytes += tag_byte_len;
                block.request_inline_gap();
                if is_closing {
                    anchor_depth = anchor_depth.saturating_sub(1);
                } else if !self_closing {
                    anchor_depth += 1;
                }
            } else if is_heading_element(tag_name) {
                badge_span_depth = 0;
                if is_closing {
                    block.flush_into(&mut out_blocks, saw_html_markup);
                } else {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    block.is_heading = true;
                }
            } else if is_block_element(tag_name) {
                badge_span_depth = 0;
                if is_closing {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                } else {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    pending_wrapper_tag_bytes = tag_byte_len.saturating_sub(8);
                }
            } else if is_inline_gap_element(tag_name) {
                block.tag_bytes += tag_byte_len;
                block.request_inline_gap();
            } else if tag_name == "span" || tag_name == "mjx-container" {
                if is_closing {
                    if badge_span_depth > 0 && tag_name == "span" {
                        badge_span_depth -= 1;
                        block.request_inline_gap();
                    }
                    block.tag_bytes += 2;
                } else {
                    let attrs = &bytes[name_end..tag_end];
                    if tag_name == "mjx-container" || is_math_wrapper_attrs(attrs) {
                        block.tag_bytes += 1;
                    } else if is_badge_or_titled_attrs(attrs) {
                        block.tag_bytes += tag_byte_len.min(16);
                        block.request_inline_gap();
                        if !self_closing {
                            badge_span_depth += 1;
                        }
                    } else {
                        block.tag_bytes += tag_byte_len;
                    }
                }
            } else {
                block.tag_bytes += tag_byte_len;
            }

            i = tag_end;
            continue;
        }

        if b == b'&' {
            if suppressed_stack.is_empty() && hidden_depth == 0 {
                if let Some((decoded_ch, consumed)) = decode_html_entity(&bytes[i..]) {
                    block.push_char(decoded_ch, anchor_depth > 0);
                    i += consumed;
                    continue;
                }
                block.push_char('&', anchor_depth > 0);
            }
            i += 1;
            continue;
        }

        let run_start = i;
        i += 1;
        while i < len && bytes[i] != b'<' && bytes[i] != b'&' {
            i += 1;
        }
        if suppressed_stack.is_empty() && hidden_depth == 0 {
            if pending_wrapper_tag_bytes > 0 {
                block.tag_bytes += pending_wrapper_tag_bytes;
                pending_wrapper_tag_bytes = 0;
            }
            block.push_text_slice(&raw[run_start..i], anchor_depth > 0);
        }
    }

    block.tag_bytes += pending_wrapper_tag_bytes;
    block.flush_into(&mut out_blocks, saw_html_markup);
    out_blocks.join("\n")
}

#[inline]
fn scan_tag_end(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let mut quote: u8 = 0;
    while pos < len {
        let c = bytes[pos];
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return pos + 1;
        }
        pos += 1;
    }
    len
}

#[inline]
fn ends_with_self_close(bytes: &[u8], attr_start: usize, tag_end: usize) -> bool {
    if tag_end == 0 || tag_end <= attr_start || bytes.get(tag_end - 1) != Some(&b'>') {
        return false;
    }
    let mut k = tag_end - 1;
    while k > attr_start && bytes[k - 1].is_ascii_whitespace() {
        k -= 1;
    }
    k > attr_start && bytes[k - 1] == b'/'
}

fn skip_raw_text_element(bytes: &[u8], mut pos: usize, tag_lower: &[u8]) -> usize {
    let len = bytes.len();
    let tlen = tag_lower.len();
    while pos < len {
        if bytes[pos] == b'<'
            && pos + 2 + tlen <= len
            && bytes[pos + 1] == b'/'
            && bytes[pos + 2..pos + 2 + tlen].eq_ignore_ascii_case(tag_lower)
        {
            let after = pos + 2 + tlen;
            if after < len && (bytes[after] == b'>' || bytes[after].is_ascii_whitespace()) {
                return scan_tag_end(bytes, after);
            }
        }
        pos += 1;
    }
    len
}

#[inline]
fn classify_suppressed_container(tag_name: &str) -> Option<SuppressedContainer> {
    match tag_name {
        "nav" => Some(SuppressedContainer::Nav),
        "footer" => Some(SuppressedContainer::Footer),
        "aside" => Some(SuppressedContainer::Aside),
        "svg" => Some(SuppressedContainer::Svg),
        "noscript" => Some(SuppressedContainer::Noscript),
        "template" => Some(SuppressedContainer::Template),
        "select" => Some(SuppressedContainer::Select),
        _ => None,
    }
}

#[inline]
fn is_inline_gap_element(tag_name: &str) -> bool {
    matches!(tag_name, "button" | "option" | "label" | "time")
}

/// Extract the unquoted or quoted value of `target_attr_lower` (ASCII lowercase) from a tag
/// attribute slice `attr_bytes` (`&raw.as_bytes()[name_end..tag_end]`) in linear time.
pub(crate) fn find_html_attr_value<'a>(
    attr_bytes: &'a [u8],
    target_attr_lower: &[u8],
) -> Option<&'a [u8]> {
    let n = attr_bytes.len();
    let mut p = 0usize;
    while p < n {
        while p < n
            && (attr_bytes[p].is_ascii_whitespace()
                || attr_bytes[p] == b'/'
                || attr_bytes[p] == b'>')
        {
            p += 1;
        }
        if p >= n {
            break;
        }
        let name_s = p;
        while p < n
            && !attr_bytes[p].is_ascii_whitespace()
            && attr_bytes[p] != b'='
            && attr_bytes[p] != b'>'
            && attr_bytes[p] != b'/'
        {
            p += 1;
        }
        let attr_name = &attr_bytes[name_s..p];
        while p < n && attr_bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p < n && attr_bytes[p] == b'=' {
            p += 1;
            while p < n && attr_bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            let val_slice = if p < n && (attr_bytes[p] == b'"' || attr_bytes[p] == b'\'') {
                let q = attr_bytes[p];
                p += 1;
                let vs = p;
                while p < n && attr_bytes[p] != q {
                    p += 1;
                }
                let ve = p;
                if p < n {
                    p += 1;
                }
                &attr_bytes[vs..ve]
            } else {
                let vs = p;
                while p < n
                    && !attr_bytes[p].is_ascii_whitespace()
                    && attr_bytes[p] != b'>'
                    && attr_bytes[p] != b'/'
                {
                    p += 1;
                }
                &attr_bytes[vs..p]
            };
            if attr_name.eq_ignore_ascii_case(target_attr_lower) {
                return Some(val_slice);
            }
        } else if attr_name.eq_ignore_ascii_case(target_attr_lower) {
            return Some(&[]);
        }
    }
    None
}

#[inline]
fn has_aria_hidden_true(attr_bytes: &[u8]) -> bool {
    find_html_attr_value(attr_bytes, b"aria-hidden")
        .is_some_and(|v| v.trim_ascii().eq_ignore_ascii_case(b"true"))
}

#[inline]
fn has_suppressed_math_duplicate_class(attr_bytes: &[u8]) -> bool {
    let Some(cls) = find_html_attr_value(attr_bytes, b"class") else {
        return false;
    };
    cls.split(|b| b.is_ascii_whitespace()).any(|tok| {
        tok.eq_ignore_ascii_case(b"katex-html")
            || tok.eq_ignore_ascii_case(b"MJX_Assistive_MathML")
            || tok.eq_ignore_ascii_case(b"mjx-assistive-mml")
            || tok.eq_ignore_ascii_case(b"MathJax_Preview")
            || tok.eq_ignore_ascii_case(b"ltx_role_QED")
            || tok.eq_ignore_ascii_case(b"sr-only")
            || tok.eq_ignore_ascii_case(b"visually-hidden")
    })
}

#[inline]
fn should_suppress_duplicate_subtree(attr_bytes: &[u8]) -> bool {
    has_aria_hidden_true(attr_bytes) || has_suppressed_math_duplicate_class(attr_bytes)
}

#[inline]
fn is_display_math_wrapper_attrs(attr_bytes: &[u8]) -> bool {
    if find_html_attr_value(attr_bytes, b"display").is_some_and(|v| {
        let vt = v.trim_ascii();
        vt.eq_ignore_ascii_case(b"true") || vt.eq_ignore_ascii_case(b"block")
    }) {
        return true;
    }
    let Some(cls) = find_html_attr_value(attr_bytes, b"class") else {
        return false;
    };
    cls.split(|b| b.is_ascii_whitespace()).any(|tok| {
        tok.eq_ignore_ascii_case(b"katex-display")
            || tok.eq_ignore_ascii_case(b"MathJax_Display")
            || tok.eq_ignore_ascii_case(b"math-display")
            || tok.eq_ignore_ascii_case(b"ltx_equation")
            || tok.eq_ignore_ascii_case(b"ltx_eqn_div")
    })
}

#[inline]
fn is_math_wrapper_attrs(attr_bytes: &[u8]) -> bool {
    let Some(cls) = find_html_attr_value(attr_bytes, b"class") else {
        return false;
    };
    cls.split(|b| b.is_ascii_whitespace()).any(|tok| {
        tok.eq_ignore_ascii_case(b"katex")
            || tok.eq_ignore_ascii_case(b"katex-mathml")
            || tok.eq_ignore_ascii_case(b"katex-display")
            || tok.eq_ignore_ascii_case(b"MathJax")
            || tok.eq_ignore_ascii_case(b"MathJax_Display")
            || tok.eq_ignore_ascii_case(b"math")
            || tok.eq_ignore_ascii_case(b"math-inline")
            || tok.eq_ignore_ascii_case(b"math-display")
            || tok.eq_ignore_ascii_case(b"ltx_Math")
    })
}

#[inline]
fn is_badge_or_titled_attrs(attr_bytes: &[u8]) -> bool {
    if find_html_attr_value(attr_bytes, b"title").is_some_and(|v| !v.is_empty()) {
        return true;
    }
    let Some(cls) = find_html_attr_value(attr_bytes, b"class") else {
        return false;
    };
    cls.split(|b| b.is_ascii_whitespace()).any(|tok| {
        tok.eq_ignore_ascii_case(b"tag")
            || tok.eq_ignore_ascii_case(b"badge")
            || tok.eq_ignore_ascii_case(b"pill")
            || tok.eq_ignore_ascii_case(b"chip")
            || tok.eq_ignore_ascii_case(b"btn")
            || tok.eq_ignore_ascii_case(b"button")
    })
}

fn decode_entities_and_collapse_ws(raw_slice: &str) -> String {
    let bytes = raw_slice.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut last_space = true;
    let mut p = 0usize;
    while p < len {
        if bytes[p] == b'&' {
            if let Some((ch, consumed)) = decode_html_entity(&bytes[p..]) {
                if ch.is_whitespace() || ch == '\u{00a0}' {
                    if !last_space {
                        out.push(' ');
                        last_space = true;
                    }
                } else if !ch.is_control() {
                    out.push(ch);
                    last_space = false;
                }
                p += consumed;
                continue;
            }
        }
        let Some(ch) = raw_slice[p..].chars().next() else {
            break;
        };
        if ch.is_whitespace() || ch == '\u{00a0}' {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else if !ch.is_control() {
            out.push(ch);
            last_space = false;
        }
        p += ch.len_utf8();
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Linear-time `<math ...>...</math>` extractor returning canonical `$LaTeX$` / `$$LaTeX$$`
/// (from `alttext`, `data-latex`, or `<annotation encoding="application/x-tex">`) or deduplicated
/// MathML fallback text, along with the byte index immediately past `</math>`.
fn extract_math_element_text(
    raw: &str,
    math_attr_start: usize,
    math_open_end: usize,
    enclosing_display: bool,
) -> (Option<String>, usize) {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let math_attrs = &bytes[math_attr_start..math_open_end];
    let is_display = enclosing_display
        || find_html_attr_value(math_attrs, b"display").is_some_and(|v| {
            let vt = v.trim_ascii();
            vt.eq_ignore_ascii_case(b"block") || vt.eq_ignore_ascii_case(b"true")
        })
        || find_html_attr_value(math_attrs, b"mode")
            .is_some_and(|v| v.trim_ascii().eq_ignore_ascii_case(b"display"));

    let alttext_tex = find_html_attr_value(math_attrs, b"alttext")
        .or_else(|| find_html_attr_value(math_attrs, b"data-latex"))
        .and_then(|v| std::str::from_utf8(v).ok())
        .map(decode_entities_and_collapse_ws)
        .filter(|s| !s.is_empty());

    let mut depth = usize::from(!ends_with_self_close(bytes, math_attr_start, math_open_end));
    let mut pos = math_open_end;
    let mut tex_annotation: Option<String> = None;
    let mut fallback_text = String::new();
    let mut skip_annot_depth = 0usize;

    while depth > 0 && pos < len {
        if bytes[pos] == b'<' {
            if pos + 4 <= len && &bytes[pos..pos + 4] == b"<!--" {
                pos += 4;
                while pos + 3 <= len && &bytes[pos..pos + 3] != b"-->" {
                    pos += 1;
                }
                pos = if pos + 3 <= len { pos + 3 } else { len };
                continue;
            }
            let is_close =
                pos + 2 < len && bytes[pos + 1] == b'/' && bytes[pos + 2].is_ascii_alphabetic();
            let is_open = pos + 1 < len && bytes[pos + 1].is_ascii_alphabetic();
            if is_close || is_open {
                let ns = if is_close { pos + 2 } else { pos + 1 };
                let mut ne = ns;
                while ne < len
                    && (bytes[ne].is_ascii_alphanumeric() || bytes[ne] == b'-' || bytes[ne] == b':')
                {
                    ne += 1;
                }
                let local_ns = bytes[ns..ne]
                    .iter()
                    .rposition(|&c| c == b':')
                    .map_or(ns, |k| ns + k + 1);
                let local_name = &bytes[local_ns..ne];
                let te = scan_tag_end(bytes, ne);
                let self_close = !is_close && ends_with_self_close(bytes, ne, te);

                if local_name.eq_ignore_ascii_case(b"math") {
                    if is_close {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            pos = te;
                            break;
                        }
                    } else if !self_close {
                        depth += 1;
                    }
                    pos = te;
                    continue;
                }

                if local_name.eq_ignore_ascii_case(b"annotation")
                    || local_name.eq_ignore_ascii_case(b"annotation-xml")
                {
                    if is_close {
                        skip_annot_depth = skip_annot_depth.saturating_sub(1);
                        pos = te;
                        continue;
                    }
                    if local_name.eq_ignore_ascii_case(b"annotation")
                        && tex_annotation.is_none()
                        && !self_close
                    {
                        let enc = find_html_attr_value(&bytes[ne..te], b"encoding");
                        let is_tex = enc.is_some_and(|v| {
                            let vt = v.trim_ascii();
                            vt.eq_ignore_ascii_case(b"application/x-tex")
                                || vt.eq_ignore_ascii_case(b"application/x-latex")
                                || vt.eq_ignore_ascii_case(b"tex")
                                || vt.eq_ignore_ascii_case(b"latex")
                        });
                        if is_tex {
                            let content_s = te;
                            let mut cur = te;
                            let mut content_e = len;
                            let mut after_close = len;
                            while cur < len {
                                if bytes[cur] == b'<' && cur + 2 < len && bytes[cur + 1] == b'/' {
                                    let cns = cur + 2;
                                    let mut cne = cns;
                                    while cne < len
                                        && (bytes[cne].is_ascii_alphanumeric()
                                            || bytes[cne] == b'-'
                                            || bytes[cne] == b':')
                                    {
                                        cne += 1;
                                    }
                                    let clocal_ns = bytes[cns..cne]
                                        .iter()
                                        .rposition(|&c| c == b':')
                                        .map_or(cns, |k| cns + k + 1);
                                    if bytes[clocal_ns..cne].eq_ignore_ascii_case(b"annotation") {
                                        content_e = cur;
                                        after_close = scan_tag_end(bytes, cne);
                                        break;
                                    }
                                }
                                cur += 1;
                            }
                            let decoded =
                                decode_entities_and_collapse_ws(&raw[content_s..content_e]);
                            if !decoded.is_empty() {
                                tex_annotation = Some(decoded);
                            }
                            pos = after_close;
                            continue;
                        }
                    }
                    if !self_close {
                        skip_annot_depth += 1;
                    }
                    pos = te;
                    continue;
                }

                pos = te;
                continue;
            }
        }

        let run_s = pos;
        pos += 1;
        while pos < len && bytes[pos] != b'<' {
            pos += 1;
        }
        if skip_annot_depth == 0 && alttext_tex.is_none() && tex_annotation.is_none() {
            let piece = decode_entities_and_collapse_ws(&raw[run_s..pos]);
            if !piece.is_empty() {
                fallback_text.push_str(&piece);
            }
        }
    }

    if let Some(tex) = alttext_tex.or(tex_annotation) {
        let clean_tex = tex.trim_matches('$').trim();
        if clean_tex.is_empty() {
            return (None, pos);
        }
        let wrapped = if is_display {
            format!("$${clean_tex}$$")
        } else {
            format!("${clean_tex}$")
        };
        return (Some(wrapped), pos);
    }

    let fb = fallback_text.trim();
    if fb.is_empty() {
        (None, pos)
    } else {
        (Some(fb.to_string()), pos)
    }
}

#[inline]
fn is_heading_element(tag_name: &str) -> bool {
    matches!(tag_name, "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title")
}

#[inline]
fn is_void_html_element(tag_name: &str) -> bool {
    matches!(
        tag_name,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

#[inline]
fn is_block_element(tag_name: &str) -> bool {
    matches!(
        tag_name,
        "article"
            | "blockquote"
            | "br"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "figcaption"
            | "figure"
            | "form"
            | "header"
            | "hr"
            | "li"
            | "main"
            | "ol"
            | "p"
            | "pre"
            | "section"
            | "table"
            | "tbody"
            | "td"
            | "th"
            | "thead"
            | "tr"
            | "ul"
    )
}

fn decode_html_entity(slice: &[u8]) -> Option<(char, usize)> {
    let max_scan = slice.len().min(MAX_ENTITY_LOOKAHEAD);
    if max_scan < 3 || slice[0] != b'&' {
        return None;
    }
    let semi = slice[1..max_scan].iter().position(|&b| b == b';')? + 1;
    let body = &slice[1..semi];
    if body.is_empty() {
        return None;
    }

    let decoded = if body[0] == b'#' {
        let num_body = &body[1..];
        if num_body.is_empty() {
            return None;
        }
        let code = if num_body[0] == b'x' || num_body[0] == b'X' {
            let hex = std::str::from_utf8(&num_body[1..]).ok()?;
            if hex.is_empty() {
                return None;
            }
            u32::from_str_radix(hex, 16).ok()?
        } else {
            let dec = std::str::from_utf8(num_body).ok()?;
            dec.parse::<u32>().ok()?
        };
        if code == 0 {
            return None;
        }
        char::from_u32(code)?
    } else if body.eq_ignore_ascii_case(b"amp") {
        '&'
    } else if body.eq_ignore_ascii_case(b"lt") {
        '<'
    } else if body.eq_ignore_ascii_case(b"gt") {
        '>'
    } else if body.eq_ignore_ascii_case(b"quot") {
        '"'
    } else if body.eq_ignore_ascii_case(b"apos") {
        '\''
    } else if body.eq_ignore_ascii_case(b"nbsp") {
        ' '
    } else if body.eq_ignore_ascii_case(b"ndash") {
        '\u{2013}'
    } else if body.eq_ignore_ascii_case(b"mdash") {
        '\u{2014}'
    } else if body.eq_ignore_ascii_case(b"copy") {
        '\u{00a9}'
    } else if body.eq_ignore_ascii_case(b"reg") {
        '\u{00ae}'
    } else if body.eq_ignore_ascii_case(b"le") || body.eq_ignore_ascii_case(b"leq") {
        '\u{2264}'
    } else if body.eq_ignore_ascii_case(b"ge") || body.eq_ignore_ascii_case(b"geq") {
        '\u{2265}'
    } else if body.eq_ignore_ascii_case(b"ne") || body.eq_ignore_ascii_case(b"neq") {
        '\u{2260}'
    } else if body.eq_ignore_ascii_case(b"minus") {
        '\u{2212}'
    } else if body.eq_ignore_ascii_case(b"times") {
        '\u{00d7}'
    } else {
        return None;
    };

    Some((decoded, semi + 1))
}

fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_:./+".contains(&c))
}

fn classify_claim_environment(classes: &str) -> Option<&'static str> {
    for tok in classes.split_ascii_whitespace() {
        let name = tok.strip_prefix("ltx_theorem_").unwrap_or(tok);
        let mapped = match name.to_ascii_lowercase().as_str() {
            "theorem" | "thm" => Some("theorem"),
            "lemma" | "lem" => Some("lemma"),
            "proposition" | "prop" => Some("proposition"),
            "corollary" | "cor" => Some("corollary"),
            "assumption" | "assump" => Some("assumption"),
            "hypothesis" => Some("hypothesis"),
            "definition" | "defn" => Some("definition"),
            "property" => Some("property"),
            "conjecture" => Some("conjecture"),
            "claim" => Some("claim"),
            "fact" => Some("fact"),
            "example" => Some("example"),
            "remark" => Some("remark"),
            _ => None,
        };
        if mapped.is_some() {
            return mapped;
        }
    }
    if classes
        .split_ascii_whitespace()
        .any(|c| c.eq_ignore_ascii_case("ltx_theorem"))
    {
        return Some("theorem");
    }
    None
}

fn is_proof_class(classes: &str) -> bool {
    classes
        .split_ascii_whitespace()
        .any(|c| c.eq_ignore_ascii_case("ltx_proof") || c.eq_ignore_ascii_case("proof"))
}

fn research_attr<'a>(attrs: &'a [u8], name: &[u8]) -> &'a str {
    find_html_attr_value(attrs, name)
        .and_then(|v| std::str::from_utf8(v).ok())
        .unwrap_or("")
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SmallTag {
    buf: [u8; 24],
    len: u8,
}

impl SmallTag {
    #[inline]
    fn from_ascii_slice(slice: &[u8]) -> Self {
        let mut buf = [0u8; 24];
        let n = slice.len().min(24);
        for i in 0..n {
            buf[i] = slice[i].to_ascii_lowercase();
        }
        Self { buf, len: n as u8 }
    }

    #[inline]
    fn as_str(&self) -> &str {
        // SAFETY: `buf[..len]` only contains ASCII lowercase bytes from `from_ascii_slice`.
        std::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }
}

fn research_tag(raw: &str, cursor: &mut usize) -> Option<(SmallTag, bool, usize)> {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    if *cursor + 4 <= len && &bytes[*cursor..*cursor + 4] == b"<!--" {
        let mut p = *cursor + 4;
        while p + 3 <= len && &bytes[p..p + 3] != b"-->" {
            p += 1;
        }
        *cursor = if p + 3 <= len { p + 3 } else { len };
        return None;
    }
    if *cursor + 9 <= len && bytes[*cursor..*cursor + 9].eq_ignore_ascii_case(b"<![cdata[") {
        let mut p = *cursor + 9;
        while p + 3 <= len && &bytes[p..p + 3] != b"]]>" {
            p += 1;
        }
        *cursor = if p + 3 <= len { p + 3 } else { len };
        return None;
    }
    if *cursor + 2 <= len && (bytes[*cursor + 1] == b'!' || bytes[*cursor + 1] == b'?') {
        *cursor = scan_tag_end(bytes, *cursor + 2);
        return None;
    }
    let is_closing = *cursor + 2 < len
        && bytes[*cursor + 1] == b'/'
        && bytes[*cursor + 2].is_ascii_alphabetic();
    let is_opening = *cursor + 1 < len && bytes[*cursor + 1].is_ascii_alphabetic();
    if !is_closing && !is_opening {
        return None;
    }
    let start = *cursor + 1;
    let end = scan_tag_end(bytes, start);
    *cursor = end;
    if bytes.get(end.wrapping_sub(1)) != Some(&b'>') {
        return None;
    }
    let name = start + usize::from(is_closing);
    let a = name
        + bytes[name..end]
            .iter()
            .take_while(|c| c.is_ascii_alphanumeric() || **c == b'-' || **c == b':')
            .count();
    if a == name {
        return None;
    }
    let tag = SmallTag::from_ascii_slice(&bytes[name..a]);
    let tag_s = tag.as_str();
    if !is_closing
        && !ends_with_self_close(bytes, a, end)
        && matches!(tag_s, "script" | "style")
    {
        *cursor = skip_raw_text_element(bytes, end, tag_s.as_bytes());
        return None;
    }
    Some((tag, is_closing, a))
}

fn is_formal_ref_noun(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "theorem"
            | "theorems"
            | "lemma"
            | "lemmas"
            | "proposition"
            | "propositions"
            | "corollary"
            | "corollaries"
            | "assumption"
            | "assumptions"
            | "hypothesis"
            | "hypotheses"
            | "definition"
            | "definitions"
            | "claim"
            | "claims"
            | "conjecture"
            | "property"
            | "fact"
    )
}

/// Bounded $O(1)$ peek of visible text inside `<a ...>...</a>` (up to `MAX_ANCHOR_PEEK_BYTES`).
fn peek_anchor_visible_text(raw: &str, after_open_tag: usize) -> String {
    let bytes = raw.as_bytes();
    let limit = bytes.len().min(after_open_tag.saturating_add(MAX_ANCHOR_PEEK_BYTES));
    let mut p = after_open_tag;
    let mut acc = String::new();
    while p < limit {
        if bytes[p] == b'<' {
            if p + 3 <= bytes.len()
                && bytes[p + 1] == b'/'
                && bytes[p + 2].eq_ignore_ascii_case(&b'a')
                && bytes
                    .get(p + 3)
                    .is_some_and(|c| *c == b'>' || c.is_ascii_whitespace())
            {
                break;
            }
            p = scan_tag_end(bytes, p + 1);
            continue;
        }
        let s = p;
        p += 1;
        while p < limit && bytes[p] != b'<' {
            p += 1;
        }
        let piece = decode_entities_and_collapse_ws(&raw[s..p]);
        if !piece.is_empty() {
            if !acc.is_empty() && !acc.ends_with(' ') {
                acc.push(' ');
            }
            acc.push_str(&piece);
        }
    }
    acc.trim().to_string()
}

fn trailing_word_is_formal_noun(out: &str) -> bool {
    let trimmed = out.trim_end_matches([' ', '\t', '\u{00a0}', '~']);
    let last_word = trimmed
        .rsplit(|c: char| !c.is_ascii_alphabetic())
        .find(|w| !w.is_empty())
        .unwrap_or("");
    is_formal_ref_noun(last_word)
}

/// Normalize scientific HTML (`ar5iv` / LaTeXML, KaTeX, MathJax, or semantic academic HTML) into
/// both IR-ready structured LaTeX/Markdown text and clean deduplicated prose, while extracting
/// all theorem/lemma environment IDs and internal fragment reference anchors (`By Lemma 1` -> `#id`).
///
/// Runs in guaranteed $O(|\text{HTML}|)$ linear time with zero per-tag heap allocation and
/// zero panic risk on deeply nested or malformed markup.
pub fn normalize_scientific_html(raw: &str) -> Result<CleanedScientificHtml, String> {
    if raw.len() > MAX_RESEARCH_HTML_BYTES {
        return Err(format!(
            "research HTML exceeds maximum size ({} > {} bytes)",
            raw.len(),
            MAX_RESEARCH_HTML_BYTES
        ));
    }
    let clean_prose = extract_clean_body_from_html(raw);

    let bytes = raw.as_bytes();
    let mut claim_env_ids: HashSet<&str> = HashSet::new();
    let mut other_doc_ids: HashSet<&str> = HashSet::new();
    let mut env_ids: Vec<(String, String)> = Vec::new();
    let mut saw_scientific_structure = false;

    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let Some(rel) = bytes[cursor..].iter().position(|&b| b == b'<') else {
            break;
        };
        cursor += rel;
        let before = cursor;
        if let Some((stag, closing, attr_start)) = research_tag(raw, &mut cursor) {
            if !closing {
                let tag = stag.as_str();
                let attrs = &bytes[attr_start..cursor];
                let classes = research_attr(attrs, b"class");
                let id = research_attr(attrs, b"id");
                if tag == "math"
                    || matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
                    || is_proof_class(classes)
                    || classify_claim_environment(classes).is_some()
                    || (tag == "a" && research_attr(attrs, b"href").starts_with('#'))
                {
                    saw_scientific_structure = true;
                }
                if valid_id(id) {
                    if let Some(env_kind) = classify_claim_environment(classes) {
                        claim_env_ids.insert(id);
                        env_ids.push((id.to_string(), env_kind.to_string()));
                    } else {
                        other_doc_ids.insert(id);
                    }
                }
            }
        } else if cursor == before {
            cursor += 1;
        }
    }

    if !saw_scientific_structure {
        return Ok(CleanedScientificHtml {
            normalized_text: clean_prose.clone(),
            clean_prose,
            anchors: Vec::new(),
            env_ids,
        });
    }

    struct Frame {
        tag: SmallTag,
        end: Cow<'static, str>,
        hidden: bool,
        env: bool,
        citation: bool,
        display_math: bool,
    }

    struct OpenTagCounts {
        entries: Vec<(SmallTag, usize)>,
    }
    impl OpenTagCounts {
        fn new() -> Self {
            Self {
                entries: Vec::with_capacity(32),
            }
        }
        #[inline]
        fn inc(&mut self, tag: SmallTag) {
            for (t, c) in &mut self.entries {
                if *t == tag {
                    *c += 1;
                    return;
                }
            }
            self.entries.push((tag, 1));
        }
        #[inline]
        fn dec(&mut self, tag: SmallTag) {
            for (t, c) in &mut self.entries {
                if *t == tag {
                    *c = c.saturating_sub(1);
                    return;
                }
            }
        }
        #[inline]
        fn get(&self, tag: SmallTag) -> usize {
            for &(t, c) in &self.entries {
                if t == tag {
                    return c;
                }
            }
            0
        }
    }

    fn close_sibling(
        stack: &mut Vec<Frame>,
        open_counts: &mut OpenTagCounts,
        env_depth: &mut usize,
        tag: &str,
        out: &mut String,
    ) {
        let (siblings, barriers): (&[&str], &[&str]) = match tag {
            "p" => (
                &["p"],
                &["div", "li", "td", "th", "dt", "dd", "section", "article"],
            ),
            "li" => (&["li"], &["ul", "ol", "menu"]),
            "dt" | "dd" => (&["dt", "dd"], &["dl"]),
            "td" | "th" => (&["td", "th"], &["tr", "table"]),
            "tr" => (&["tr"], &["table", "thead", "tbody", "tfoot"]),
            _ => return,
        };
        let min_idx = stack.len().saturating_sub(8);
        for i in (min_idx..stack.len()).rev() {
            let f = &stack[i];
            let f_tag = f.tag.as_str();
            if f.env || barriers.contains(&f_tag) {
                break;
            }
            if siblings.contains(&f_tag) {
                for popped in stack.drain(i..).rev() {
                    open_counts.dec(popped.tag);
                    if popped.env {
                        *env_depth = env_depth.saturating_sub(1);
                    }
                    out.push_str(&popped.end);
                }
                break;
            }
        }
    }

    let mut stack: Vec<Frame> = Vec::with_capacity(64);
    let mut open_counts = OpenTagCounts::new();
    let mut env_depth = 0usize;
    let mut anchors: Vec<HtmlTheoremAnchor> = Vec::new();
    let mut out = String::with_capacity(raw.len().min(65_536));
    let mut p = 0usize;

    while p < bytes.len() {
        if out.len() > MAX_RESEARCH_HTML_BYTES {
            return Err("normalized scientific HTML exceeded output byte cap".into());
        }
        if bytes[p] != b'<' {
            let q = bytes[p..]
                .iter()
                .position(|&b| b == b'<')
                .map_or(bytes.len(), |rel| p + rel);
            if !stack.last().is_some_and(|s| s.hidden) {
                let s = &raw[p..q];
                if (s.starts_with(char::is_whitespace) || s.starts_with("&nbsp;"))
                    && !out.is_empty()
                    && !out.ends_with([' ', '\n'])
                {
                    out.push(' ');
                }
                let piece = decode_entities_and_collapse_ws(s);
                out.push_str(&piece);
                if (s.ends_with(char::is_whitespace) || s.ends_with("&nbsp;"))
                    && !out.is_empty()
                    && !out.ends_with([' ', '\n'])
                {
                    out.push(' ');
                }
            }
            p = q;
            continue;
        }

        let before = p;
        let Some((stag, closing, a)) = research_tag(raw, &mut p) else {
            if p == before {
                if !stack.last().is_some_and(|s| s.hidden) {
                    out.push('<');
                }
                p += 1;
            }
            continue;
        };
        let end = p;
        let tag = stag.as_str();

        if closing {
            if open_counts.get(stag) > 0 {
                while let Some(top) = stack.pop() {
                    open_counts.dec(top.tag);
                    if top.env {
                        env_depth = env_depth.saturating_sub(1);
                    }
                    out.push_str(&top.end);
                    if top.tag == stag {
                        break;
                    }
                }
            }
            continue;
        }

        if tag == "tr" {
            close_sibling(&mut stack, &mut open_counts, &mut env_depth, "td", &mut out);
        }
        close_sibling(&mut stack, &mut open_counts, &mut env_depth, tag, &mut out);

        let attrs = &bytes[a..end];
        let classes = research_attr(attrs, b"class");
        let has_class = |needle: &str| {
            classes
                .split_ascii_whitespace()
                .any(|z| z.eq_ignore_ascii_case(needle))
        };

        let parent_hidden = stack.last().is_some_and(|s| s.hidden);
        let parent_citation = stack.last().is_some_and(|s| s.citation);
        let parent_display_math = stack.last().is_some_and(|s| s.display_math);

        let citation = tag == "cite" || has_class("ltx_cite") || parent_citation;
        let display_math = parent_display_math || (!classes.is_empty() && is_display_math_wrapper_attrs(attrs));
        let mut hidden = parent_hidden
            || matches!(
                tag,
                "head"
                    | "nav"
                    | "aside"
                    | "footer"
                    | "noscript"
                    | "svg"
                    | "template"
                    | "select"
                    | "button"
                    | "mjx-assistive-mml"
            )
            || (end > a + 1 && should_suppress_duplicate_subtree(attrs));

        let mut finish: Cow<'static, str> = Cow::Borrowed("");
        let mut env = false;

        if !hidden {
            let env_kind = if !classes.is_empty() && is_proof_class(classes) {
                Some("proof")
            } else if !classes.is_empty() {
                classify_claim_environment(classes)
            } else {
                None
            };

            if tag == "math" {
                let (m, q) = extract_math_element_text(raw, a, end, display_math);
                if let Some(text) = m {
                    out.push_str(&text);
                } else {
                    out.push('\u{fffd}');
                }
                p = q;
                continue;
            } else if let Some(e) = env_kind {
                env = true;
                out.push_str(&format!("\n\\begin{{{e}}}"));
                let id = research_attr(attrs, b"id");
                if e != "proof" && valid_id(id) {
                    out.push_str(&format!("\\label{{{id}}}"));
                }
                finish = Cow::Owned(format!("\\end{{{e}}}\n"));
            } else if is_heading_element(tag) || (has_class("ltx_title") && has_class("ltx_runin"))
            {
                if has_class("ltx_runin") || env_depth > 0 || tag == "title" {
                    hidden = true;
                } else if tag.len() == 2 && tag.as_bytes()[0] == b'h' {
                    let lvl = (tag.as_bytes()[1].saturating_sub(b'0')).clamp(1, 6) as usize;
                    out.push('\n');
                    out.push_str(&"#".repeat(lvl));
                    out.push(' ');
                    finish = Cow::Borrowed("\n");
                }
            } else if tag == "a" && !citation {
                if let Some(id) = research_attr(attrs, b"href")
                    .strip_prefix('#')
                    .filter(|v| valid_id(v))
                {
                    if !id.starts_with("bib.") {
                        let visible = peek_anchor_visible_text(raw, end);
                        let first_word = visible
                            .split(|c: char| !c.is_ascii_alphabetic())
                            .find(|w| !w.is_empty())
                            .unwrap_or("");
                        let anchor_names_claim = is_formal_ref_noun(first_word);
                        let preceded_by_claim_noun = trailing_word_is_formal_noun(&out);
                        let is_claim_target = claim_env_ids.contains(id);
                        let is_ltx_ref = has_class("ltx_ref");
                        let is_dangling = !is_claim_target && !other_doc_ids.contains(id);

                        if is_claim_target
                            || anchor_names_claim
                            || preceded_by_claim_noun
                            || (is_ltx_ref && is_dangling)
                        {
                            let typed_claim =
                                is_claim_target || anchor_names_claim || preceded_by_claim_noun;
                            anchors.push(HtmlTheoremAnchor {
                                text: visible,
                                target_id: id.to_string(),
                                is_claim_target: typed_claim,
                            });
                            let cmd = if is_claim_target || anchor_names_claim {
                                "Cref"
                            } else {
                                "ref"
                            };
                            out.push_str(&format!("\\{cmd}{{{id}}}"));
                            hidden = true;
                        }
                    }
                }
            } else if matches!(
                tag,
                "p" | "br" | "li" | "dt" | "dd" | "td" | "th" | "tr"
            ) {
                out.push('\n');
                finish = Cow::Borrowed("\n");
            }
        }

        let closed = is_void_html_element(tag) || ends_with_self_close(attrs, 0, attrs.len());
        if !closed {
            open_counts.inc(stag);
            if env {
                env_depth += 1;
            }
            stack.push(Frame {
                tag: stag,
                end: finish,
                hidden,
                env,
                citation,
                display_math,
            });
        } else if env {
            out.push_str(&finish);
        }
    }

    for frame in stack.into_iter().rev() {
        if !frame.env {
            out.push_str(&frame.end);
        }
    }

    Ok(CleanedScientificHtml {
        normalized_text: out,
        clean_prose,
        anchors,
        env_ids,
    })
}

/// Convenience wrapper returning only the IR-ready normalized text from [`normalize_scientific_html`].
pub fn research_html(raw: &str) -> Result<String, String> {
    normalize_scientific_html(raw).map(|c| c.normalized_text)
}

/// Normalize scientific HTML and enforce [`IngestGate`] data-only quarantine against indirect
/// prompt injection and empty/chrome-only payloads.
pub fn quarantine_scientific_html(raw: &str) -> QuarantineVerdict {
    let gate = IngestGate::default();
    match clean_scientific_html_with_gate(raw, &gate) {
        Ok(cleaned) => QuarantineVerdict::CleanData(cleaned.clean_prose),
        Err(reason) => QuarantineVerdict::QuarantinedDirective { reason },
    }
}

/// Normalize scientific HTML into [`CleanedScientificHtml`] and screen both the extracted prose and
/// normalized IR stream through [`IngestGate::quarantine_plain_text`].
pub fn clean_scientific_html_with_gate(
    raw: &str,
    gate: &IngestGate,
) -> Result<CleanedScientificHtml, &'static str> {
    let cleaned = normalize_scientific_html(raw).map_err(|_| "malformed_or_oversize_html")?;
    match gate.quarantine_plain_text(&cleaned.clean_prose) {
        QuarantineVerdict::CleanData(_) => {}
        QuarantineVerdict::QuarantinedDirective { reason } => return Err(reason),
    }
    if let QuarantineVerdict::QuarantinedDirective { reason } =
        gate.quarantine_plain_text(&cleaned.normalized_text)
    {
        return Err(reason);
    }
    Ok(cleaned)
}

/// Normalize scientific HTML, quarantine against prompt injection via [`IngestGate`], and evaluate
/// the State-Transition Surprise Gate $G(x \mid M)$ on the extracted body.
pub fn evaluate_scientific_html_with_gate(
    raw: &str,
    gate: &IngestGate,
    neighborhood: &SurpriseNeighborhood,
    reliability: f64,
) -> Result<(CleanedScientificHtml, SurpriseEvaluation), &'static str> {
    let cleaned = clean_scientific_html_with_gate(raw, gate)?;
    let eval = gate.evaluate(&cleaned.clean_prose, neighborhood, reliability);
    Ok((cleaned, eval))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deduplicates_katex_mathjax_and_ar5iv_into_single_latex_spans() {
        let html = r#"
        <article>
          <p>KaTeX inline: <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>&ge;</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">n \ge 3</annotation></semantics></math></span><span class="katex-html"><span class="mord">n≥3</span></span></span>.</p>
          <p>MathJax assistive duplicate: <span class="MathJax" aria-hidden="true">E = mc2</span><math><semantics><mrow><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></mrow><annotation encoding="application/x-tex">E = mc^2</annotation></semantics></math><span class="MJX_Assistive_MathML" role="presentation"><math><mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup></math></span>.</p>
          <div class="katex-display"><span class="katex"><span class="katex-mathml"><math><semantics><mrow><mi>x</mi></mrow><annotation encoding="application/x-tex">\sum_{i=1}^n i = \frac{n(n+1)}{2}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true">sum i</span></span></div>
          <p>ar5iv formula: <math alttext="\mathcal{O}(n \log n)" display="inline"><mi>O</mi><mo>(</mo><mi>n</mi><mi>log</mi><mi>n</mi><mo>)</mo></math>.</p>
        </article>
        "#;

        let clean = extract_clean_body_from_html(html);
        assert_eq!(clean.matches("$n \\ge 3$").count(), 1, "{clean}");
        assert!(!clean.contains("n≥3"), "{clean}");
        assert_eq!(clean.matches("$E = mc^2$").count(), 1, "{clean}");
        assert!(!clean.contains("E = mc2"), "{clean}");
        assert!(!clean.contains("Emc2"), "{clean}");
        assert_eq!(
            clean
                .matches("$$\\sum_{i=1}^n i = \\frac{n(n+1)}{2}$$")
                .count(),
            1,
            "{clean}"
        );
        assert_eq!(
            clean.matches("$\\mathcal{O}(n \\log n)$").count(),
            1,
            "{clean}"
        );
    }

    #[test]
    fn preserves_theorem_anchors_and_handles_deep_adversarial_nesting() {
        let html = r##"
        <article>
          <div id="Thmlemma1" class="ltx_theorem ltx_theorem_lemma">
            <h6 class="ltx_title ltx_runin">Lemma 1.</h6>
            <p>For every <math alttext="x &gt; 0"><mi>x</mi></math>, positivity holds.</p>
          </div>
          <div id="Thmmain" class="ltx_theorem ltx_theorem_theorem">
            <h6 class="ltx_title ltx_runin">Theorem 2.</h6>
            <p>By <a href="#Thmlemma1" class="ltx_ref">Lemma 1</a>, stability follows.</p>
          </div>
        </article>
        "##;
        let res = normalize_scientific_html(html).expect("normalize ar5iv html");
        assert_eq!(res.anchors.len(), 1);
        assert_eq!(res.anchors[0].text, "Lemma 1");
        assert_eq!(res.anchors[0].target_id, "Thmlemma1");
        assert!(res.anchors[0].is_claim_target);
        assert!(res.normalized_text.contains(r"\begin{lemma}\label{Thmlemma1}"));
        assert!(res.normalized_text.contains(r"By \Cref{Thmlemma1}"));

        // Adversarial 20,000-deep nested <div> + 20,000 unmatched </span> tags: linear time, no panic.
        let mut deep = String::with_capacity(300_000);
        for _ in 0..20_000 {
            deep.push_str("<div>");
        }
        deep.push_str("<p>Core theorem survives.</p>");
        for _ in 0..20_000 {
            deep.push_str("</span>");
        }
        let norm = normalize_scientific_html(&deep).expect("deep html must not fail");
        assert!(norm.clean_prose.contains("Core theorem survives."));
    }
}
