//! Issue #20: Pure-Rust RFC 2104 HMAC-SHA256 and `SignedActorToken` researcher authentication.
//!
//! Binds authenticated HTTP requests to verified `(provider, principal_id, display_handle,
//! verified_org, issued_at_unix, expires_at_unix)` identities backed by GitHub, ORCID, or
//! OpenReview profiles. Self-declared `--actor` query/header/body strings without a valid
//! `Authorization: Bearer <token>` signature (or mismatched against the signed token) are
//! strictly rejected (`401 Unauthorized` / `403 Forbidden`).

use crate::serve::bproof::{hash256, hex_decode_32, hex_encode_32, Hasher256};
use crate::serve::{parse_json, JsonVal};
use std::collections::BTreeMap;
use std::fmt;

/// SHA-256 internal compression block length in bytes (RFC 2104 `B = 64`).
pub const HMAC_SHA256_BLOCK_BYTES: usize = 64;

/// Maximum clock skew tolerated on `issued_at_unix` relative to `now_unix` (60 seconds).
pub const MAX_ISSUED_AT_FUTURE_SKEW_SECS: u64 = 60;

/// Token wire format version prefix.
pub const SIGNED_ACTOR_TOKEN_PREFIX: &str = "bg1";

/// Maximum accepted raw `SignedActorToken` length in bytes.
pub const MAX_ACTOR_TOKEN_BYTES: usize = 4096;

/// Compute RFC 2104 HMAC-SHA256 over `message` with `key` using [`Hasher256`].
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; HMAC_SHA256_BLOCK_BYTES];
    if key.len() > HMAC_SHA256_BLOCK_BYTES {
        let hashed = hash256(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut k_ipad = [0x36u8; HMAC_SHA256_BLOCK_BYTES];
    let mut k_opad = [0x5cu8; HMAC_SHA256_BLOCK_BYTES];
    for i in 0..HMAC_SHA256_BLOCK_BYTES {
        k_ipad[i] ^= k_block[i];
        k_opad[i] ^= k_block[i];
    }

    let mut inner = Hasher256::new();
    inner.update(&k_ipad);
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Hasher256::new();
    outer.update(&k_opad);
    outer.update(&inner_digest);
    outer.finalize()
}

/// Constant-time 32-byte MAC/digest equality check immune to early-exit timing leaks.
#[inline]
pub fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= std::hint::black_box(a[i] ^ b[i]);
    }
    std::hint::black_box(diff) == 0
}

/// Verify an RFC 2104 HMAC-SHA256 tag in constant time.
#[inline]
pub fn verify_hmac_sha256(key: &[u8], message: &[u8], expected_tag: &[u8; 32]) -> bool {
    let computed = hmac_sha256(key, message);
    ct_eq_32(&computed, expected_tag)
}

/// Supported academic / developer identity providers for hosted researcher authentication.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuthProvider {
    GitHub,
    Orcid,
    OpenReview,
}

impl AuthProvider {
    pub fn as_str(&self) -> &'static str {
        match self {
            AuthProvider::GitHub => "github",
            AuthProvider::Orcid => "orcid",
            AuthProvider::OpenReview => "openreview",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("github") {
            Some(AuthProvider::GitHub)
        } else if trimmed.eq_ignore_ascii_case("orcid") {
            Some(AuthProvider::Orcid)
        } else if trimmed.eq_ignore_ascii_case("openreview") {
            Some(AuthProvider::OpenReview)
        } else {
            None
        }
    }
}

impl fmt::Display for AuthProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Verified researcher identity claims extracted from a [`SignedActorToken`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActorClaims {
    pub provider: AuthProvider,
    pub principal_id: String,
    pub display_handle: String,
    pub verified_org: Option<String>,
    pub issued_at_unix: u64,
    pub expires_at_unix: u64,
    pub is_admin: bool,
}

impl ActorClaims {
    pub fn new(
        provider: AuthProvider,
        principal_id: impl Into<String>,
        display_handle: impl Into<String>,
        verified_org: Option<String>,
        issued_at_unix: u64,
        expires_at_unix: u64,
    ) -> Self {
        Self {
            provider,
            principal_id: principal_id.into(),
            display_handle: display_handle.into(),
            verified_org,
            issued_at_unix,
            expires_at_unix,
            is_admin: false,
        }
    }

    /// Attach or clear administrative privilege scope (required for `POST /v1/admin/receipts`).
    pub fn with_admin(mut self, is_admin: bool) -> Self {
        self.is_admin = is_admin;
        self
    }

    /// Canonical globally unique actor identifier (`"<provider>:<principal_id>"`).
    pub fn canonical_actor(&self) -> String {
        format!("{}:{}", self.provider.as_str(), self.principal_id)
    }

    pub fn to_json(&self) -> JsonVal {
        let mut map = BTreeMap::new();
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
        map.insert(
            "issued_at_unix".to_string(),
            JsonVal::UInt(self.issued_at_unix),
        );
        map.insert(
            "expires_at_unix".to_string(),
            JsonVal::UInt(self.expires_at_unix),
        );
        map.insert("is_admin".to_string(), JsonVal::Bool(self.is_admin));
        JsonVal::Obj(map)
    }

    fn validate_structural(&self) -> Result<(), AuthError> {
        let pid = self.principal_id.trim();
        if pid.is_empty() || pid.len() > 256 || pid.chars().any(char::is_control) {
            return Err(AuthError::InvalidClaims(
                "principal_id must be non-empty (<=256 bytes) without control characters"
                    .to_string(),
            ));
        }
        let handle = self.display_handle.trim();
        if handle.is_empty() || handle.len() > 128 || handle.chars().any(char::is_control) {
            return Err(AuthError::InvalidClaims(
                "display_handle must be non-empty (<=128 bytes) without control characters"
                    .to_string(),
            ));
        }
        if let Some(org) = &self.verified_org {
            if org.trim().is_empty() || org.len() > 256 || org.chars().any(char::is_control) {
                return Err(AuthError::InvalidClaims(
                    "verified_org when present must be non-empty (<=256 bytes) without control characters"
                        .to_string(),
                ));
            }
        }
        if self.expires_at_unix <= self.issued_at_unix {
            return Err(AuthError::InvalidClaims(
                "expires_at_unix must be strictly greater than issued_at_unix".to_string(),
            ));
        }
        Ok(())
    }

    fn from_json(val: &JsonVal) -> Result<Self, AuthError> {
        let provider_raw = val
            .get("provider")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| AuthError::InvalidClaims("missing 'provider'".to_string()))?;
        let provider = AuthProvider::parse(provider_raw).ok_or_else(|| {
            AuthError::InvalidClaims(format!("unsupported provider '{provider_raw}'"))
        })?;
        let principal_id = val
            .get("principal_id")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| AuthError::InvalidClaims("missing 'principal_id'".to_string()))?
            .to_string();
        let display_handle = val
            .get("display_handle")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| AuthError::InvalidClaims("missing 'display_handle'".to_string()))?
            .to_string();
        let verified_org = match val.get("verified_org") {
            None | Some(JsonVal::Null) => None,
            Some(JsonVal::Str(s)) => Some(s.clone()),
            Some(_) => {
                return Err(AuthError::InvalidClaims(
                    "'verified_org' must be string or null".to_string(),
                ))
            }
        };
        let issued_at_unix = val
            .get("issued_at_unix")
            .and_then(JsonVal::as_u64)
            .ok_or_else(|| AuthError::InvalidClaims("missing 'issued_at_unix'".to_string()))?;
        let expires_at_unix = val
            .get("expires_at_unix")
            .and_then(JsonVal::as_u64)
            .ok_or_else(|| AuthError::InvalidClaims("missing 'expires_at_unix'".to_string()))?;
        let is_admin = match val.get("is_admin") {
            None | Some(JsonVal::Null) => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                AuthError::InvalidClaims("'is_admin' must be boolean".to_string())
            })?,
        };
        let claims = Self {
            provider,
            principal_id,
            display_handle,
            verified_org,
            issued_at_unix,
            expires_at_unix,
            is_admin,
        };
        claims.validate_structural()?;
        Ok(claims)
    }
}

/// Authentication and authorization failures mapped directly to HTTP 401 / 403 status codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuthError {
    EmptySecretKey,
    MissingBearerToken,
    MalformedAuthorizationHeader,
    MalformedToken,
    SignatureMismatch,
    InvalidClaims(String),
    TokenExpired {
        expires_at_unix: u64,
        now_unix: u64,
    },
    TokenNotYetValid {
        issued_at_unix: u64,
        now_unix: u64,
    },
    SpoofedActor(String),
    ForbiddenScope(&'static str),
}

impl AuthError {
    pub fn http_status(&self) -> u16 {
        match self {
            AuthError::EmptySecretKey => 500,
            AuthError::MissingBearerToken
            | AuthError::MalformedAuthorizationHeader
            | AuthError::MalformedToken
            | AuthError::SignatureMismatch
            | AuthError::InvalidClaims(_)
            | AuthError::TokenExpired { .. }
            | AuthError::TokenNotYetValid { .. } => 401,
            AuthError::SpoofedActor(_) | AuthError::ForbiddenScope(_) => 403,
        }
    }

    pub fn code(&self) -> &'static str {
        match self {
            AuthError::EmptySecretKey => "empty_secret_key",
            AuthError::MissingBearerToken => "missing_bearer_token",
            AuthError::MalformedAuthorizationHeader => "malformed_authorization_header",
            AuthError::MalformedToken => "malformed_token",
            AuthError::SignatureMismatch => "invalid_hmac_signature",
            AuthError::InvalidClaims(_) => "invalid_claims",
            AuthError::TokenExpired { .. } => "token_expired",
            AuthError::TokenNotYetValid { .. } => "token_not_yet_valid",
            AuthError::SpoofedActor(_) => "spoofed_actor_forbidden",
            AuthError::ForbiddenScope(_) => "insufficient_scope",
        }
    }
}

impl fmt::Display for AuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AuthError::EmptySecretKey => write!(f, "host authentication secret key is empty"),
            AuthError::MissingBearerToken => {
                write!(f, "missing required Authorization: Bearer <token> header")
            }
            AuthError::MalformedAuthorizationHeader => {
                write!(f, "malformed Authorization header: expected 'Bearer <token>'")
            }
            AuthError::MalformedToken => write!(f, "malformed SignedActorToken wire format"),
            AuthError::SignatureMismatch => {
                write!(f, "HMAC-SHA256 token signature verification failed")
            }
            AuthError::InvalidClaims(msg) => write!(f, "invalid actor token claims: {msg}"),
            AuthError::TokenExpired {
                expires_at_unix,
                now_unix,
            } => write!(
                f,
                "actor token expired at {expires_at_unix} (now {now_unix})"
            ),
            AuthError::TokenNotYetValid {
                issued_at_unix,
                now_unix,
            } => write!(
                f,
                "actor token issued_at {issued_at_unix} is in the future (now {now_unix})"
            ),
            AuthError::SpoofedActor(msg) => write!(f, "forbidden actor spoofing attempt: {msg}"),
            AuthError::ForbiddenScope(scope) => {
                write!(f, "forbidden: token lacks required '{scope}' scope")
            }
        }
    }
}

impl std::error::Error for AuthError {}

/// HMAC-SHA256 signed `Bearer` token codec (`bg1.<claims_b64url>.<hmac_hex64>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedActorToken {
    pub claims: ActorClaims,
    pub raw: String,
}

impl SignedActorToken {
    /// Issue a signed `Bearer` token string bound to `claims` under `secret_key`.
    pub fn issue(secret_key: &[u8], claims: &ActorClaims) -> Result<Self, AuthError> {
        if secret_key.is_empty() {
            return Err(AuthError::EmptySecretKey);
        }
        claims.validate_structural()?;
        let payload_json = claims.to_json().to_json_string();
        let payload_b64 = base64url_encode(payload_json.as_bytes());
        let signing_input = format!("{SIGNED_ACTOR_TOKEN_PREFIX}.{payload_b64}");
        let mac = hmac_sha256(secret_key, signing_input.as_bytes());
        let raw = format!("{signing_input}.{}", hex_encode_32(&mac));
        Ok(Self {
            claims: claims.clone(),
            raw,
        })
    }

    /// Convenience helper returning only the encoded `Bearer` token string.
    pub fn issue_string(secret_key: &[u8], claims: &ActorClaims) -> Result<String, AuthError> {
        Ok(Self::issue(secret_key, claims)?.raw)
    }

    /// Verify a raw `bg1.<payload_b64url>.<hmac_hex64>` token against `secret_key` and `now_unix`.
    pub fn verify(
        secret_key: &[u8],
        raw_token: &str,
        now_unix: u64,
    ) -> Result<ActorClaims, AuthError> {
        if secret_key.is_empty() {
            return Err(AuthError::EmptySecretKey);
        }
        let token = raw_token.trim();
        if token.is_empty() || token.len() > MAX_ACTOR_TOKEN_BYTES {
            return Err(AuthError::MalformedToken);
        }
        let mut parts = token.split('.');
        let prefix = parts.next().ok_or(AuthError::MalformedToken)?;
        let payload_b64 = parts.next().ok_or(AuthError::MalformedToken)?;
        let sig_hex = parts.next().ok_or(AuthError::MalformedToken)?;
        if parts.next().is_some() || prefix != SIGNED_ACTOR_TOKEN_PREFIX || payload_b64.is_empty() {
            return Err(AuthError::MalformedToken);
        }

        let provided_tag = hex_decode_32(sig_hex).map_err(|_| AuthError::MalformedToken)?;
        let signing_input = format!("{prefix}.{payload_b64}");
        if !verify_hmac_sha256(secret_key, signing_input.as_bytes(), &provided_tag) {
            return Err(AuthError::SignatureMismatch);
        }

        let payload_bytes = base64url_decode(payload_b64)?;
        let payload_str =
            std::str::from_utf8(&payload_bytes).map_err(|_| AuthError::MalformedToken)?;
        let json_val =
            parse_json(payload_str).map_err(|e| AuthError::InvalidClaims(format!("json: {e}")))?;
        let claims = ActorClaims::from_json(&json_val)?;

        if claims.issued_at_unix > now_unix.saturating_add(MAX_ISSUED_AT_FUTURE_SKEW_SECS) {
            return Err(AuthError::TokenNotYetValid {
                issued_at_unix: claims.issued_at_unix,
                now_unix,
            });
        }
        if now_unix >= claims.expires_at_unix {
            return Err(AuthError::TokenExpired {
                expires_at_unix: claims.expires_at_unix,
                now_unix,
            });
        }

        Ok(claims)
    }

    /// Extract and verify `Authorization: Bearer <token>` from HTTP request headers.
    pub fn verify_authorization_header(
        secret_key: &[u8],
        auth_header: Option<&str>,
        now_unix: u64,
    ) -> Result<ActorClaims, AuthError> {
        let Some(raw) = auth_header.map(str::trim).filter(|h| !h.is_empty()) else {
            return Err(AuthError::MissingBearerToken);
        };
        let Some((scheme, rest)) = raw.split_once(char::is_whitespace) else {
            return Err(AuthError::MalformedAuthorizationHeader);
        };
        if !scheme.eq_ignore_ascii_case("bearer") {
            return Err(AuthError::MalformedAuthorizationHeader);
        }
        let token = rest.trim();
        if token.is_empty() {
            return Err(AuthError::MalformedAuthorizationHeader);
        }
        Self::verify(secret_key, token, now_unix)
    }

    /// Reject any self-declared `--actor` / `actor` / `principal_id` / `provider` query, header,
    /// or body parameters that attempt to impersonate an identity different from `claims`.
    pub fn reject_spoofed_actor_hints(
        claims: &ActorClaims,
        actor_hints: &[Option<&str>],
        declared_provider: Option<&str>,
        declared_principal: Option<&str>,
    ) -> Result<(), AuthError> {
        let canonical = claims.canonical_actor();
        for hint in actor_hints.iter().flatten() {
            let h = hint.trim();
            if h.is_empty() {
                continue;
            }
            let matches_canonical = h == canonical;
            let matches_principal = h == claims.principal_id;
            let matches_handle = h == claims.display_handle
                || h == format!("{}:{}", claims.provider.as_str(), claims.display_handle);
            if !matches_canonical && !matches_principal && !matches_handle {
                return Err(AuthError::SpoofedActor(format!(
                    "declared actor '{h}' does not match signed token identity '{canonical}'"
                )));
            }
        }

        if let Some(prov_raw) = declared_provider.map(str::trim).filter(|s| !s.is_empty()) {
            let Some(parsed) = AuthProvider::parse(prov_raw) else {
                return Err(AuthError::SpoofedActor(format!(
                    "declared provider '{prov_raw}' is invalid"
                )));
            };
            if parsed != claims.provider {
                return Err(AuthError::SpoofedActor(format!(
                    "declared provider '{}' does not match signed token provider '{}'",
                    parsed.as_str(),
                    claims.provider.as_str()
                )));
            }
        }

        if let Some(pid_raw) = declared_principal.map(str::trim).filter(|s| !s.is_empty()) {
            if pid_raw != claims.principal_id {
                return Err(AuthError::SpoofedActor(format!(
                    "declared principal_id '{pid_raw}' does not match signed token principal_id '{}'",
                    claims.principal_id
                )));
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC 4648 §5 Base64url (unpadded) codec
// ---------------------------------------------------------------------------

const B64URL_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub fn base64url_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() * 4).div_ceil(3));
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | (data[i + 2] as u32);
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = data.len() - i;
    if rem == 1 {
        let n = (data[i] as u32) << 16;
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
    } else if rem == 2 {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8);
        out.push(B64URL_ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64URL_ALPHABET[((n >> 6) & 0x3f) as usize] as char);
    }
    out
}

#[inline]
fn decode_b64url_val(b: u8) -> Option<u32> {
    match b {
        b'A'..=b'Z' => Some((b - b'A') as u32),
        b'a'..=b'z' => Some((b - b'a' + 26) as u32),
        b'0'..=b'9' => Some((b - b'0' + 52) as u32),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

pub fn base64url_decode(encoded: &str) -> Result<Vec<u8>, AuthError> {
    let bytes = encoded.as_bytes();
    if bytes.len() % 4 == 1 {
        return Err(AuthError::MalformedToken);
    }
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        let a = decode_b64url_val(bytes[i]).ok_or(AuthError::MalformedToken)?;
        let b = decode_b64url_val(bytes[i + 1]).ok_or(AuthError::MalformedToken)?;
        let c = decode_b64url_val(bytes[i + 2]).ok_or(AuthError::MalformedToken)?;
        let d = decode_b64url_val(bytes[i + 3]).ok_or(AuthError::MalformedToken)?;
        let n = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
        out.push((n & 0xff) as u8);
        i += 4;
    }
    let rem = bytes.len() - i;
    if rem == 2 {
        let a = decode_b64url_val(bytes[i]).ok_or(AuthError::MalformedToken)?;
        let b = decode_b64url_val(bytes[i + 1]).ok_or(AuthError::MalformedToken)?;
        if (b & 0x0f) != 0 {
            return Err(AuthError::MalformedToken);
        }
        let n = (a << 18) | (b << 12);
        out.push(((n >> 16) & 0xff) as u8);
    } else if rem == 3 {
        let a = decode_b64url_val(bytes[i]).ok_or(AuthError::MalformedToken)?;
        let b = decode_b64url_val(bytes[i + 1]).ok_or(AuthError::MalformedToken)?;
        let c = decode_b64url_val(bytes[i + 2]).ok_or(AuthError::MalformedToken)?;
        if (c & 0x03) != 0 {
            return Err(AuthError::MalformedToken);
        }
        let n = (a << 18) | (b << 12) | (c << 6);
        out.push(((n >> 16) & 0xff) as u8);
        out.push(((n >> 8) & 0xff) as u8);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc4231_hmac_sha256_vectors_and_constant_time_eq() {
        // RFC 4231 Test Case 1: Key = 20 bytes of 0x0b, Data = "Hi There"
        let key1 = [0x0bu8; 20];
        let mac1 = hmac_sha256(&key1, b"Hi There");
        assert_eq!(
            hex_encode_32(&mac1),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );

        // RFC 4231 Test Case 2: Key = "Jefe", Data = "what do ya want for nothing?"
        let mac2 = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_encode_32(&mac2),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );

        // RFC 4231 Test Case 6: Key = 131 bytes of 0xaa (> 64-byte block size)
        let key6 = [0xaau8; 131];
        let mac6 = hmac_sha256(
            &key6,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            hex_encode_32(&mac6),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );

        assert!(ct_eq_32(&mac2, &mac2));
        let mut flipped = mac2;
        flipped[31] ^= 0x01;
        assert!(!ct_eq_32(&mac2, &flipped));
    }

    #[test]
    fn signed_actor_token_roundtrip_expiry_tamper_and_spoof_rejection() {
        let secret = b"genius-host-test-secret-key-2026-hmac";
        let claims = ActorClaims::new(
            AuthProvider::Orcid,
            "0000-0002-1825-0097",
            "josiah_carberry",
            Some("Brown University".to_string()),
            1_700_000_000,
            1_700_003_600,
        );
        let tok = SignedActorToken::issue(secret, &claims).unwrap();
        let verified = SignedActorToken::verify_authorization_header(
            secret,
            Some(&format!("Bearer {}", tok.raw)),
            1_700_001_000,
        )
        .unwrap();
        assert_eq!(verified, claims);

        // Expired token -> 401
        let exp_err = SignedActorToken::verify(secret, &tok.raw, 1_700_003_600).unwrap_err();
        assert_eq!(exp_err.http_status(), 401);

        // Wrong secret -> 401
        let sig_err =
            SignedActorToken::verify(b"wrong-secret", &tok.raw, 1_700_001_000).unwrap_err();
        assert_eq!(sig_err, AuthError::SignatureMismatch);
        assert_eq!(sig_err.http_status(), 401);

        // Spoofed --actor hint -> 403
        let spoof = SignedActorToken::reject_spoofed_actor_hints(
            &verified,
            &[Some("github:evil_user")],
            None,
            None,
        )
        .unwrap_err();
        assert_eq!(spoof.http_status(), 403);
    }
}
