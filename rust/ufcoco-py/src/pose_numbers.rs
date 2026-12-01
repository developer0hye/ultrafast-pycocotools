//! Flat coordinate decoding for JSON spans already validated by serde_json.
//!
//! Keep the general serde visitor as a fallback. These paths only recognize
//! finite numbers and booleans; anything else returns `false`/`None` so the
//! caller re-parses the span with serde and reports serde's error.

/// Exact binary64 powers of ten (`10^0..=10^22`). Every entry is exact in IEEE
/// 754 `f64` (`5^22 < 2^53`), so `mantissa as f64 / POW10[k]` for an exact
/// integer `mantissa <= 2^53` performs a single correctly rounded division and
/// is bit-identical to `str::parse::<f64>` (Clinger 1990).
const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

#[inline(always)]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

#[inline(always)]
fn trim_ws(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if is_ws(b) {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if is_ws(b) {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline(always)]
fn skip_ws_idx(s: &[u8], mut p: usize) -> usize {
    let len = s.len();
    if p < len && s[p] == b' ' {
        p += 1;
        if p < len && !is_ws(s[p]) {
            return p;
        }
    }
    while p < len && is_ws(s[p]) {
        p += 1;
    }
    p
}

/// Fast single-pass Clinger decimal parser starting at `bytes[start]`.
///
/// Splits integer and fractional digit loops to avoid per-digit branches.
/// Returns `Some((value, end))` when the token is a plain JSON decimal with at
/// most 18 digits, `mantissa <= 2^53`, and ends at EOF, `,`, `]`, `}`, or JSON
/// whitespace. Returns `None` for exponents, longer numbers, booleans, or
/// malformed tokens so the caller can fall back.
#[inline(always)]
pub(crate) fn scan_clinger_at(bytes: &[u8], start: usize) -> Option<(f64, usize)> {
    let len = bytes.len();
    if start >= len {
        return None;
    }
    let b0 = bytes[start];
    let neg = b0 == b'-';
    let mut i = if neg { start + 1 } else { start };
    if i >= len {
        return None;
    }
    let d0 = bytes[i].wrapping_sub(b'0');
    if d0 >= 10 {
        return None;
    }
    let mut mantissa = u64::from(d0);
    let i_start = i;
    i += 1;
    if d0 == 0 {
        if i < len && bytes[i].is_ascii_digit() {
            return None;
        }
    } else {
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d < 10 {
                mantissa = mantissa.wrapping_mul(10).wrapping_add(u64::from(d));
                i += 1;
            } else {
                break;
            }
        }
    }
    let int_digits = i - i_start;
    let mut frac_digits = 0usize;
    if i < len && bytes[i] == b'.' {
        i += 1;
        let f_start = i;
        while i < len {
            let d = bytes[i].wrapping_sub(b'0');
            if d < 10 {
                mantissa = mantissa.wrapping_mul(10).wrapping_add(u64::from(d));
                i += 1;
            } else {
                break;
            }
        }
        frac_digits = i - f_start;
        if frac_digits == 0 {
            return None;
        }
    }
    if i < len && !matches!(bytes[i], b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t') {
        return None;
    }
    if int_digits + frac_digits > 18 || mantissa > (1u64 << 53) {
        return None;
    }
    let v = if frac_digits == 0 {
        mantissa as f64
    } else {
        mantissa as f64 / POW10[frac_digits]
    };
    Some((if neg { -v } else { v }, i))
}

/// Parse a JSON number token into `f64`, bit-identical to `serde_json` with
/// `float_roundtrip` and `str::parse::<f64>`.
#[inline]
pub(crate) fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    if let Some((v, end)) = scan_clinger_at(bytes, 0) {
        if end == bytes.len() {
            return Some(v);
        }
    }
    if !matches!(bytes.first(), Some(b'-' | b'0'..=b'9')) {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

#[inline(always)]
fn parse_coord_slow(inner: &[u8], start: usize, allow_rbracket: bool) -> Option<(f64, usize)> {
    let len = inner.len();
    let mut p = start;
    while p < len {
        let b = inner[p];
        if b == b',' || is_ws(b) || (allow_rbracket && b == b']') {
            break;
        }
        p += 1;
    }
    let tok = &inner[start..p];
    let val = match tok {
        b"true" => 1.0,
        b"false" => 0.0,
        _ => parse_f64_fast(tok)?,
    };
    Some((val, p))
}

#[inline(always)]
fn skip_validated_number(inner: &[u8], start: usize) -> Option<usize> {
    let len = inner.len();
    if start >= len {
        return None;
    }
    let b0 = inner[start];
    if b0.is_ascii_digit() || b0 == b'-' {
        let mut p = start + 1;
        let mut has_special = false;
        while p < len {
            let b = inner[p];
            if b == b',' || is_ws(b) {
                break;
            }
            if !b.is_ascii_digit() && b != b'.' {
                has_special = true;
            }
            p += 1;
        }
        let tok = &inner[start..p];
        if has_special || tok.len() > 300 {
            parse_f64_fast(tok)?;
        }
        Some(p)
    } else {
        let mut p = start;
        while p < len && inner[p] != b',' && !is_ws(inner[p]) {
            p += 1;
        }
        match &inner[start..p] {
            b"true" | b"false" => Some(p),
            _ => None,
        }
    }
}

pub(crate) fn decode(raw: &[u8], destination: &mut [f64], joints: usize) -> bool {
    if !destination.is_empty() && destination.len() != joints * 2 {
        return false;
    }
    let raw = trim_ws(raw);
    let Some(inner) = raw.strip_prefix(b"[").and_then(|s| s.strip_suffix(b"]")) else {
        return false;
    };
    if destination.is_empty() && !inner.is_empty() {
        // The enclosing JSON is already valid. A flat list containing only
        // plain decimal numbers cannot overflow f64 if each token is short.
        // A comma per complete 128-byte block bounds each token to 255 bytes.
        // Other forms use the normal decoder, including exponent overflows.
        let mut commas = 0;
        let mut plain = true;
        for block in inner.chunks(128) {
            let mut separators = 0;
            for &b in block {
                separators += usize::from(b == b',');
                plain &= matches!(
                    b,
                    b'0'..=b'9' | b'.' | b'-' | b',' | b' ' | b'\t' | b'\r' | b'\n'
                );
            }
            plain &= block.len() < 128 || separators > 0;
            commas += separators;
        }
        if plain && commas + 1 == joints * 3 {
            return true;
        }
    }
    let len = inner.len();
    let mut p = skip_ws_idx(inner, 0);

    if !destination.is_empty() {
        for (j, pair) in destination.chunks_exact_mut(2).enumerate() {
            if p >= len {
                return false;
            }
            let (x, next) = match scan_clinger_at(inner, p) {
                Some(v) => v,
                None => match parse_coord_slow(inner, p, false) {
                    Some(v) => v,
                    None => return false,
                },
            };
            pair[0] = x;
            p = skip_ws_idx(inner, next);
            if p >= len || inner[p] != b',' {
                return false;
            }
            p = skip_ws_idx(inner, p + 1);
            if p >= len {
                return false;
            }
            let (y, next) = match scan_clinger_at(inner, p) {
                Some(v) => v,
                None => match parse_coord_slow(inner, p, false) {
                    Some(v) => v,
                    None => return false,
                },
            };
            pair[1] = y;
            p = skip_ws_idx(inner, next);
            if p >= len || inner[p] != b',' {
                return false;
            }
            p = skip_ws_idx(inner, p + 1);
            let Some(next) = skip_validated_number(inner, p) else {
                return false;
            };
            p = skip_ws_idx(inner, next);
            if p < len {
                if inner[p] != b',' {
                    return false;
                }
                p = skip_ws_idx(inner, p + 1);
            } else {
                return j + 1 == joints;
            }
        }
        return false;
    }

    let limit = joints * 3;
    let mut component = 0usize;
    while component < limit {
        let Some(next) = skip_validated_number(inner, p) else {
            return false;
        };
        component += 1;
        p = skip_ws_idx(inner, next);
        if p == len {
            return component == limit;
        }
        if inner[p] != b',' {
            return false;
        }
        p = skip_ws_idx(inner, p + 1);
    }
    false
}

/// Polygon rings `[[x, y, ...], ...]` into caller-owned flat coordinate and
/// ring-end buffers, with the same values as the serde `Coordinate` visitor.
/// Returns `false` when `raw` is not a plain polygon list (leaving the
/// decision to serde).
pub(crate) fn decode_polygons_into(
    raw: &[u8],
    coords: &mut Vec<f64>,
    ends: &mut Vec<u32>,
) -> bool {
    // Compressed mask objects frequently contain long ASCII counts strings.
    // They go to the RLE parser without a polygon scan.
    if raw.first() == Some(&b'{') {
        return false;
    }
    let bytes = trim_ws(raw);
    let Some(inner) = bytes.strip_prefix(b"[").and_then(|s| s.strip_suffix(b"]")) else {
        return false;
    };
    coords.clear();
    ends.clear();
    let len = inner.len();
    let mut p = skip_ws_idx(inner, 0);
    while p < len {
        if inner[p] != b'[' {
            return false;
        }
        p = skip_ws_idx(inner, p + 1);
        if p < len && inner[p] == b']' {
            p += 1;
        } else {
            loop {
                if p >= len {
                    return false;
                }
                let (val, next) = match scan_clinger_at(inner, p) {
                    Some(v) => v,
                    None => match parse_coord_slow(inner, p, true) {
                        Some(v) => v,
                        None => return false,
                    },
                };
                coords.push(val);
                p = skip_ws_idx(inner, next);
                if p >= len {
                    return false;
                }
                if inner[p] == b',' {
                    p = skip_ws_idx(inner, p + 1);
                } else if inner[p] == b']' {
                    p += 1;
                    break;
                } else {
                    return false;
                }
            }
        }
        let Ok(end_u32) = u32::try_from(coords.len()) else {
            return false;
        };
        ends.push(end_u32);
        p = skip_ws_idx(inner, p);
        if p < len {
            if inner[p] != b',' {
                return false;
            }
            p = skip_ws_idx(inner, p + 1);
            if p >= len {
                return false;
            }
        }
    }
    true
}

/// Polygon rings `[[x, y, ...], ...]` into flat coordinates and ring ends,
/// with the same values as the serde `Coordinate` visitor. `None` means
/// "not a plain polygon list" and leaves the decision to serde.
#[allow(dead_code)]
pub(crate) fn decode_polygons(raw: &[u8]) -> Option<(Vec<f64>, Vec<u32>)> {
    let mut coords = Vec::new();
    let mut ends = Vec::new();
    decode_polygons_into(raw, &mut coords, &mut ends).then_some((coords, ends))
}
