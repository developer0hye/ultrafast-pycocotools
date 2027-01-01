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

/// Rounded-up 128-bit normalized significands `(hi, lo)` and binary exponents
/// `e` of `5^-k` for `k = 0..=22` (`ceil(2^(127 - e) / 5^k)` with
/// `2^127 <= P < 2^128`; exact `2^127` for `k = 0`), used by the inline
/// Eisel-Lemire converter. Rounding up (`floor + 1`) for `k >= 1` ensures
/// exact dyadic rationals (such as float32-originated pose coordinates) carry
/// cleanly into `hi` without falling back to `str::parse::<f64>()`.
const POW5_NEG: [(u64, u64, i32); 23] = [
    (0x8000_0000_0000_0000, 0x0000_0000_0000_0000, 0),
    (0xcccc_cccc_cccc_cccc, 0xcccc_cccc_cccc_cccd, -3),
    (0xa3d7_0a3d_70a3_d70a, 0x3d70_a3d7_0a3d_70a4, -5),
    (0x8312_6e97_8d4f_df3b, 0x645a_1cac_0831_26ea, -7),
    (0xd1b7_1758_e219_652b, 0xd3c3_6113_404e_a4a9, -10),
    (0xa7c5_ac47_1b47_8423, 0x0fcf_80dc_3372_1d54, -12),
    (0x8637_bd05_af6c_69b5, 0xa63f_9a49_c2c1_b110, -14),
    (0xd6bf_94d5_e57a_42bc, 0x3d32_9076_0469_1b4d, -17),
    (0xabcc_7711_8461_cefc, 0xfdc2_0d2b_36ba_7c3e, -19),
    (0x8970_5f41_36b4_a597, 0x3168_0a88_f895_3031, -21),
    (0xdbe6_fece_bded_d5be, 0xb573_440e_5a88_4d1c, -24),
    (0xafeb_ff0b_cb24_aafe, 0xf78f_69a5_1539_d749, -26),
    (0x8cbc_cc09_6f50_88cb, 0xf93f_87b7_442e_45d4, -28),
    (0xe12e_1342_4bb4_0e13, 0x2865_a5f2_06b0_6fba, -31),
    (0xb424_dc35_095c_d80f, 0x5384_84c1_9ef3_8c95, -33),
    (0x901d_7cf7_3ab0_acd9, 0x0f9d_3701_4bf6_0a11, -35),
    (0xe695_94be_c44d_e15b, 0x4c2e_be68_7989_a9b4, -38),
    (0xb877_aa32_36a4_b449, 0x09be_feb9_fad4_87c3, -40),
    (0x9392_ee8e_921d_5d07, 0x3aff_322e_6243_9fd0, -42),
    (0xec1e_4a7d_b695_61a5, 0x2b31_e9e3_d06c_32e6, -45),
    (0xbce5_0864_9211_1aea, 0x88f4_bb1c_a6bc_f585, -47),
    (0x971d_a050_74da_7bee, 0xd3f6_fc16_ebca_5e04, -49),
    (0xf1c9_0080_baf7_2cb1, 0x5324_c68b_12dd_6339, -52),
];

const POW10_U64: [u64; 9] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
];

/// Return true iff all 8 bytes of `w` (little-endian) are ASCII digits `'0'..='9'`.
#[inline(always)]
pub(crate) fn all_8_ascii_digits(w: u64) -> bool {
    let hi = 0x8080_8080_8080_8080u64;
    let low = w.wrapping_sub(0x3030_3030_3030_3030);
    let high = w.wrapping_add(0x4646_4646_4646_4646);
    ((w | low | high) & hi) == 0
}

/// Count leading ASCII digits (`0..=8`) in little-endian 8-byte word `w`
/// without any carry/borrow between lanes (branch-free: `0u64.trailing_zeros() == 64`).
#[inline(always)]
pub(crate) fn count_leading_digits(w: u64) -> usize {
    const MASK7F: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const MASK80: u64 = 0x8080_8080_8080_8080;
    let m = w & MASK7F;
    let non_digit =
        (w | (m + 0x4646_4646_4646_4646) | !(m + 0x5050_5050_5050_5050)) & MASK80;
    (non_digit.trailing_zeros() >> 3) as usize
}

/// Convert 8 little-endian ASCII digits (already verified to be `'0'..='9'`)
/// into their `0..=99_999_999` integer value in 4 SWAR operations.
#[inline(always)]
fn parse_8_digits(w: u64) -> u64 {
    let mut v = w.wrapping_sub(0x3030_3030_3030_3030);
    v = (v.wrapping_mul(10).wrapping_add(v >> 8)) & 0x00ff_00ff_00ff_00ff;
    v = (v.wrapping_mul(100).wrapping_add(v >> 16)) & 0x0000_ffff_0000_ffff;
    (v.wrapping_mul(10_000).wrapping_add(v >> 32)) & 0x0000_0000_ffff_ffff
}

/// Convert the leading `k` (`1 <= k <= 7`) little-endian ASCII digits of `w`
/// into an integer using [`parse_8_digits`] with zero loops.
#[inline(always)]
fn parse_k_digits(w: u64, k: usize) -> u64 {
    debug_assert!((1..=7).contains(&k));
    let shift = (8 - k) * 8;
    let padded = (w << shift) | (0x3030_3030_3030_3030u64 >> (k * 8));
    parse_8_digits(padded)
}

/// Recognize a nonnegative plain decimal with at most six digits and a
/// delimiter in the same eight-byte word. Remove the point before converting
/// the digits. Both integers in the division are exactly representable.
#[inline(always)]
pub(crate) fn short_decimal(raw: &[u8], p: usize) -> Option<(f64, usize)> {
    let word = u64::from_le_bytes(raw.get(p..p + 8)?.try_into().unwrap());
    let before = count_leading_digits(word);
    if before == 0
        || before > 5
        || (before > 1 && word as u8 == b'0')
        || (word >> (before * 8)) as u8 != b'.'
    {
        return None;
    }
    let low = (1u64 << (before * 8)) - 1;
    let packed = (word & low) | ((word >> 8) & !low);
    let n = count_leading_digits(packed);
    if n <= before || n > 6 || !matches!((packed >> (8 * n)) as u8, b',' | b']' | b'}') {
        return None;
    }
    Some((
        parse_k_digits(packed, n) as f64 / POW10[n - before],
        p + n + 1,
    ))
}

/// Exact Eisel-Lemire conversion of `mantissa * 10^(-frac_digits)` for
/// `1 <= mantissa < 10^19` and `1 <= frac_digits <= 22`.
///
/// Exactness: since `P = ceil(2^(127-e)/5^k)` satisfies `m*P - m < E < m*P`
/// with `lo_p5 >= 1`, the first 128-bit product `(hi, lo) = m * hi_p5` bounds
/// `hi < E/2^128 < hi + 2`. Only `(hi & 0x1ff) == 0x1ff` can carry into bit 9;
/// refining with `m * lo_p5` yields `hi2` with `|E/2^128 - hi2| < 2^-64` when
/// `sum_lo == 0` and `hi2 < E/2^128 < hi2 + 1` otherwise. In both cases the
/// exact value cannot cross any halfway boundary unless `(mant & 1) == 1` and
/// `(hi & low_mask) == 0`, which returns `None` so the caller uses
/// `str::parse::<f64>()`.
#[inline(always)]
fn eisel_lemire_neg10(mantissa: u64, frac_digits: usize) -> Option<f64> {
    let lz = mantissa.leading_zeros();
    let m = mantissa << lz;
    let (hi_p5, lo_p5, exp_p5) = POW5_NEG[frac_digits];
    let w = (m as u128) * (hi_p5 as u128);
    let mut hi = (w >> 64) as u64;
    let lo = w as u64;
    if (hi & 0x1ff) == 0x1ff {
        let w2 = (m as u128) * (lo_p5 as u128);
        let (_, carry) = lo.overflowing_add((w2 >> 64) as u64);
        hi = hi.wrapping_add(u64::from(carry));
    }
    let upperbit = (hi >> 63) as u32;
    let shift = 9 + upperbit;
    let mut mant = hi >> shift;
    let low_mask = (1u64 << shift) - 1;
    if (mant & 1) == 1 && (hi & low_mask) == 0 {
        return None;
    }
    mant = (mant + 1) >> 1;
    let mut exp2 = 63 - (lz as i32) - (frac_digits as i32) + exp_p5 + (upperbit as i32);
    if mant == (1u64 << 53) {
        mant >>= 1;
        exp2 += 1;
    }
    let biased = exp2 + 1023;
    debug_assert!((1..=2046).contains(&biased));
    let bits = ((biased as u64) << 52) | (mant & ((1u64 << 52) - 1));
    Some(f64::from_bits(bits))
}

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

/// Fast single-pass decimal `f64` parser starting at `bytes[start]`.
///
/// Uses Clinger's single-division fast path for `mantissa <= 2^53` and inline
/// Eisel-Lemire (`u128` multiply against [`POW5_NEG`]) for 16–19 significant
/// digit fractional decimals (`frac_digits in 1..=22`), falling back to
/// `str::parse::<f64>()` on boundary/long fractional tokens without rescanning.
/// Pure integers exceeding `2^53` still return `None` so `compact::BboxNumber`
/// rejects them identically to serde.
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
    let mut sig_digits = if d0 == 0 { 0 } else { int_digits };
    let mut saw_full_word = false;
    if i < len && bytes[i] == b'.' {
        i += 1;
        let f_start = i;
        if d0 == 0 {
            while i < len && bytes[i] == b'0' {
                i += 1;
            }
        }
        let sig_f_start = i;
        // Unroll the first 8-digit SWAR check so short 2-3 digit bbox floats
        // predict false and stay in the byte loop, while 11-15 digit pose
        // floats predict true and finish in at most two SWAR steps.
        if len - i >= 8 {
            let w1 = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            if all_8_ascii_digits(w1) {
                mantissa = mantissa
                    .wrapping_mul(100_000_000)
                    .wrapping_add(parse_8_digits(w1));
                i += 8;
                saw_full_word = true;
                while len - i >= 8 {
                    let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
                    let n = count_leading_digits(w);
                    if n == 8 {
                        mantissa = mantissa
                            .wrapping_mul(100_000_000)
                            .wrapping_add(parse_8_digits(w));
                        i += 8;
                    } else {
                        if n > 0 {
                            mantissa = mantissa
                                .wrapping_mul(POW10_U64[n])
                                .wrapping_add(parse_k_digits(w, n));
                            i += n;
                        }
                        break;
                    }
                }
            }
        }
        if !saw_full_word || len - i < 8 {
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
        frac_digits = i - f_start;
        if frac_digits == 0 {
            return None;
        }
        sig_digits += i - sig_f_start;
    }
    if i < len && !matches!(bytes[i], b',' | b']' | b'}' | b' ' | b'\n' | b'\r' | b'\t') {
        return None;
    }
    if sig_digits == 0 {
        return Some((if neg { -0.0 } else { 0.0 }, i));
    }
    if sig_digits <= 19 && frac_digits <= 22 {
        if frac_digits == 0 {
            if mantissa <= (1u64 << 53) {
                let v = mantissa as f64;
                return Some((if neg { -v } else { v }, i));
            }
            // Preserve `BboxNumber` rejection of pure integers > 2^53.
            return None;
        }
        if !saw_full_word && mantissa <= (1u64 << 53) {
            let v = mantissa as f64 / POW10[frac_digits];
            return Some((if neg { -v } else { v }, i));
        }
        if let Some(v) = eisel_lemire_neg10(mantissa, frac_digits) {
            return Some((if neg { -v } else { v }, i));
        }
    }
    if frac_digits > 0 {
        // Already validated as a plain ASCII RFC 8259 fractional decimal.
        let text = std::str::from_utf8(&bytes[start..i]).ok()?;
        let val = text.parse::<f64>().ok().filter(|v| v.is_finite())?;
        return Some((val, i));
    }
    None
}

#[inline]
fn parse_f64_slow(bytes: &[u8]) -> Option<f64> {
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
        _ => parse_f64_slow(tok)?,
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
        // Visibility values in pose predictions are almost always `0.<digits>`,
        // so advancing past an immediate decimal point lets SWAR digit counting
        // consume the entire fractional tail in 1-2 words without byte loops.
        if p < len && inner[p] == b'.' {
            p += 1;
        }
        while p < len {
            if len - p >= 8 {
                let w = u64::from_le_bytes(inner[p..p + 8].try_into().unwrap());
                let n = count_leading_digits(w);
                if n > 0 {
                    p += n;
                    if n == 8 {
                        continue;
                    }
                    if p >= len {
                        break;
                    }
                }
            }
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
            parse_f64_slow(tok)?;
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

#[inline(always)]
fn advance_comma(inner: &[u8], mut p: usize) -> Option<usize> {
    let len = inner.len();
    if p + 2 <= len && inner[p] == b',' && inner[p + 1] == b' ' {
        p += 2;
        if p < len && !is_ws(inner[p]) {
            return Some(p);
        }
        return Some(skip_ws_idx(inner, p));
    }
    p = skip_ws_idx(inner, p);
    if p >= len || inner[p] != b',' {
        return None;
    }
    Some(skip_ws_idx(inner, p + 1))
}

#[inline(always)]
fn comma_mask_8(bytes: &[u8], p: usize) -> u64 {
    let w = u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
    let x = w ^ 0x2C2C_2C2C_2C2C_2C2C;
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

#[inline(always)]
fn find_comma(bytes: &[u8], mut p: usize) -> Option<usize> {
    let len = bytes.len();
    // Unroll the first three 8-byte words: pose visibility scores like
    // `0.6566145420074463` are 17-19 bytes, so words 0 and 1 predict empty
    // and word 2 predicts hit without loop-count mispredictions.
    if len - p >= 24 {
        let h0 = comma_mask_8(bytes, p);
        if h0 != 0 {
            return Some(p + (h0.trailing_zeros() >> 3) as usize);
        }
        let h1 = comma_mask_8(bytes, p + 8);
        if h1 != 0 {
            return Some(p + 8 + (h1.trailing_zeros() >> 3) as usize);
        }
        let h2 = comma_mask_8(bytes, p + 16);
        if h2 != 0 {
            return Some(p + 16 + (h2.trailing_zeros() >> 3) as usize);
        }
        p += 24;
    }
    while len - p >= 8 {
        let hit = comma_mask_8(bytes, p);
        if hit != 0 {
            return Some(p + (hit.trailing_zeros() >> 3) as usize);
        }
        p += 8;
    }
    while p < len {
        if bytes[p] == b',' {
            return Some(p);
        }
        p += 1;
    }
    None
}

/// Fast-path SWAR + Eisel-Lemire parser for verified positive pose
/// coordinates of the common form `[1-9][0-9]{0,3}\.[0-9]{8,15}`. Returns
/// `None` on integers, leading zeros, negatives, short fractions, or near-end
/// tokens so the caller uses [`scan_clinger_at`].
#[inline(always)]
fn scan_verified_pose_f64(bytes: &[u8], start: usize) -> Option<(f64, usize)> {
    let len = bytes.len();
    if len - start < 24 {
        return None;
    }
    let w0 = u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
    let b0 = w0 as u8;
    if b0 == b'0' || b0 == b'-' {
        return None;
    }
    let n_int = count_leading_digits(w0);
    if n_int == 0 || n_int > 4 || ((w0 >> (n_int * 8)) as u8) != b'.' {
        return None;
    }
    let mut mantissa = parse_k_digits(w0, n_int);
    let mut i = start + n_int + 1;
    let w1 = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
    if !all_8_ascii_digits(w1) {
        return None;
    }
    mantissa = mantissa
        .wrapping_mul(100_000_000)
        .wrapping_add(parse_8_digits(w1));
    i += 8;
    let w2 = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
    let n2 = count_leading_digits(w2);
    if n2 == 8 {
        return None;
    }
    let term = (w2 >> (n2 * 8)) as u8;
    if term != b',' && !is_ws(term) {
        return None;
    }
    if n2 > 0 {
        mantissa = mantissa
            .wrapping_mul(POW10_U64[n2])
            .wrapping_add(parse_k_digits(w2, n2));
        i += n2;
    }
    // `1 <= n_int <= 4` and `8 <= frac_digits <= 15` guarantee `sig_digits <= 19`
    // and `mantissa in [10^8, 10^19)`.
    let val = eisel_lemire_neg10(mantissa, 8 + n2)?;
    Some((val, i))
}

/// Fast-path coordinate decoder for a `"keypoints"` slice whose structure and
/// finite plain-decimal elements were already verified during `loadRes`
/// (`verified_plain_count == joints * 3`).
///
/// Still decodes every `(x, y)` coordinate bit-identically via
/// `scan_verified_pose_f64` / `scan_clinger_at` / `parse_coord_slow`, while
/// skipping the already-validated finite visibility component via a SWAR comma
/// search (and skipping the final visibility token completely).
pub(crate) fn decode_verified_plain(
    raw: &[u8],
    destination: &mut [f64],
    joints: usize,
) -> bool {
    if destination.len() != joints * 2 || joints == 0 {
        return false;
    }
    let Some(inner) = raw.strip_prefix(b"[").and_then(|s| s.strip_suffix(b"]")) else {
        return false;
    };
    let len = inner.len();
    let mut p = skip_ws_idx(inner, 0);
    for (j, pair) in destination.chunks_exact_mut(2).enumerate() {
        if p >= len {
            return false;
        }
        let (x, next) = match scan_verified_pose_f64(inner, p) {
            Some(v) => v,
            None => match scan_clinger_at(inner, p) {
                Some(v) => v,
                None => match parse_coord_slow(inner, p, false) {
                    Some(v) => v,
                    None => return false,
                },
            },
        };
        pair[0] = x;
        let Some(next_p) = advance_comma(inner, next) else {
            return false;
        };
        p = next_p;
        if p >= len {
            return false;
        }
        let (y, next) = match scan_verified_pose_f64(inner, p) {
            Some(v) => v,
            None => match scan_clinger_at(inner, p) {
                Some(v) => v,
                None => match parse_coord_slow(inner, p, false) {
                    Some(v) => v,
                    None => return false,
                },
            },
        };
        pair[1] = y;
        if j + 1 == joints {
            return true;
        }
        let Some(next_p) = advance_comma(inner, next) else {
            return false;
        };
        let Some(comma) = find_comma(inner, next_p) else {
            return false;
        };
        p = skip_ws_idx(inner, comma + 1);
    }
    false
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn pack_4x16_to_u64(
    a: std::arch::aarch64::uint8x16_t,
    b: std::arch::aarch64::uint8x16_t,
    c: std::arch::aarch64::uint8x16_t,
    d: std::arch::aarch64::uint8x16_t,
    bit_mask: std::arch::aarch64::uint8x16_t,
) -> u64 {
    use std::arch::aarch64::*;
    let t0 = vandq_u8(a, bit_mask);
    let t1 = vandq_u8(b, bit_mask);
    let t2 = vandq_u8(c, bit_mask);
    let t3 = vandq_u8(d, bit_mask);
    let p0 = vpaddq_u8(t0, t1);
    let p1 = vpaddq_u8(t2, t3);
    let q0 = vpaddq_u8(p0, p1);
    let r0 = vpaddq_u8(q0, q0);
    vgetq_lane_u64(vreinterpretq_u64_u8(r0), 0)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn extract_64_plain_masks(ptr: *const u8) -> Option<(u64, u64, u64, u64)> {
    use std::arch::aarch64::*;
    let v0 = vld1q_u8(ptr);
    let v1 = vld1q_u8(ptr.add(16));
    let v2 = vld1q_u8(ptr.add(32));
    let v3 = vld1q_u8(ptr.add(48));

    let c0 = vdupq_n_u8(b'0');
    let c9 = vdupq_n_u8(9);
    let cdot = vdupq_n_u8(b'.');
    let ccomma = vdupq_n_u8(b',');
    let cspace = vdupq_n_u8(b' ');

    let sub0 = vsubq_u8(v0, c0);
    let sub1 = vsubq_u8(v1, c0);
    let sub2 = vsubq_u8(v2, c0);
    let sub3 = vsubq_u8(v3, c0);

    let d0 = vcleq_u8(sub0, c9);
    let d1 = vcleq_u8(sub1, c9);
    let d2 = vcleq_u8(sub2, c9);
    let d3 = vcleq_u8(sub3, c9);

    let dot0 = vceqq_u8(v0, cdot);
    let dot1 = vceqq_u8(v1, cdot);
    let dot2 = vceqq_u8(v2, cdot);
    let dot3 = vceqq_u8(v3, cdot);

    let com0 = vceqq_u8(v0, ccomma);
    let com1 = vceqq_u8(v1, ccomma);
    let com2 = vceqq_u8(v2, ccomma);
    let com3 = vceqq_u8(v3, ccomma);

    let sp0 = vceqq_u8(v0, cspace);
    let sp1 = vceqq_u8(v1, cspace);
    let sp2 = vceqq_u8(v2, cspace);
    let sp3 = vceqq_u8(v3, cspace);

    let ok0 = vorrq_u8(vorrq_u8(d0, dot0), vorrq_u8(com0, sp0));
    let ok1 = vorrq_u8(vorrq_u8(d1, dot1), vorrq_u8(com1, sp1));
    let ok2 = vorrq_u8(vorrq_u8(d2, dot2), vorrq_u8(com2, sp2));
    let ok3 = vorrq_u8(vorrq_u8(d3, dot3), vorrq_u8(com3, sp3));
    let all_ok = vandq_u8(vandq_u8(ok0, ok1), vandq_u8(ok2, ok3));
    if vminvq_u8(all_ok) == 0 {
        return None;
    }

    const BITS: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];
    let bit_mask = vld1q_u8(BITS.as_ptr());

    let dot = pack_4x16_to_u64(dot0, dot1, dot2, dot3, bit_mask);
    let comma = pack_4x16_to_u64(com0, com1, com2, com3, bit_mask);
    let space = pack_4x16_to_u64(sp0, sp1, sp2, sp3, bit_mask);
    let zero = pack_4x16_to_u64(
        vceqzq_u8(sub0),
        vceqzq_u8(sub1),
        vceqzq_u8(sub2),
        vceqzq_u8(sub3),
        bit_mask,
    );
    Some((dot, comma, space, zero))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn extract_number_array_masks(ptr: *const u8) -> (u16, u16, u16, u16, u16, u16) {
    use std::arch::aarch64::*;
    let v = vld1q_u8(ptr);
    let sub0 = vsubq_u8(v, vdupq_n_u8(b'0'));
    let m_digit = vcleq_u8(sub0, vdupq_n_u8(9));
    let m_dot = vceqq_u8(v, vdupq_n_u8(b'.'));
    let m_comma = vceqq_u8(v, vdupq_n_u8(b','));
    let m_space = vceqq_u8(v, vdupq_n_u8(b' '));
    let m_zero = vceqzq_u8(sub0);
    let m_rbrack = vceqq_u8(v, vdupq_n_u8(b']'));

    const BITS: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];
    let bit_mask = vld1q_u8(BITS.as_ptr());

    let packed4 = pack_4x16_to_u64(m_digit, m_dot, m_comma, m_space, bit_mask);

    let t4 = vandq_u8(m_zero, bit_mask);
    let t5 = vandq_u8(m_rbrack, bit_mask);
    let p2 = vpaddq_u8(t4, t5);
    let q2 = vpaddq_u8(p2, p2);
    let r2 = vpaddq_u8(q2, q2);
    let packed2 = vgetq_lane_u32(vreinterpretq_u32_u8(r2), 0);

    (
        packed4 as u16,
        (packed4 >> 16) as u16,
        (packed4 >> 32) as u16,
        (packed4 >> 48) as u16,
        packed2 as u16,
        (packed2 >> 16) as u16,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn extract_64_plain_masks(ptr: *const u8) -> Option<(u64, u64, u64, u64)> {
    use std::arch::x86_64::*;
    let csub = _mm_set1_epi8((b'0'.wrapping_add(128)) as i8);
    let clt = _mm_set1_epi8(-118);
    let cdot = _mm_set1_epi8(b'.' as i8);
    let ccomma = _mm_set1_epi8(b',' as i8);
    let cspace = _mm_set1_epi8(b' ' as i8);
    let czero = _mm_set1_epi8(b'0' as i8);

    let mut dot = 0u64;
    let mut comma = 0u64;
    let mut space = 0u64;
    let mut zero = 0u64;
    for chunk in 0..4usize {
        let v = _mm_loadu_si128(ptr.add(chunk * 16) as *const __m128i);
        let d = _mm_cmpgt_epi8(clt, _mm_sub_epi8(v, csub));
        let md = _mm_cmpeq_epi8(v, cdot);
        let mc = _mm_cmpeq_epi8(v, ccomma);
        let ms = _mm_cmpeq_epi8(v, cspace);
        let ok = _mm_or_si128(_mm_or_si128(d, md), _mm_or_si128(mc, ms));
        if _mm_movemask_epi8(ok) != 0xFFFF {
            return None;
        }
        let mz = _mm_cmpeq_epi8(v, czero);
        let shift = chunk * 16;
        dot |= (_mm_movemask_epi8(md) as u16 as u64) << shift;
        comma |= (_mm_movemask_epi8(mc) as u16 as u64) << shift;
        space |= (_mm_movemask_epi8(ms) as u16 as u64) << shift;
        zero |= (_mm_movemask_epi8(mz) as u16 as u64) << shift;
    }
    Some((dot, comma, space, zero))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn extract_number_array_masks(ptr: *const u8) -> (u16, u16, u16, u16, u16, u16) {
    use std::arch::x86_64::*;
    let v = _mm_loadu_si128(ptr as *const __m128i);
    // Unsigned range `b'0'..=b'9'` via signed SSE2 compare:
    // `v.wrapping_sub(b'0' + 128) < -118i8`.
    let v_shifted = _mm_sub_epi8(v, _mm_set1_epi8((b'0'.wrapping_add(128)) as i8));
    let m_digit = _mm_cmpgt_epi8(_mm_set1_epi8(-118), v_shifted);
    let m_dot = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'.' as i8));
    let m_comma = _mm_cmpeq_epi8(v, _mm_set1_epi8(b',' as i8));
    let m_space = _mm_cmpeq_epi8(v, _mm_set1_epi8(b' ' as i8));
    let m_zero = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'0' as i8));
    let m_rbrack = _mm_cmpeq_epi8(v, _mm_set1_epi8(b']' as i8));
    (
        _mm_movemask_epi8(m_digit) as u16,
        _mm_movemask_epi8(m_dot) as u16,
        _mm_movemask_epi8(m_comma) as u16,
        _mm_movemask_epi8(m_space) as u16,
        _mm_movemask_epi8(m_zero) as u16,
        _mm_movemask_epi8(m_rbrack) as u16,
    )
}

/// Same unsigned digit test and bit numbering as the SSE2 scanner. Process
/// the two halves independently, then reuse the common JSON state machine.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn plain_masks_avx2(ptr: *const u8) -> Option<(u64, u64, u64, u64)> {
    use std::arch::x86_64::*;
    let mut bits = [0u64; 4];
    for i in 0..2 {
        let v = _mm256_loadu_si256(ptr.add(32 * i).cast());
        let shifted = _mm256_sub_epi8(v, _mm256_set1_epi8(b'0'.wrapping_add(128) as i8));
        let digit = _mm256_cmpgt_epi8(_mm256_set1_epi8(-118), shifted);
        let dot = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'.' as i8));
        let comma = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b',' as i8));
        let space = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b' ' as i8));
        let zero = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b'0' as i8));
        let ok = _mm256_or_si256(_mm256_or_si256(digit, dot), _mm256_or_si256(comma, space));
        if _mm256_movemask_epi8(ok) != -1 {
            return None;
        }
        for (slot, mask) in bits.iter_mut().zip([dot, comma, space, zero]) {
            *slot |= (_mm256_movemask_epi8(mask) as u32 as u64) << (i * 32);
        }
    }
    Some((bits[0], bits[1], bits[2], bits[3]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn scan_avx2(raw: &[u8], start: usize) -> Option<(usize, u16)> {
    scan_plain_array::<true>(raw, start)
}

/// 64-byte/16-byte SIMD RFC 8259 validator for flat JSON arrays of non-negative
/// plain decimals `[n0, n1, ...]` separated by `,` or `, `.
///
/// Exactness: assuming the caller verified `raw[start] == b'['`, returns
/// `Some((end, verified_plain_count))` only if `raw[end - 1] == b']'` and every
/// element matches `(0|[1-9][0-9]*)(\.[0-9]+)?` with inter-separator span
/// `<= 255` bytes (guaranteed finite `f64`). Returns `None` on any other syntax
/// (negatives, exponents, extra whitespace, near-EOF tails, or invalid JSON) so
/// the caller falls back to the general scalar scanner.
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
))]
#[inline]
pub(crate) fn scan_plain_number_array_simd(raw: &[u8], start: usize) -> Option<(usize, u16)> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
        // SAFETY: both target features were checked above.
        return unsafe { scan_avx2(raw, start) };
    }
    // SAFETY: the narrow variant uses only baseline instructions.
    unsafe { scan_plain_array::<false>(raw, start) }
}

#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
))]
#[inline(always)]
// SAFETY: WIDE requires AVX2 on x86-64.
unsafe fn scan_plain_array<const WIDE: bool>(raw: &[u8], start: usize) -> Option<(usize, u16)> {
    const MASK65: u128 = (1u128 << 65) - 1;
    let len = raw.len();
    let mut p = start + 1;
    if p >= len {
        return None;
    }
    if raw[p] == b']' {
        return Some((p + 1, 0));
    }
    let mut prev_digit: u64 = 0;
    let mut prev_comma: u64 = 0;
    let mut prev_space: u64 = 0;
    let mut prev_open: u64 = 1;
    let mut prev_leading_zero: u64 = 0;
    let mut in_frac = false;
    let mut commas: usize = 0;
    let mut bytes_since_comma: usize = 0;

    // Fast 64-byte main loop: runs as long as all 64 bytes belong to
    // {'0'..='9', '.', ',', ' '}. Any `]` or non-plain byte breaks to the
    // 16-byte tail loop below.
    while p + 64 <= len {
        // SAFETY: `p + 64 <= raw.len()`, so 64 bytes starting at `p` are valid.
        let masks = unsafe {
            let ptr = raw.as_ptr().add(p);
            #[cfg(target_arch = "x86_64")]
            if WIDE {
                // Only the AVX2 entry point instantiates the wide scanner.
                plain_masks_avx2(ptr)
            } else {
                extract_64_plain_masks(ptr)
            }
            #[cfg(target_arch = "aarch64")]
            extract_64_plain_masks(ptr)
        };
        let Some((dot, comma, space, zero)) = masks else {
            break;
        };
        let digit = !(dot | comma | space);
        let shifted_digit = (digit << 1) | prev_digit;
        let shifted_comma = (comma << 1) | prev_comma;
        let shifted_space = (space << 1) | prev_space;

        // Rules 2-4: `,` and `.` must follow a digit; ` ` must follow `,`.
        let bad_punct = ((comma | dot) & !shifted_digit) | (space & !shifted_comma);
        // Rule 5: a leading `0` (after `[`, `,`, or ` `) may not be followed by a digit.
        let num_start = shifted_comma | shifted_space | prev_open;
        let leading_zero = zero & num_start;
        let shifted_leading_zero = (leading_zero << 1) | prev_leading_zero;
        let bad_zero = digit & shifted_leading_zero;
        if (bad_punct | bad_zero) != 0 {
            return None;
        }

        // Rule 6: at most one `.` per number (a `,` must intervene between any two `.`).
        let dots = ((dot as u128) << 1) | u128::from(in_frac);
        let not_commas = (!((comma as u128) << 1)) & MASK65;
        let sum = dots + not_commas;
        if (sum & dots) != 0 {
            return None;
        }
        in_frac = ((sum >> 65) & 1) != 0;

        // Rule 7: every inter-separator span is <= 255 bytes (so token <= 255 bytes).
        if comma == 0 {
            bytes_since_comma += 64;
            if bytes_since_comma > 255 {
                return None;
            }
        } else {
            if bytes_since_comma + comma.trailing_zeros() as usize > 255 {
                return None;
            }
            bytes_since_comma = comma.leading_zeros() as usize;
            commas += comma.count_ones() as usize;
        }

        prev_digit = digit >> 63;
        prev_comma = comma >> 63;
        prev_space = space >> 63;
        prev_leading_zero = leading_zero >> 63;
        prev_open = 0;
        p += 64;
    }

    let mut prev_digit = prev_digit as u16;
    let mut prev_comma = prev_comma as u16;
    let mut prev_space = prev_space as u16;
    let mut prev_open = prev_open as u16;
    let mut prev_leading_zero = prev_leading_zero as u16;

    while p + 16 <= len {
        // SAFETY: `p + 16 <= raw.len()`, so 16 bytes starting at `p` are valid.
        let (mut digit, mut dot, mut comma, mut space, mut zero, rbrack) =
            unsafe { extract_number_array_masks(raw.as_ptr().add(p)) };

        let closing = rbrack != 0;
        let close_idx = if closing {
            rbrack.trailing_zeros() as usize
        } else {
            16
        };
        let active = if closing {
            (1u16 << close_idx).wrapping_sub(1)
        } else {
            0xFFFF
        };
        if closing {
            digit &= active;
            dot &= active;
            comma &= active;
            space &= active;
            zero &= active;
        }

        // Rule 1: every active byte is in {'0'..='9', '.', ',', ' '}.
        if (digit | dot | comma | space) != active {
            return None;
        }
        let shifted_digit = (digit << 1) | prev_digit;
        let shifted_comma = (comma << 1) | prev_comma;
        let shifted_space = (space << 1) | prev_space;

        // Rules 2-4: `,` and `.` must follow a digit; ` ` must follow `,`.
        let bad_punct = ((comma | dot) & !shifted_digit) | (space & !shifted_comma);
        // Rule 5: a leading `0` (after `[`, `,`, or ` `) may not be followed by a digit.
        let num_start = shifted_comma | shifted_space | prev_open;
        let leading_zero = zero & num_start;
        let shifted_leading_zero = (leading_zero << 1) | prev_leading_zero;
        let bad_zero = digit & shifted_leading_zero;
        if (bad_punct | bad_zero) != 0 {
            return None;
        }

        // Rule 6: at most one `.` per number (a `,` must intervene between any two `.`).
        let dots = ((dot as u32) << 1) | u32::from(in_frac);
        let not_commas = (!((comma as u32) << 1)) & 0x1_FFFF;
        let sum = dots + not_commas;
        if (sum & dots) != 0 {
            return None;
        }

        // Rule 7: every inter-separator span is <= 255 bytes.
        if comma == 0 {
            if closing {
                if bytes_since_comma + close_idx > 255 {
                    return None;
                }
            } else {
                bytes_since_comma += 16;
                if bytes_since_comma > 255 {
                    return None;
                }
            }
        } else {
            if bytes_since_comma + comma.trailing_zeros() as usize > 255 {
                return None;
            }
            bytes_since_comma = comma.leading_zeros() as usize;
            commas += comma.count_ones() as usize;
        }

        if closing {
            // The byte immediately before `]` must be a digit.
            if (shifted_digit & (1u16 << close_idx)) == 0 {
                return None;
            }
            let count = commas + 1;
            let verified = if count <= u16::MAX as usize {
                count as u16
            } else {
                0
            };
            return Some((p + close_idx + 1, verified));
        }

        in_frac = ((sum >> 17) & 1) != 0;
        prev_digit = digit >> 15;
        prev_comma = comma >> 15;
        prev_space = space >> 15;
        prev_leading_zero = leading_zero >> 15;
        prev_open = 0;
        p += 16;
    }
    None
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
)))]
#[inline]
pub(crate) fn scan_plain_number_array_simd(_raw: &[u8], _start: usize) -> Option<(usize, u16)> {
    None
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
            let Some(next_p) = advance_comma(inner, next) else {
                return false;
            };
            p = next_p;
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
            let Some(next_p) = advance_comma(inner, next) else {
                return false;
            };
            p = next_p;
            let Some(next) = skip_validated_number(inner, p) else {
                return false;
            };
            if j + 1 == joints {
                return skip_ws_idx(inner, next) == len;
            }
            let Some(next_p) = advance_comma(inner, next) else {
                return false;
            };
            p = next_p;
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
        if component == limit {
            return skip_ws_idx(inner, next) == len;
        }
        let Some(next_p) = advance_comma(inner, next) else {
            return false;
        };
        p = next_p;
    }
    false
}

/// Fast GT keypoint triplet decoder writing `(x, y)` pairs into `destination`
/// and `v > 0.0` flags into `visible`. Returns `false` on any unexpected token
/// or arity mismatch so the caller falls back to `serde_json`.
pub(crate) fn decode_gt(
    raw: &[u8],
    destination: &mut [f64],
    visible: &mut [bool],
    joints: usize,
) -> bool {
    if destination.len() != joints * 2 || visible.len() != joints {
        return false;
    }
    let raw = trim_ws(raw);
    let Some(inner) = raw.strip_prefix(b"[").and_then(|s| s.strip_suffix(b"]")) else {
        return false;
    };
    let len = inner.len();
    let mut p = skip_ws_idx(inner, 0);
    if joints == 0 {
        return p == len;
    }
    for (j, (pair, vis)) in destination
        .chunks_exact_mut(2)
        .zip(visible.iter_mut())
        .enumerate()
    {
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
        let Some(next_p) = advance_comma(inner, next) else {
            return false;
        };
        p = next_p;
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
        let Some(next_p) = advance_comma(inner, next) else {
            return false;
        };
        p = next_p;
        if p >= len {
            return false;
        }
        let (v, next) = match scan_clinger_at(inner, p) {
            Some(val) => val,
            None => match parse_coord_slow(inner, p, false) {
                Some(val) => val,
                None => return false,
            },
        };
        *vis = v > 0.0;
        if j + 1 == joints {
            return skip_ws_idx(inner, next) == len;
        }
        let Some(next_p) = advance_comma(inner, next) else {
            return false;
        };
        p = next_p;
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
                let fast = short_decimal(inner, p).or_else(|| scan_clinger_at(inner, p));
                let (val, next) = match fast {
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

#[cfg(all(test, target_arch = "x86_64"))]
#[test]
fn dispatched_and_baseline_scanners_agree_across_lanes() {
    let mut raw = format!("[{}0.5]", "123.456, 0.123, 9, ".repeat(16)).into_bytes();
    raw.extend_from_slice(&[b' '; 64]);
    for i in 1..=192 {
        let original = raw[i];
        for b in [b'0', b'9', b' ', b',', b'.', b'e', b']', 0x80, 0xff] {
            raw[i] = b;
            // SAFETY: the baseline variant uses SSE2 on x86-64.
            let baseline = unsafe { scan_plain_array::<false>(&raw, 0) };
            assert_eq!(scan_plain_number_array_simd(&raw, 0), baseline);
        }
        raw[i] = original;
    }
}
