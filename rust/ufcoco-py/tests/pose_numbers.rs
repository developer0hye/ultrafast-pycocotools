// The decoder is pure Rust. Exercise it without loading or exporting Python APIs.
#[path = "../src/pose_numbers.rs"]
mod pose_numbers;

fn check(token: &str) {
    let raw = format!("[ {token},\t{token},\ntrue ]");
    let reference: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
    let expected = reference[0].as_f64().unwrap();
    let mut actual = [0.0; 2];
    assert!(
        pose_numbers::decode(raw.as_bytes(), &mut actual, 1),
        "{token}"
    );
    assert_eq!(actual[0].to_bits(), expected.to_bits(), "{token}");
    assert_eq!(actual[1].to_bits(), expected.to_bits(), "{token}");
    assert!(
        pose_numbers::decode(raw.as_bytes(), &mut [], 1),
        "discarded {token}"
    );
}

#[test]
fn decimal_boundaries_and_integer_casts_match_serde_bits() {
    for token in [
        "0",
        "-0",
        "0.0",
        "-0.0",
        "-0e0",
        "32002.703",
        "0.1",
        "9007199254740991",
        "9007199254740993",
        "-9007199254740993",
        "9223372036854775807",
        "-9223372036854775808",
        "-9223372036854775809",
        "18446744073709551615",
        "18446744073709551616",
        "1.7976931348623157e308",
        "-1.7976931348623157e308",
        "5e-324",
        "2.2250738585072014e-308",
        "2.2250738585072012e-308",
        "1e-400",
        "-1e-400",
        "0.1000000000000000055511151231257827021181583404541015625",
        "100000000000000000000000000000000000000000000000001",
    ] {
        check(token);
    }
}

#[test]
fn seeded_float_and_decimal_corpus_matches_serde_bits() {
    let mut state = 0x123456789abcdef0u64;
    for _ in 0..100_000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let value = f64::from_bits(state);
        if value.is_finite() {
            check(&format!("{value:?}"));
        }
        // Also test decimal strings that were not produced by formatting an f64.
        let coefficient = state % 1_000_000_000_000_000_000;
        let exponent = (state >> 48) as i32 % 600 - 320;
        check(&format!("{coefficient}e{exponent}"));
    }
}

#[test]
fn booleans_visibility_and_fallbacks() {
    let mut xy = [0.0; 4];
    assert!(pose_numbers::decode(
        b"[true,false,0.1,1,2,false]",
        &mut xy,
        2
    ));
    assert_eq!(xy, [1.0, 0.0, 1.0, 2.0]);
    for raw in [
        b"[1,2]".as_slice(),
        b"[1,2,3,4]",
        b"[1,2,null]",
        b"[1,2,\"3\"]",
        b"[1,2,[]]",
        b"[1,2,{}]",
        b"[1,2,1e400]",
        b"null",
        b"[]",
    ] {
        assert!(!pose_numbers::decode(raw, &mut [0.0; 2], 1), "{raw:?}");
        assert!(!pose_numbers::decode(raw, &mut [], 1), "discarded {raw:?}");
    }
}

#[test]
fn unused_plain_decimals_are_bounded_and_still_type_checked() {
    for width in [299, 300, 301, 308, 309, 400] {
        let token = "9".repeat(width);
        let raw = format!("[1,2,{token}]");
        let valid = serde_json::from_str::<serde_json::Value>(&raw).is_ok();
        assert_eq!(pose_numbers::decode(raw.as_bytes(), &mut [], 1), valid);
        assert_eq!(
            pose_numbers::decode(raw.as_bytes(), &mut [0.0; 2], 1),
            valid
        );
    }
    for raw in [
        b"[1,2,1e+309]".as_slice(),
        b"[1,2,-1E309]",
        b"[1,2,\"3,4\"]",
        b"[1,[2,3],4]",
        b"[1,2,{\"3\":4}]",
    ] {
        assert!(!pose_numbers::decode(raw, &mut [], 1));
    }
}

#[test]
fn discarded_pose_blocks_still_check_arity_types_and_overflow() {
    let start = vec!["12.345"; 50].join(", ");
    for (last, valid) in [
        ("0.1", true),
        ("-3.5E-4", true),
        ("false", true),
        ("1e400", false),
        ("null", false),
        ("[1,2]", false),
        ("1,2", false),
        ("\"1,2\"", false),
    ] {
        let raw = format!("[{start}, {last}]");
        assert_eq!(pose_numbers::decode(raw.as_bytes(), &mut [], 17), valid);
    }
    let huge = format!("[{start}, {}]", "9".repeat(309));
    assert!(!pose_numbers::decode(huge.as_bytes(), &mut [], 17));
}

fn serde_polygons(raw: &str) -> (Vec<f64>, Vec<u32>) {
    let rings: Vec<Vec<f64>> = serde_json::from_str(raw).unwrap();
    let mut coords = Vec::new();
    let mut ends = Vec::new();
    for ring in rings {
        coords.extend(ring);
        ends.push(coords.len() as u32);
    }
    (coords, ends)
}

#[test]
fn polygons_match_serde_bits() {
    for raw in [
        "[]",
        " [ ] ",
        "[[]]",
        "[[1, 2, 3, 4, 5, 6]]",
        "[[1.5,2.25,3e2,-0,-0.0,32002.703],[ 9007199254740993 , 0.1 ]]",
        "[\n[ 18446744073709551616,\t-9223372036854775809 ]\n,[1,2]]",
        "[[1,2],[],[3,4]]",
    ] {
        let (expected_coords, expected_ends) = serde_polygons(raw);
        let (coords, ends) = pose_numbers::decode_polygons(raw.as_bytes()).expect(raw);
        assert_eq!(ends, expected_ends, "{raw}");
        assert_eq!(coords.len(), expected_coords.len(), "{raw}");
        for (a, b) in coords.iter().zip(&expected_coords) {
            assert_eq!(a.to_bits(), b.to_bits(), "{raw}");
        }
    }
    assert_eq!(
        pose_numbers::decode_polygons(b"[[true, false]]"),
        Some((vec![1.0, 0.0], vec![2]))
    );
}

#[test]
fn polygons_defer_everything_else_to_serde() {
    for raw in [
        "{}",
        "[1, 2]",
        "[[1, [2]]]",
        "[[1, \"2\"]]",
        "[[1, null]]",
        "[[1, 2],]",
        "[[1, 2] [3]]",
        "[[1e400]]",
        "[[1, 2]] x",
    ] {
        assert!(
            pose_numbers::decode_polygons(raw.as_bytes()).is_none(),
            "{raw}"
        );
    }
}

#[test]
fn eisel_lemire_high_precision_and_leading_zero_decimals_match_serde_bits() {
    let cases = [
        // 16-19 significant digits with leading fractional zeros (LVIS/YOLO scores & coords).
        "0.0006349004106596112",
        "0.00000000000012345678901234567",
        "-0.000012345678901234567",
        "123.4567890123456789",
        "639.9999999999999",
        "0.1234567890123456789",
        "0.99999999999999994",
        "0.99999999999999995",
        "9007199254740992.5",
        "9007199254740993.0",
        "9007199254740993.25",
        "18446744073709551.5",
        // Halfway / near-halfway tie-to-even boundaries.
        "0.500000000000000055511151231257827021181583404541015625",
        "1.00000000000000011102230246251565404236316680908203125",
        "0.0000000000000000000001",
    ];
    let payload = format!(
        "[{}]",
        cases
            .iter()
            .map(|c| format!("{c}, {c}, 0.9999999999999999"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let expected: Vec<f64> = serde_json::from_str(&payload).unwrap();
    let joints = cases.len();
    let mut actual = vec![0.0; joints * 2];
    assert!(pose_numbers::decode(
        payload.as_bytes(),
        &mut actual,
        joints
    ));
    for j in 0..joints {
        assert_eq!(
            actual[j * 2].to_bits(),
            expected[j * 3].to_bits(),
            "case {}",
            cases[j]
        );
        assert_eq!(
            actual[j * 2 + 1].to_bits(),
            expected[j * 3 + 1].to_bits(),
            "case {}",
            cases[j]
        );
    }
    // Pure integers > 2^53 must NOT be accepted by `scan_clinger_at` so
    // `BboxNumber`'s strict 2^53 integer bound stays enforced by serde_json.
    for huge_int in ["9007199254740993", "-9007199254740993", "999999999999999999"] {
        assert!(
            pose_numbers::scan_clinger_at(huge_int.as_bytes(), 0).is_none(),
            "scan_clinger_at should defer pure integer > 2^53: {huge_int}"
        );
    }
}

#[test]
fn swar_count_leading_digits_and_decode_gt_are_exact() {
    // Verify `count_leading_digits` for every byte 0..=255 at every lane 0..8.
    for lane in 0..8usize {
        for byte in 0u8..=255u8 {
            let mut buf = [b'7'; 8];
            buf[lane] = byte;
            let expected = if byte.is_ascii_digit() { 8 } else { lane };
            let got = pose_numbers::count_leading_digits(u64::from_le_bytes(buf));
            assert_eq!(got, expected, "lane={lane} byte={byte:#x}");
        }
    }
    // Verify `decode_gt` matches `serde_json` for coordinates and `v > 0.0` flags.
    let payload = "[0, 0, 0, 251, 312, 2, 565.9924926757812, 68.13778686523438, 1.0, -3.5, 0.0006349004106596112, -0.0, 12.25, 34.75, true, 5, 6, false]";
    let expected_vals: Vec<serde_json::Value> = serde_json::from_str(payload).unwrap();
    let joints = expected_vals.len() / 3;
    let mut xy = vec![0.0; joints * 2];
    let mut vis = vec![false; joints];
    assert!(pose_numbers::decode_gt(
        payload.as_bytes(),
        &mut xy,
        &mut vis,
        joints
    ));
    let as_f64 = |v: &serde_json::Value| match v {
        serde_json::Value::Number(n) => n.as_f64().unwrap(),
        serde_json::Value::Bool(b) => u8::from(*b) as f64,
        _ => panic!("unexpected value"),
    };
    for j in 0..joints {
        assert_eq!(xy[j * 2].to_bits(), as_f64(&expected_vals[j * 3]).to_bits());
        assert_eq!(
            xy[j * 2 + 1].to_bits(),
            as_f64(&expected_vals[j * 3 + 1]).to_bits()
        );
        assert_eq!(vis[j], as_f64(&expected_vals[j * 3 + 2]) > 0.0);
    }
    // Arity mismatch / bad token must return false so caller falls back to serde.
    assert!(!pose_numbers::decode_gt(
        b"[1, 2, 3, 4]",
        &mut vec![0.0; 2],
        &mut vec![false; 1],
        1
    ));
    assert!(!pose_numbers::decode_gt(
        b"[1, 2, null]",
        &mut vec![0.0; 2],
        &mut vec![false; 1],
        1
    ));
}

#[test]
fn simd_plain_number_array_scanner_matches_rfc8259_at_all_alignments() {
    let suffix = ", \"score\": 0.99, \"extra\": [1.2.3, 00]}          ";
    let valid_cases: &[(&str, u16)] = &[
        ("[]", 0),
        ("[0]", 1),
        ("[1]", 1),
        ("[0.0]", 1),
        ("[0.00]", 1),
        ("[10]", 1),
        ("[1000.0001]", 1),
        ("[0, 0, 0]", 3),
        ("[0,0,0]", 3),
        ("[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]", 8),
        ("[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0]", 10),
        ("[1234567890123450]", 1),
        ("[1234567890123456, 0, 0.5, 100.00]", 4),
        (
            "[565.9924926757812, 68.13778686523438, 0.6566145420074463, 0, 0.0006349004106596112, 1.0]",
            6,
        ),
    ];
    for &(arr, expected_count) in valid_cases {
        for pad in 0..16 {
            let mut buf = vec![b' '; pad];
            buf.extend_from_slice(arr.as_bytes());
            buf.extend_from_slice(suffix.as_bytes());
            let got = pose_numbers::scan_plain_number_array_simd(&buf, pad);
            #[cfg(any(
                all(target_arch = "aarch64", target_endian = "little"),
                target_arch = "x86_64"
            ))]
            assert_eq!(
                got,
                Some((pad + arr.len(), expected_count)),
                "valid case {arr} at pad={pad}"
            );
            #[cfg(not(any(
                all(target_arch = "aarch64", target_endian = "little"),
                target_arch = "x86_64"
            )))]
            assert_eq!(got, None);
        }
    }

    // Long 51-element pose-like array spanning ~15 64-byte SIMD chunks.
    let mut pose_arr = String::from("[");
    for j in 0..17 {
        if j > 0 {
            pose_arr.push_str(", ");
        }
        pose_arr.push_str(&format!(
            "{}.{j:013}, {}.{j:013}, 0.65661454200744{:02}",
            100 + j * 17,
            200 + j * 13,
            j
        ));
    }
    pose_arr.push(']');
    for pad in 0..16 {
        let mut buf = vec![b' '; pad];
        buf.extend_from_slice(pose_arr.as_bytes());
        buf.extend_from_slice(suffix.as_bytes());
        let got = pose_numbers::scan_plain_number_array_simd(&buf, pad);
        #[cfg(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        ))]
        assert_eq!(got, Some((pad + pose_arr.len(), 51)), "pose pad={pad}");
        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        assert_eq!(got, None);
    }

    // Invalid JSON or non-plain numbers must NEVER be accepted by SIMD scanner.
    let long_260 = format!("[{}]", "9".repeat(260));
    let long_256_second = format!("[1, {}]", "9".repeat(256));
    let rejected: Vec<&[u8]> = vec![
        b"[00]",
        b"[01]",
        b"[1, 00]",
        b"[1,00]",
        b"[1, 01.5]",
        b"[0.5, 00.5]",
        b"[123456789012, 00]",
        b"[1234567890123, 00]",
        b"[12345678901234, 00]",
        b"[123456789012345, 00]",
        b"[1.2.3]",
        b"[1..2]",
        b"[0.1, 2.3.4]",
        b"[1.23456789012345.6]",
        b"[1.234567890123456.7]",
        b"[0.1, 0.2.3, 0.4]",
        b"[.5]",
        b"[5.]",
        b"[1, .5]",
        b"[1, 5.]",
        b"[1., 2]",
        b"[1.2, 3., 4]",
        b"[,]",
        b"[1,]",
        b"[1, ]",
        b"[1,,2]",
        b"[1, ,2]",
        b"[1,  2]",
        b"[ 1, 2]",
        b"[1, 2 ]",
        b"[1 2]",
        b"[1 ,2]",
        b"[-1, 2]",
        b"[1, -0.5]",
        b"[1e5, 2]",
        b"[1E-5, 2]",
        b"[1,\n2]",
        b"[1,\t2]",
        b"[true]",
        b"[null]",
        b"[\"1\"]",
        b"[[1]]",
        b"[1, a]",
        b"[1, \xff]",
        long_260.as_bytes(),
        long_256_second.as_bytes(),
    ];
    for raw in rejected {
        for pad in 0..16 {
            let mut buf = vec![b' '; pad];
            buf.extend_from_slice(raw);
            buf.extend_from_slice(suffix.as_bytes());
            assert_eq!(
                pose_numbers::scan_plain_number_array_simd(&buf, pad),
                None,
                "must reject {:?} at pad={pad}",
                String::from_utf8_lossy(raw)
            );
        }
    }

    // Verify 64-byte chunk boundary crossings for leading zero, double dot,
    // and exact 255 vs 256 byte token length limits.
    for lead_len in [61usize, 62, 63, 64, 65] {
        let prefix_digits = "1".repeat(lead_len);
        // Leading zero crossing 64-byte boundary: `[111...1, 00]` / `[111...1,00]`.
        for bad in [
            format!("[{prefix_digits}, 00]"),
            format!("[{prefix_digits},00]"),
            format!("[{prefix_digits}.123.4]"),
            format!("[{prefix_digits}..5]"),
            format!("[{prefix_digits},  2]"),
            format!("[{prefix_digits}.]"),
        ] {
            let mut buf = bad.into_bytes();
            buf.extend_from_slice(suffix.as_bytes());
            assert_eq!(
                pose_numbers::scan_plain_number_array_simd(&buf, 0),
                None,
                "64B boundary rejection failed for lead_len={lead_len}"
            );
        }
        // Valid 64-byte boundary crossing: `[111...1, 0.5, 0]`.
        let good = format!("[{prefix_digits}, 0.5, 0]");
        let mut buf = good.as_bytes().to_vec();
        buf.extend_from_slice(suffix.as_bytes());
        let got_good = pose_numbers::scan_plain_number_array_simd(&buf, 0);
        #[cfg(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        ))]
        assert_eq!(
            got_good,
            Some((good.len(), 3)),
            "64B boundary valid failed for lead_len={lead_len}"
        );
        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        assert_eq!(got_good, None);
    }
    // Exact 255-byte token accepted, 256-byte token deferred to scalar,
    // including when the 256th byte lands inside the closing 16-byte chunk.
    for (prefix, max_digits) in [("[", 255usize), ("[1,", 255), ("[1, ", 254)] {
        let ok_str = format!("{prefix}{}]", "9".repeat(max_digits));
        let mut ok_buf = ok_str.as_bytes().to_vec();
        ok_buf.extend_from_slice(suffix.as_bytes());
        let got_ok = pose_numbers::scan_plain_number_array_simd(&ok_buf, 0);
        let expected_cnt = if prefix == "[" { 1 } else { 2 };
        #[cfg(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        ))]
        assert_eq!(got_ok, Some((ok_str.len(), expected_cnt)), "prefix={prefix}");
        #[cfg(not(any(
            all(target_arch = "aarch64", target_endian = "little"),
            target_arch = "x86_64"
        )))]
        assert_eq!(got_ok, None);

        let over_str = format!("{prefix}{}]", "9".repeat(max_digits + 1));
        let mut over_buf = over_str.as_bytes().to_vec();
        over_buf.extend_from_slice(suffix.as_bytes());
        assert_eq!(
            pose_numbers::scan_plain_number_array_simd(&over_buf, 0),
            None,
            "must defer >255B span for prefix={prefix}"
        );
    }

    // Verify `decode_verified_plain` matches `serde_json` bit-for-bit, including
    // 16+ fractional digits (exercises the `n2 == 8` guard in debug builds) and
    // pose-shaped tokens that exercise Eisel-Lemire's `(hi & 0x1ff) == 0x1ff`
    // second-multiply refinement step.
    let expected: Vec<f64> = serde_json::from_str(&pose_arr).unwrap();
    let mut actual = vec![0.0; 34];
    assert!(pose_numbers::decode_verified_plain(
        pose_arr.as_bytes(),
        &mut actual,
        17
    ));
    for j in 0..17 {
        assert_eq!(actual[j * 2].to_bits(), expected[j * 3].to_bits());
        assert_eq!(actual[j * 2 + 1].to_bits(), expected[j * 3 + 1].to_bits());
    }
    let hard_verified = "[0,1.25,0.5,1234.5678901234567890,0.0006349004106596112,0.9999999999999999,2441.52950567117,2746.661093606441,0.5,1694.01680073,2362.47307328590,0.5,3917.3805485675,2949.68637927236,0.5]";
    let exp_c: Vec<f64> = serde_json::from_str(hard_verified).unwrap();
    let mut act_c = [0.0; 10];
    assert!(pose_numbers::decode_verified_plain(
        hard_verified.as_bytes(),
        &mut act_c,
        5
    ));
    for j in 0..5 {
        assert_eq!(act_c[j * 2].to_bits(), exp_c[j * 3].to_bits(), "hard x {j}");
        assert_eq!(act_c[j * 2 + 1].to_bits(), exp_c[j * 3 + 1].to_bits(), "hard y {j}");
    }

    // Seeded pose-shaped decimal corpus (`[1-9]\d{0,3}\.\d{8,15}` and `0\.\d{16,19}`)
    // covering both `scan_clinger_at` and `decode_verified_plain` against `serde_json`.
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };
    let mut xy = [0.0; 2];
    for i in 0..50_000usize {
        let a = next_u64();
        let b = next_u64();
        let tok_x = if i % 4 == 0 {
            let flen = 16 + (a as usize % 4);
            let frac = b % 10u64.pow(flen.min(18) as u32);
            format!("0.{frac:0flen$}")
        } else {
            let ip = 1 + (a % 9999);
            let flen = 8 + ((a >> 16) as usize % 8);
            let frac = b % 10u64.pow(flen as u32);
            format!("{ip}.{frac:0flen$}")
        };
        let ip2 = 1 + ((a >> 32) % 9999);
        let flen2 = 8 + ((a >> 48) as usize % 8);
        let frac2 = (b ^ a) % 10u64.pow(flen2 as u32);
        let tok_y = format!("{ip2}.{frac2:0flen2$}");
        let raw = format!("[{tok_x}, {tok_y}, 0.6566145420074463]");
        let exp: Vec<f64> = serde_json::from_str(&raw).unwrap();
        assert!(pose_numbers::decode_verified_plain(raw.as_bytes(), &mut xy, 1));
        assert_eq!(xy[0].to_bits(), exp[0].to_bits(), "pose corpus x {tok_x}");
        assert_eq!(xy[1].to_bits(), exp[1].to_bits(), "pose corpus y {tok_y}");
    }
}

#[test]
fn short_decimals_require_complete_json_tokens() {
    for n in 0..10000 {
        for token in [format!("0.{n:04}"), format!("{}.{}", n / 100, n % 100)] {
            for end in [',', ']', '}'] {
                let input = format!("!{token}{end}    ");
                let (actual, next) = pose_numbers::short_decimal(input.as_bytes(), 1).unwrap();
                assert_eq!(actual.to_bits(), token.parse::<f64>().unwrap().to_bits());
                assert_eq!(next, token.len() + 1);
            }
        }
    }
    for bad in [
        "01.23,", "1.,", ".3,", "1.2e2,", "1.2.,", "1.2a,", "1.2 ", "-0.0,",
    ] {
        let raw = format!("{bad}        ");
        assert!(pose_numbers::short_decimal(raw.as_bytes(), 0).is_none());
    }
}
