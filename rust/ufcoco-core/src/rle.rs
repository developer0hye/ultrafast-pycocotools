//! Run-length-encoded binary masks.
//!
//! This is a line-by-line port of `cocoapi/common/maskApi.c`. Every routine
//! here is expected to be **bit-identical** to the C original, because the
//! numbers it produces (mask areas, IoU values) feed straight into AP and a
//! single-ULP difference can flip a greedy match and move AP in the 4th
//! decimal. Where the C code relies on a specific integer width, an
//! implementation-defined cast, or an off-by-one that looks like a bug, the
//! port reproduces it deliberately and says so in a comment.
//!
//! The one intentional deviation from the C source: `rleToString` /
//! `rleFrString` use `long`, which is 64-bit on Linux/macOS but 32-bit under
//! MSVC. We always use `i64` (the Linux behaviour), because that is what the
//! reference wheels most users compare against are built with, and because
//! 32-bit `long` silently corrupts counts above 2^31 (an image with more than
//! two billion pixels). See `to_string` for details.
//!
//! The index-based loops below mirror the C line for line on purpose. Turning
//! them into iterator chains reads better and buys nothing, while making a
//! future diff against `maskApi.c` harder to check by eye — which is the only
//! review that can catch a divergence here.
#![allow(clippy::needless_range_loop)]

/// C's `(int)` cast on a `double`, as x86-64 actually implements it.
///
/// This matters: `rleFrPoly` divides by an edge length that is zero for a
/// repeated polygon vertex, producing NaN, and then casts it. C leaves that
/// UB, but every real build lowers it to `cvttsd2si`, which yields
/// `INT_MIN` for NaN and for out-of-range values. Rust's `as i32` saturates
/// instead (NaN -> 0), which would silently disagree with pycocotools on
/// annotations that contain duplicate consecutive vertices — and those do
/// occur in the wild.
///
/// It also sits in the innermost polygon-tracing loop — roughly five calls per
/// boundary pixel — so it is one range test plus a raw convert. `x as i32`
/// would repeat that range test internally to guarantee saturation, and NaN
/// fails both comparisons here, which is exactly the case we want sent to
/// `INT_MIN`.
#[inline]
fn c_i32(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        // SAFETY: the comparison above excludes NaN and everything outside
        // i32's range after truncation, which is `to_int_unchecked`'s
        // precondition.
        unsafe { x.to_int_unchecked::<i32>() }
    } else {
        i32::MIN
    }
}

/// Match pycocotools 2.0.11 on macOS and Linux ARM64. The x86-64 wheels
/// and the pycocotools 2.0.7 builds for Python 3.8 round separately.
#[inline]
fn polygon_mul_add(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux"),
        not(legacy_polygon_rounding)
    )) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `(t / h, t % h)` for a fixed column height `h`, and `(0, 0)` when `h` is 0
/// (as `to_bbox` does), without a hardware divide.
///
/// `inverse = floor(2^32 / h)` underestimates `1 / h` by less than `2^-32 / h`,
/// so for any `u32` `t` the estimate `floor(t * inverse / 2^32)` is the true
/// quotient or one less; one comparison of the remainder corrects it.
#[derive(Clone, Copy)]
struct ColumnDivider {
    h: u32,
    inverse: u64,
}

impl ColumnDivider {
    fn new(h: u32) -> Self {
        let inverse = if h == 0 {
            0
        } else {
            (1u64 << 32) / u64::from(h)
        };
        ColumnDivider { h, inverse }
    }

    #[inline]
    fn split(self, t: u32) -> (u32, u32) {
        if self.h == 0 {
            return (0, 0);
        }
        let mut q = ((u64::from(t) * self.inverse) >> 32) as u32;
        let mut r = t - q * self.h;
        if r >= self.h {
            q += 1;
            r -= self.h;
        }
        (q, r)
    }
}

/// Hand back a run array with no capacity slack.
///
/// The counts vectors are built by pushing, so they carry up to 2x the bytes
/// they need. That is invisible on one mask and 30 MB across a COCO
/// segmentation run, where the RLEs are the bulk of live memory — and they
/// are built once and read many times, so paying one realloc to shed it is
/// the right trade.
#[inline]
fn tight(mut cnts: Vec<u32>) -> Vec<u32> {
    cnts.shrink_to_fit();
    cnts
}

/// A run-length-encoded binary mask, column-major (Fortran order) like COCO.
///
/// `cnts` alternates run lengths of 0s and 1s starting with 0s, so the mask
/// area is the sum of the odd-indexed entries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rle {
    pub h: u32,
    pub w: u32,
    pub cnts: Vec<u32>,
}

impl Rle {
    pub fn new(h: u32, w: u32, cnts: Vec<u32>) -> Self {
        Rle { h, w, cnts }
    }

    /// Number of pixels, as u64 so 2^32-pixel images do not wrap.
    #[inline]
    pub fn npix(&self) -> u64 {
        self.h as u64 * self.w as u64
    }

    /// `rleArea`: sum of the odd-indexed runs, wrapping like the C `uint`.
    pub fn area(&self) -> u32 {
        let mut a: u32 = 0;
        let mut j = 1;
        while j < self.cnts.len() {
            a = a.wrapping_add(self.cnts[j]);
            j += 2;
        }
        a
    }

    /// [`Rle::to_bbox`] and [`Rle::area`] in one pass over the runs.
    ///
    /// Both walk the same complete (start, length) pairs: `area` sums the odd
    /// entries, and every odd index lies below `to_bbox`'s even-truncated
    /// count. The column-major index is split into (x, y) with an exact
    /// reciprocal division (see [`ColumnDivider`]) instead of a hardware
    /// divide per run; the integers, and so both results, are unchanged.
    pub fn bbox_and_area(&self) -> ([f64; 4], u32) {
        let h = self.h;
        let w = self.w;
        let m = (self.cnts.len() / 2) * 2;
        if m == 0 {
            return ([0.0, 0.0, 0.0, 0.0], 0);
        }
        let divider = ColumnDivider::new(h);
        let (mut xs, mut ys) = (w, h);
        let (mut xe, mut ye) = (0u32, 0u32);
        let mut cc: u32 = 0;
        let mut area: u32 = 0;
        for pair in self.cnts.chunks_exact(2) {
            cc = cc.wrapping_add(pair[0]);
            let (x0, y0) = divider.split(cc);
            cc = cc.wrapping_add(pair[1]);
            let (x1, y1) = divider.split(cc.wrapping_sub(1));
            area = area.wrapping_add(pair[1]);
            if x0 < x1 {
                ys = 0;
                ye = h.saturating_sub(1);
            }
            xs = xs.min(x0).min(x1);
            xe = xe.max(x0).max(x1);
            ys = ys.min(y0).min(y1);
            ye = ye.max(y0).max(y1);
        }
        (
            [
                xs as f64,
                ys as f64,
                (xe.wrapping_sub(xs).wrapping_add(1)) as f64,
                (ye.wrapping_sub(ys).wrapping_add(1)) as f64,
            ],
            area,
        )
    }

    /// `rleToBbox`: tight [x, y, w, h] box around the set pixels.
    ///
    /// Reproduces the C exactly, including the truncation of `m` to an even
    /// count (a trailing run of 1s that is not closed by a run of 0s is
    /// dropped) and the `xp` bookkeeping that widens the y-extent to the full
    /// column height as soon as a run spans a column boundary.
    pub fn to_bbox(&self) -> [f64; 4] {
        let h = self.h;
        let w = self.w;
        // Only complete (start, length) pairs participate, exactly as in C.
        let m = (self.cnts.len() / 2) * 2;
        if m == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let (mut xs, mut ys) = (w, h);
        let (mut xe, mut ye) = (0u32, 0u32);
        let mut cc: u32 = 0;
        let mut xp: u32 = 0;
        for j in 0..m {
            cc = cc.wrapping_add(self.cnts[j]);
            let t = cc.wrapping_sub((j % 2) as u32);
            // Column-major linear index -> (x, y). h == 0 cannot happen for a
            // real mask; guard so we do not divide by zero on malformed input.
            let (x, y) = if h == 0 { (0, 0) } else { (t / h, t % h) };
            if j % 2 == 0 {
                xp = x;
            } else if xp < x {
                // The run crossed into a new column, so it covers every row.
                ys = 0;
                ye = h.saturating_sub(1);
            }
            xs = xs.min(x);
            xe = xe.max(x);
            ys = ys.min(y);
            ye = ye.max(y);
        }
        [
            xs as f64,
            ys as f64,
            (xe.wrapping_sub(xs).wrapping_add(1)) as f64,
            (ye.wrapping_sub(ys).wrapping_add(1)) as f64,
        ]
    }

    /// `rleDecode` for a single mask; writes `h*w` bytes in column-major order.
    pub fn decode_into(&self, out: &mut [u8]) {
        let mut v: u8 = 0;
        let mut p = 0usize;
        for &c in &self.cnts {
            let c = c as usize;
            let end = (p + c).min(out.len());
            out[p..end].fill(v);
            p = end;
            v ^= 1;
        }
    }

    pub fn decode(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.npix() as usize];
        self.decode_into(&mut out);
        out
    }

    /// `rleEncode` for a single mask given in column-major order.
    ///
    /// Note the comparison is on raw byte values, not truthiness: a mask
    /// containing 2s produces transitions between 1 and 2 just like the C.
    pub fn encode(mask: &[u8], h: u32, w: u32) -> Rle {
        let mut cnts: Vec<u32> = Vec::with_capacity(16);
        let mut p: u8 = 0;
        let mut c: u32 = 0;
        // Object masks mostly contain long runs. Slice equality lets LLVM
        // compare a whole block at once without architecture-specific SIMD.
        let mut blocks = mask.chunks_exact(32);
        for block in &mut blocks {
            if block == [p; 32] {
                c += 32;
                continue;
            }
            for &t in block {
                if t != p {
                    cnts.push(c);
                    c = 0;
                    p = t;
                }
                c += 1;
            }
        }
        for &t in blocks.remainder() {
            if t != p {
                cnts.push(c);
                c = 0;
                p = t;
            }
            c += 1;
        }
        cnts.push(c);
        Rle {
            h,
            w,
            cnts: tight(cnts),
        }
    }

    /// `rleToString`: LEB128-like, 6 bits per char, ASCII 48..111.
    ///
    /// The delta step (`x -= cnts[i-2]` for `i > 2`) is copied verbatim,
    /// including the fact that it starts at index 3 rather than 2 — that
    /// off-by-one is part of the on-disk format and every COCO annotation
    /// file in the wild is encoded with it.
    pub fn to_string(&self) -> Vec<u8> {
        let m = self.cnts.len();
        let mut s: Vec<u8> = Vec::with_capacity(m * 2);
        for i in 0..m {
            // i64 rather than C `long`: see the module docs.
            let mut x = self.cnts[i] as i64;
            if i > 2 {
                x -= self.cnts[i - 2] as i64;
            }
            let mut more = true;
            while more {
                let mut c = (x & 0x1f) as u8;
                x >>= 5; // arithmetic shift, matching signed `long` in C
                more = if c & 0x10 != 0 { x != -1 } else { x != 0 };
                if more {
                    c |= 0x20;
                }
                s.push(c + 48);
            }
        }
        s
    }

    /// `rleFrString`: inverse of [`Rle::to_string`].
    pub fn from_str(s: &[u8], h: u32, w: u32) -> Rle {
        Rle {
            h,
            w,
            cnts: tight(decode_counts(s, false)),
        }
    }

    /// [`Rle::from_str`] on `counts` text as it appears inside a JSON string,
    /// for a mask that is used once and dropped: when `escaped`, each `\\`
    /// pair stands for one backslash (the caller has checked that no other
    /// escape occurs), and the run array keeps its capacity slack.
    pub fn from_json_counts(text: &[u8], escaped: bool, h: u32, w: u32) -> Rle {
        Rle {
            h,
            w,
            cnts: decode_counts(text, escaped),
        }
    }
}

/// The `rleFrString` decoder shared by [`Rle::from_str`] and
/// [`Rle::from_json_counts`].
fn decode_counts(s: &[u8], escaped: bool) -> Vec<u32> {
    if escaped {
        decode_counts_as::<true>(s)
    } else {
        decode_counts_as::<false>(s)
    }
}

/// [`decode_counts`] specialized for plain or `\\`-escaped text, so the
/// plain loop carries no escape test.
fn decode_counts_as<const ESCAPED: bool>(s: &[u8]) -> Vec<u32> {
    // Every count takes at least one character, so this never reallocates.
    let mut cnts: Vec<u32> = Vec::with_capacity(s.len());
    let mut p = 0usize;
    while p < s.len() {
        // Small signed deltas fit in one character (ASCII 48..79).
        // They never contain the JSON backslash escape. Sign-extend the
        // five bits and add the same previous run as the general decoder.
        let digit = s[p].wrapping_sub(48);
        if digit < 32 {
            let delta = i32::from(digit ^ 16) - 16;
            let n = cnts.len();
            let previous = if n > 2 { cnts[n - 2] } else { 0 };
            cnts.push(previous.wrapping_add_signed(delta));
            p += 1;
            continue;
        }
        let mut x: i64 = 0;
        let mut k = 0u32;
        let mut more = true;
        while more && p < s.len() {
            if ESCAPED && s[p] == b'\\' {
                p += 1;
            }
            let c = s[p].wrapping_sub(48);
            let shift = 5 * k;
            if shift < 64 {
                x |= ((c & 0x1f) as i64) << shift;
            }
            more = (c & 0x20) != 0;
            p += 1;
            k += 1;
            if !more && (c & 0x10) != 0 {
                // Sign-extend. C would invoke UB once the shift reaches the
                // width of `long`; we simply stop, which keeps the value
                // already accumulated.
                let shift = 5 * k;
                if shift < 64 {
                    x |= -1i64 << shift;
                }
            }
        }
        let m = cnts.len();
        if m > 2 {
            x += cnts[m - 2] as i64;
        }
        cnts.push(x as u32);
    }
    cnts
}

/// `rleMerge`: union (`intersect == false`) or intersection of `n` masks.
///
/// Mirrors the C control flow, including the early-out for n == 0 / n == 1 and
/// the "shape mismatch collapses the result to an empty 0x0 RLE" behaviour.
pub fn merge(rles: &[Rle], intersect: bool) -> Rle {
    if rles.is_empty() {
        return Rle::default();
    }
    if rles.len() == 1 {
        return rles[0].clone();
    }
    let mut h = rles[0].h;
    let mut w = rles[0].w;
    let mut cnts: Vec<u32> = rles[0].cnts.clone();

    for b_rle in &rles[1..] {
        if b_rle.h != h || b_rle.w != w {
            // C sets h = w = m = 0 and breaks out, yielding an empty RLE.
            return Rle::default();
        }
        let a_cnts = std::mem::take(&mut cnts);
        if a_cnts.is_empty() || b_rle.cnts.is_empty() {
            // C would read cnts[0] out of bounds here; an empty operand can
            // only come from malformed input, and an empty result is the
            // only sane answer for both union and intersection.
            cnts = Vec::new();
            continue;
        }
        let (mut ca, mut cb) = (a_cnts[0], b_rle.cnts[0]);
        let (mut v, mut va, mut vb) = (false, false, false);
        let (mut a, mut b) = (1usize, 1usize);
        let mut cc: u32 = 0;
        let mut ct: u32 = 1;
        let mut out: Vec<u32> = Vec::with_capacity(a_cnts.len() + b_rle.cnts.len());

        while ct > 0 {
            let c = ca.min(cb);
            cc = cc.wrapping_add(c);
            ct = 0;
            ca -= c;
            if ca == 0 && a < a_cnts.len() {
                ca = a_cnts[a];
                a += 1;
                va = !va;
            }
            ct = ct.wrapping_add(ca);
            cb -= c;
            if cb == 0 && b < b_rle.cnts.len() {
                cb = b_rle.cnts[b];
                b += 1;
                vb = !vb;
            }
            ct = ct.wrapping_add(cb);
            let vp = v;
            v = if intersect { va && vb } else { va || vb };
            if v != vp || ct == 0 {
                out.push(cc);
                cc = 0;
            }
        }
        cnts = out;
        h = rles[0].h;
        w = rles[0].w;
    }
    Rle {
        h,
        w,
        cnts: tight(cnts),
    }
}

/// `bbIou`, writing a row-major `m x n` matrix (`out[d * n + g]`).
///
/// The C writes column-major into `o[g*m+d]` and Cython reshapes with
/// `order='F'`, so the *logical* layout is `[dt, gt]` either way; we store it
/// row-major so the numpy view is C-contiguous.
#[inline]
fn bbox_overlap(dbox: &[f64; 4], gbox: &[f64; 4], ga: f64, crowd: bool) -> f64 {
    let da = dbox[2] * dbox[3];
    let mut o = 0.0f64;
    let w = f64::min(dbox[2] + dbox[0], gbox[2] + gbox[0]) - f64::max(dbox[0], gbox[0]);
    if w > 0.0 {
        let h = f64::min(dbox[3] + dbox[1], gbox[3] + gbox[1]) - f64::max(dbox[1], gbox[1]);
        if h > 0.0 {
            let i = w * h;
            let u = if crowd { da } else { da + ga - i };
            o = i / u;
        }
    }
    o
}

pub fn bb_iou(dt: &[[f64; 4]], gt: &[[f64; 4]], iscrowd: &[u8], out: &mut [f64]) {
    let n = gt.len();
    for (g, gbox) in gt.iter().enumerate() {
        let ga = gbox[2] * gbox[3];
        let crowd = iscrowd.get(g).is_some_and(|&c| c != 0);
        for (d, dbox) in dt.iter().enumerate() {
            out[d * n + g] = bbox_overlap(dbox, gbox, ga, crowd);
        }
    }
    debug_assert_eq!(out.len(), dt.len() * n);
}

/// IoU over borrowed columns: do not gather per-image boxes or crowd flags.
/// Indices preserve the caller's stable order, including repeated indices.
///
/// Cells with many pairs go through [`overlap_rows`], which computes every
/// pair without branches so the compiler evaluates several per instruction;
/// the overlap tests it replaces were mispredicted often enough to cost most
/// of the IoU time. Its results equal [`bbox_overlap`]'s bit for bit
/// (`branch_free_bbox_iou_matches_the_scalar_kernel`).
pub fn bb_iou_indexed(
    dt: &[[f64; 4]],
    gt: &[[f64; 4]],
    dt_idx: &[u32],
    gt_idx: &[u32],
    iscrowd: &[bool],
    out: &mut [f64],
) {
    bb_iou_indexed_best(dt, gt, dt_idx, gt_idx, iscrowd, out, None)
}

/// The largest value of a row the way the matcher folds it: start at -inf and
/// take each value in order when the running value is NaN, the value is NaN,
/// or the value is larger. Only selections, so evaluating the rows' lanes in
/// any grouping gives the same bits.
#[inline(always)]
fn fold_best(best: f64, v: f64) -> f64 {
    if best.is_nan() || v.is_nan() || v > best {
        v
    } else {
        best
    }
}

/// [`bb_iou_indexed`], also writing each detection's [`fold_best`] over its
/// row into `best` when given (`D` values).
pub fn bb_iou_indexed_best(
    dt: &[[f64; 4]],
    gt: &[[f64; 4]],
    dt_idx: &[u32],
    gt_idx: &[u32],
    iscrowd: &[bool],
    out: &mut [f64],
    best: Option<&mut Vec<f64>>,
) {
    let (m, n) = (dt_idx.len(), gt_idx.len());
    debug_assert_eq!(out.len(), m * n);
    if m * n < BRANCH_FREE_MIN_PAIRS {
        for (g, &gi) in gt_idx.iter().enumerate() {
            let gbox = &gt[gi as usize];
            let ga = gbox[2] * gbox[3];
            let crowd = iscrowd[gi as usize];
            for (d, &di) in dt_idx.iter().enumerate() {
                out[d * n + g] = bbox_overlap(&dt[di as usize], gbox, ga, crowd);
            }
        }
        if let Some(best) = best {
            best.clear();
            if n > 0 {
                best.extend(
                    out.chunks_exact(n)
                        .map(|row| row.iter().fold(f64::NEG_INFINITY, |b, &v| fold_best(b, v))),
                );
            }
        }
        return;
    }
    COLUMNS.with(|columns| {
        let columns = &mut *columns.borrow_mut();
        columns.gather(dt, dt_idx);
        columns.rows.clear();
        columns.rows.resize(m * n, 0.0);
        let BoxColumns {
            x1,
            y1,
            x2,
            y2,
            area,
            rows,
        } = columns;
        let cols = [&x1[..], &y1[..], &x2[..], &y2[..], &area[..]];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is available, as just checked.
                unsafe { overlap_rows_avx2(cols, gt, gt_idx, iscrowd, rows) };
            } else {
                overlap_rows(cols, gt, gt_idx, iscrowd, rows);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        overlap_rows(cols, gt, gt_idx, iscrowd, rows);
        // `rows` is `G x D`; the IoU matrix is `D x G`.
        for (g, row) in rows.chunks_exact(m).enumerate() {
            for (d, &v) in row.iter().enumerate() {
                out[d * n + g] = v;
            }
        }
        if let Some(best) = best {
            // Lane by lane over detections, ground truths in order: the same
            // selections as folding each detection's row.
            best.clear();
            best.resize(m, f64::NEG_INFINITY);
            for row in rows.chunks_exact(m) {
                for (b, &v) in best.iter_mut().zip(row) {
                    *b = fold_best(*b, v);
                }
            }
        }
    });
}

/// Below this many pairs the gather into columns costs more than the branches.
const BRANCH_FREE_MIN_PAIRS: usize = 96;

/// One cell's detection boxes as columns, reused across cells.
#[derive(Default)]
struct BoxColumns {
    x1: Vec<f64>,
    y1: Vec<f64>,
    /// `w + x` and `h + y`, as [`bbox_overlap`] computes them.
    x2: Vec<f64>,
    y2: Vec<f64>,
    /// `w * h`.
    area: Vec<f64>,
    rows: Vec<f64>,
}

impl BoxColumns {
    fn gather(&mut self, dt: &[[f64; 4]], dt_idx: &[u32]) {
        for v in [
            &mut self.x1,
            &mut self.y1,
            &mut self.x2,
            &mut self.y2,
            &mut self.area,
        ] {
            v.clear();
        }
        for &di in dt_idx {
            let b = &dt[di as usize];
            self.x1.push(b[0]);
            self.y1.push(b[1]);
            self.x2.push(b[2] + b[0]);
            self.y2.push(b[3] + b[1]);
            self.area.push(b[2] * b[3]);
        }
    }
}

std::thread_local! {
    static COLUMNS: std::cell::RefCell<BoxColumns> = std::cell::RefCell::new(BoxColumns::default());
}

/// [`overlap_rows`] compiled for AVX2: the same operations, four lanes wide.
/// FMA is not enabled, and Rust never contracts `a * b + c` on its own.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn overlap_rows_avx2(
    cols: [&[f64]; 5],
    gt: &[[f64; 4]],
    gt_idx: &[u32],
    iscrowd: &[bool],
    rows: &mut [f64],
) {
    overlap_rows(cols, gt, gt_idx, iscrowd, rows)
}

/// [`bbox_overlap`] for every (ground truth, detection) pair, one row per
/// ground truth, without branches.
///
/// Each lane performs the scalar function's operations in its order, on the
/// same operands, and the overlap test only selects the result afterwards, so
/// the selected values are the scalar ones. `f64::min` / `f64::max` keep their
/// NaN rule when vectorized (they lower to `minnum` / `maxnum`); which zero
/// they return for `-0.0` against `0.0` may differ between lowerings, but a
/// zero `w` or `h` fails `> 0.0` with either sign, and a difference with a zero
/// operand does not depend on its sign, so the result cannot.
#[inline(always)]
fn overlap_rows(
    cols: [&[f64]; 5],
    gt: &[[f64; 4]],
    gt_idx: &[u32],
    iscrowd: &[bool],
    rows: &mut [f64],
) {
    let m = cols[0].len();
    for (row, &gi) in rows.chunks_exact_mut(m).zip(gt_idx) {
        let gbox = &gt[gi as usize];
        if iscrowd[gi as usize] {
            overlap_row::<true>(cols, gbox, row);
        } else {
            overlap_row::<false>(cols, gbox, row);
        }
    }
}

#[inline(always)]
fn overlap_row<const CROWD: bool>(cols: [&[f64]; 5], gbox: &[f64; 4], row: &mut [f64]) {
    let m = row.len();
    let (x1, y1, x2, y2, da) = (
        &cols[0][..m],
        &cols[1][..m],
        &cols[2][..m],
        &cols[3][..m],
        &cols[4][..m],
    );
    let ga = gbox[2] * gbox[3];
    let gx2 = gbox[2] + gbox[0];
    let gy2 = gbox[3] + gbox[1];
    for d in 0..m {
        let w = f64::min(x2[d], gx2) - f64::max(x1[d], gbox[0]);
        let h = f64::min(y2[d], gy2) - f64::max(y1[d], gbox[1]);
        let i = w * h;
        let u = if CROWD { da[d] } else { da[d] + ga - i };
        row[d] = if w > 0.0 && h > 0.0 { i / u } else { 0.0 };
    }
}

/// `rleIou`, writing a row-major `m x n` matrix (`out[d * n + g]`).
///
/// Keeps the C's two-stage structure: a bbox-IoU pre-pass, then the exact
/// run-length intersection *only* where the bbox IoU is strictly positive.
/// That gate is not just an optimisation — pairs whose boxes miss are reported
/// as exactly 0.0 without ever looking at the masks, and dropping the gate
/// would change results for degenerate (zero-area box) masks.
pub fn rle_iou(dt: &[Rle], gt: &[Rle], iscrowd: &[u8], out: &mut [f64]) {
    let d: Vec<&Rle> = dt.iter().collect();
    let g: Vec<&Rle> = gt.iter().collect();
    rle_iou_refs(&d, &g, iscrowd, out)
}

/// [`rle_iou`] over borrowed masks, so callers that gather a subset out of a
/// larger store do not have to clone the run arrays first.
pub fn rle_iou_refs(dt: &[&Rle], gt: &[&Rle], iscrowd: &[u8], out: &mut [f64]) {
    rle_iou_refs_above(dt, gt, iscrowd, 0.0, out)
}

/// `rle_iou_refs`, told the lowest IoU threshold its caller will ever compare
/// against.
///
/// Every value the matcher produces below that threshold is used for exactly
/// one thing: being skipped. Computing it exactly costs a full merge of two run
/// lists, and on real segmentation results 77% of the pairs that get here end
/// up below 0.5.
///
/// A mask lies inside its own tight box, so the mask intersection cannot exceed
/// the box intersection:
///
/// ```text
///     i <= m = min(area_dt, area_gt, box_inter)
/// ```
///
/// and IoU rises with `i`, so `IoU <= m / (area_dt + area_gt - m)` — or
/// `m / area_dt` against a crowd, which divides by the detection's own area.
/// When that bound already falls below the threshold, the merge cannot change a
/// decision and the pair is written as `0.0`. Measured on COCO val2017 with
/// YOLO11m-seg: the bound fires on 63.5% of pairs, 82% of the wasted work, and
/// never once exceeded the true IoU (it cannot — that is the proof above).
///
/// `min_thr <= 0.0` disables it. That is not an optimisation switch: with a
/// threshold of zero the matcher no longer skips low values, it ranks them, and
/// substituting `0.0` for a true `0.37` would change which ground truth wins.
pub fn rle_iou_refs_above(dt: &[&Rle], gt: &[&Rle], iscrowd: &[u8], min_thr: f64, out: &mut [f64]) {
    let n = gt.len();
    // Boxes and areas come from the same pass over each mask's runs.
    let (db, da): (Vec<[f64; 4]>, Vec<f64>) = dt
        .iter()
        .map(|r| {
            let (bbox, area) = r.bbox_and_area();
            (bbox, area as f64)
        })
        .unzip();
    let (gb, ga): (Vec<[f64; 4]>, Vec<f64>) = gt
        .iter()
        .map(|r| {
            let (bbox, area) = r.bbox_and_area();
            (bbox, area as f64)
        })
        .unzip();
    bb_iou(&db, &gb, iscrowd, out);

    let bound_on = min_thr > 0.0;

    for g in 0..n {
        let crowd = iscrowd.get(g).is_some_and(|&c| c != 0);
        for (d, d_rle) in dt.iter().enumerate() {
            let idx = d * n + g;
            if out[idx] <= 0.0 {
                continue;
            }
            let g_rle = &gt[g];
            if d_rle.h != g_rle.h || d_rle.w != g_rle.w {
                out[idx] = -1.0;
                continue;
            }
            if d_rle.cnts.is_empty() || g_rle.cnts.is_empty() {
                out[idx] = 0.0;
                continue;
            }
            if bound_on {
                let (a, b) = (da[d], ga[g]);
                let x1 = db[d][0].max(gb[g][0]);
                let y1 = db[d][1].max(gb[g][1]);
                let x2 = (db[d][0] + db[d][2]).min(gb[g][0] + gb[g][2]);
                let y2 = (db[d][1] + db[d][3]).min(gb[g][1] + gb[g][3]);
                let box_inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
                let m = a.min(b).min(box_inter);
                let denom = if crowd { a } else { a + b - m };
                if denom > 0.0 && m / denom < min_thr {
                    out[idx] = 0.0;
                    continue;
                }
            }
            let (mut ca, mut cb) = (d_rle.cnts[0], g_rle.cnts[0]);
            let (ka, kb) = (d_rle.cnts.len(), g_rle.cnts.len());
            let (mut va, mut vb) = (false, false);
            let (mut a, mut b) = (1usize, 1usize);
            let (mut i, mut u): (u32, u32) = (0, 0);
            let mut ct: u32 = 1;
            while ct > 0 {
                let c = ca.min(cb);
                if va || vb {
                    u = u.wrapping_add(c);
                    if va && vb {
                        i = i.wrapping_add(c);
                    }
                }
                ct = 0;
                ca -= c;
                if ca == 0 && a < ka {
                    ca = d_rle.cnts[a];
                    a += 1;
                    va = !va;
                }
                ct = ct.wrapping_add(ca);
                cb -= c;
                if cb == 0 && b < kb {
                    cb = g_rle.cnts[b];
                    b += 1;
                    vb = !vb;
                }
                ct = ct.wrapping_add(cb);
            }
            // Crowd ground truth: score against the detection's own area so a
            // detection may match any sub-region of the crowd.
            if i == 0 {
                u = 1;
            } else if crowd {
                u = d_rle.area();
            }
            out[idx] = i as f64 / u as f64;
        }
    }
}

/// `rleFrPoly`: rasterise one polygon (flat `[x0, y0, x1, y1, ...]`).
///
/// The upsample-by-5 / trace / downsample dance is reproduced verbatim; the
/// `+ .5` truncating casts are C `(int)` casts (round toward zero), which is
/// also what Rust's `as i32` does.
pub fn rle_fr_poly(xy: &[f64], h: u32, w: u32) -> Rle {
    rle_fr_poly_into(xy, h, w, &mut PolyScratch::default())
}

/// Reusable working buffers for [`rle_fr_poly_into`].
///
/// Rasterising a polygon reuses the scaled vertices and linear crossings.
/// A COCO-scale segmentation run does that ~70k times, so keep one set of
/// buffers per worker thread (`rayon`'s `map_init`).
#[derive(Default)]
pub struct PolyScratch {
    x: Vec<i32>,
    y: Vec<i32>,
    a: Vec<u32>,
    parts: Vec<Rle>,
}

/// `rleFrPoly`, reusing caller-owned scratch buffers.
///
/// This streams the upstream three-pass algorithm: each traced edge point is
/// compared with the previous one as it is produced, so the upsampled trace is
/// never stored. Where upstream computes `xd = (u + 0.5) / 5 - 0.5` for every
/// column change and keeps it only when `floor(xd) == xd`, this tests
/// `u mod 5 == 2` first. For every `i32` `u` the two tests agree: the quotient
/// is exactly `k + 0.5` when `u = 5k + 2`, and otherwise lies at least 0.2 from
/// an integer, far beyond one rounding error at this magnitude. The kept
/// crossings use the unchanged floating-point expressions, and
/// `rle_fr_poly_reference` in the tests checks the result bit for bit.
pub fn rle_fr_poly_into(xy: &[f64], h: u32, w: u32, s: &mut PolyScratch) -> Rle {
    let k = xy.len() / 2;
    if k == 0 {
        return Rle::new(h, w, vec![(h as u64 * w as u64) as u32]);
    }
    let scale = 5.0f64;

    // Upsample and close the polygon.
    let x = &mut s.x;
    let y = &mut s.y;
    x.clear();
    y.clear();
    for j in 0..k {
        x.push(c_i32(polygon_mul_add(scale, xy[j * 2], 0.5)));
    }
    x.push(x[0]);
    for j in 0..k {
        y.push(c_i32(polygon_mul_add(scale, xy[j * 2 + 1], 0.5)));
    }
    y.push(y[0]);

    let a = &mut s.a;
    a.clear();
    // `w - 1` on C's unsigned `siz`: for w == 0 it wraps to a huge value
    // rather than -1, which changes the comparison. Reproduce it.
    let x_max = (w as u64).wrapping_sub(1) as f64;
    let mut previous: Option<(i32, i32)> = None;
    // Keep the points where the trace crosses a column boundary, downsampled
    // back to pixel coordinates.
    let mut point = |u: i32, v: i32| {
        if let Some((pu, pv)) = previous {
            if u != pu {
                let column = if u < pu { u } else { u.wrapping_sub(1) };
                if column.rem_euclid(5) == 2 {
                    let xd = (column as f64 + 0.5) / scale - 0.5;
                    if !(xd < 0.0 || xd > x_max) {
                        let mut yd = (if v < pv { v } else { pv }) as f64;
                        yd = (yd + 0.5) / scale - 0.5;
                        if yd < 0.0 {
                            yd = 0.0;
                        } else if yd > h as f64 {
                            yd = h as f64;
                        }
                        yd = yd.ceil();
                        // Store the column-major index directly. C multiplies
                        // in int and then casts to uint.
                        a.push(c_i32(xd).wrapping_mul(h as i32).wrapping_add(c_i32(yd)) as u32);
                    }
                }
            }
        }
        previous = Some((u, v));
    };

    // Walk each edge with a Bresenham-ish trace. `s` is deliberately left to
    // divide by zero on a degenerate edge (NaN/inf), because c_i32 then
    // reproduces the C result; see c_i32.
    for j in 0..k {
        let (mut xs, mut xe) = (x[j], x[j + 1]);
        let (mut ys, mut ye) = (y[j], y[j + 1]);
        let dx = xe.wrapping_sub(xs).wrapping_abs();
        let dy = ys.wrapping_sub(ye).wrapping_abs();
        let flip = (dx >= dy && xs > xe) || (dx < dy && ys > ye);
        if flip {
            std::mem::swap(&mut xs, &mut xe);
            std::mem::swap(&mut ys, &mut ye);
        }
        if dx >= dy {
            let s = (ye - ys) as f64 / dx as f64;
            for d in 0..=dx {
                let t = if flip { dx - d } else { d };
                point(
                    t.wrapping_add(xs),
                    c_i32(polygon_mul_add(s, t as f64, ys as f64) + 0.5),
                );
            }
        } else {
            let s = (xe - xs) as f64 / dy as f64;
            for d in 0..=dy {
                let t = if flip { dy - d } else { d };
                point(
                    c_i32(polygon_mul_add(s, t as f64, xs as f64) + 0.5),
                    t.wrapping_add(ys),
                );
            }
        }
    }

    // Append the sentinel after the column-major crossings.
    a.push((h as u64 * w as u64) as u32);
    a.sort_unstable();

    // Delta-encode, then collapse zero-length runs.
    let mut p: u32 = 0;
    for v in a.iter_mut() {
        let t = *v;
        *v = v.wrapping_sub(p);
        p = t;
    }
    let k2 = a.len();
    let mut b: Vec<u32> = Vec::with_capacity(k2);
    let mut j = 0usize;
    b.push(a[j]);
    j += 1;
    while j < k2 {
        if a[j] > 0 {
            b.push(a[j]);
            j += 1;
        } else {
            j += 1;
            if j < k2 {
                let last = b.len() - 1;
                b[last] = b[last].wrapping_add(a[j]);
                j += 1;
            }
        }
    }
    Rle {
        h,
        w,
        cnts: tight(b),
    }
}

/// `rleFrBbox`: a box is just its four-corner polygon.
pub fn rle_fr_bbox(bb: &[f64; 4], h: u32, w: u32) -> Rle {
    let (xs, ys) = (bb[0], bb[1]);
    let (xe, ye) = (xs + bb[2], ys + bb[3]);
    let xy = [xs, ys, xs, ye, xe, ye, xe, ys];
    rle_fr_poly(&xy, h, w)
}

/// Union of the polygon parts of one annotation, the `annToRLE` polygon path.
pub fn rle_fr_polys(polys: &[Vec<f64>], h: u32, w: u32) -> Rle {
    rle_fr_polys_into(polys, h, w, &mut PolyScratch::default())
}

/// [`rle_fr_polys`] with caller-owned scratch.
pub fn rle_fr_polys_into(polys: &[Vec<f64>], h: u32, w: u32, s: &mut PolyScratch) -> Rle {
    if polys.len() == 1 {
        // The overwhelmingly common case. `merge` of a single RLE is a clone
        // upstream; skipping it saves copying every run array.
        return rle_fr_poly_into(&polys[0], h, w, s);
    }
    let mut parts = std::mem::take(&mut s.parts);
    parts.clear();
    for p in polys {
        parts.push(rle_fr_poly_into(p, h, w, s));
    }
    let out = merge(&parts, false);
    s.parts = parts;
    out
}

/// [`rle_fr_polys`] over rings stored flat, with `ends[i]` the exclusive end
/// of ring `i` in `coords`.
///
/// The flat form exists so that reading a multi-ring polygon out of Python
/// costs one allocation instead of one per ring; the rasterisation is
/// identical.
pub fn rle_fr_polys_flat_into(
    coords: &[f64],
    ends: &[u32],
    h: u32,
    w: u32,
    s: &mut PolyScratch,
) -> Rle {
    if ends.len() == 1 {
        return rle_fr_poly_into(coords, h, w, s);
    }
    let mut parts = std::mem::take(&mut s.parts);
    parts.clear();
    let mut start = 0usize;
    for &end in ends {
        let end = end as usize;
        parts.push(rle_fr_poly_into(&coords[start..end], h, w, s));
        start = end;
    }
    let out = merge(&parts, false);
    s.parts = parts;
    out
}

/// Uncompressed-RLE annotation (`{"counts": [...], "size": [h, w]}`) to [`Rle`].
pub fn rle_fr_uncompressed(counts: &[u32], h: u32, w: u32) -> Rle {
    Rle {
        h,
        w,
        cnts: counts.to_vec(),
    }
}

/// Boundary mask of an RLE: the mask minus its erosion by `dilation` pixels.
///
/// This is the Boundary-IoU construction (Cheng et al., CVPR 2021) as used by
/// faster-coco-eval, and it is an *extension* — pycocotools has no equivalent.
/// The erosion uses a 3x3 structuring element applied `dilation` times on a
/// 1-pixel zero-padded canvas, so mask pixels touching the image border count
/// as boundary. Preserve the released half-up rounding for positive radii.
/// In particular a 375x500 mask at 0.02 uses 13 iterations.
pub fn rle_to_boundary(rle: &Rle, dilation_ratio: f64) -> Rle {
    let (h, w) = (rle.h as usize, rle.w as usize);
    if h == 0 || w == 0 {
        return rle.clone();
    }
    let img_diag = ((h * h + w * w) as f64).sqrt();
    let radius = ((dilation_ratio * img_diag).round() as usize).max(1);
    let mut mask = rle.decode();
    // Repeating a 3x3 erosion r times keeps a pixel exactly when the
    // entire (2r+1)-square around it is foreground, including the zero
    // exterior. No such square fits for a larger radius.
    if radius <= (h.min(w) - 1) / 2 {
        let side = radius * 2 + 1;
        let inner = h - 2 * radius;
        // An all-zero column cannot belong to any surviving square.
        // Starting the horizontal streaks at zero at the first occupied
        // column therefore gives the same erosion as scanning the full image.
        let mut occupied = mask
            .chunks_exact(h)
            .enumerate()
            .filter(|(_, column)| column.contains(&1));
        let Some((first, _)) = occupied.next() else {
            return Rle::encode(&mask, rle.h, rle.w);
        };
        let end = occupied.next_back().map_or(first + 1, |(last, _)| last + 1);
        let mut across = vec![0usize; inner];
        let mask = &mut mask[first * h..end * h];
        for x in 0..end - first {
            let column = &mask[x * h..(x + 1) * h];
            let mut zeros = column[..side - 1].iter().filter(|&&v| v == 0).count();
            for (y, streak) in across.iter_mut().enumerate() {
                zeros += usize::from(column[y + side - 1] == 0);
                *streak = if zeros == 0 { *streak + 1 } else { 0 };
                zeros -= usize::from(column[y] == 0);
            }
            if x >= side - 1 {
                // This center column has already been read. Future windows
                // use its vertical result through 'across', never its pixels.
                let start = (x - radius) * h + radius;
                for (pixel, &streak) in mask[start..start + inner].iter_mut().zip(&across) {
                    if streak >= side {
                        *pixel = 0;
                    }
                }
            }
        }
    }
    Rle::encode(&mask, rle.h, rle.w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct ReferenceScratch {
        x: Vec<i32>,
        y: Vec<i32>,
        u: Vec<i32>,
        v: Vec<i32>,
        px: Vec<i32>,
        py: Vec<i32>,
        a: Vec<u32>,
    }

    /// The original two-pass `rleFrPoly` port, kept as the bit-exact reference
    /// for the streaming rasteriser.
    fn rle_fr_poly_reference(xy: &[f64], h: u32, w: u32) -> Rle {
        let s = &mut ReferenceScratch::default();
        let k = xy.len() / 2;
        if k == 0 {
            return Rle::new(h, w, vec![(h as u64 * w as u64) as u32]);
        }
        let scale = 5.0f64;

        // Upsample and close the polygon.
        let x = &mut s.x;
        let y = &mut s.y;
        x.clear();
        y.clear();
        for j in 0..k {
            x.push(c_i32(polygon_mul_add(scale, xy[j * 2], 0.5)));
        }
        x.push(x[0]);
        for j in 0..k {
            y.push(c_i32(polygon_mul_add(scale, xy[j * 2 + 1], 0.5)));
        }
        y.push(y[0]);

        // Walk each edge with a Bresenham-ish trace. `s` is deliberately left to
        // divide by zero on a degenerate edge (NaN/inf), because c_i32 then
        // reproduces the C result; see c_i32.
        let u = &mut s.u;
        let v = &mut s.v;
        u.clear();
        v.clear();
        for j in 0..k {
            let (mut xs, mut xe) = (x[j], x[j + 1]);
            let (mut ys, mut ye) = (y[j], y[j + 1]);
            let dx = xe.wrapping_sub(xs).wrapping_abs();
            let dy = ys.wrapping_sub(ye).wrapping_abs();
            let flip = (dx >= dy && xs > xe) || (dx < dy && ys > ye);
            if flip {
                std::mem::swap(&mut xs, &mut xe);
                std::mem::swap(&mut ys, &mut ye);
            }
            if dx >= dy {
                let s = (ye - ys) as f64 / dx as f64;
                for d in 0..=dx {
                    let t = if flip { dx - d } else { d };
                    u.push(t.wrapping_add(xs));
                    v.push(c_i32(polygon_mul_add(s, t as f64, ys as f64) + 0.5));
                }
            } else {
                let s = (xe - xs) as f64 / dy as f64;
                for d in 0..=dy {
                    let t = if flip { dy - d } else { d };
                    v.push(t.wrapping_add(ys));
                    u.push(c_i32(polygon_mul_add(s, t as f64, xs as f64) + 0.5));
                }
            }
        }

        // Keep the points where the trace crosses a column boundary, downsampled
        // back to pixel coordinates.
        let kk = u.len();
        let px = &mut s.px;
        let py = &mut s.py;
        px.clear();
        py.clear();
        for j in 1..kk {
            if u[j] == u[j - 1] {
                continue;
            }
            let mut xd = (if u[j] < u[j - 1] {
                u[j]
            } else {
                u[j].wrapping_sub(1)
            }) as f64;
            xd = (xd + 0.5) / scale - 0.5;
            // `w - 1` on C's unsigned `siz`: for w == 0 it wraps to a huge value
            // rather than -1, which changes the comparison. Reproduce it.
            if xd.floor() != xd || xd < 0.0 || xd > (w as u64).wrapping_sub(1) as f64 {
                continue;
            }
            let mut yd = (if v[j] < v[j - 1] { v[j] } else { v[j - 1] }) as f64;
            yd = (yd + 0.5) / scale - 0.5;
            if yd < 0.0 {
                yd = 0.0;
            } else if yd > h as f64 {
                yd = h as f64;
            }
            yd = yd.ceil();
            px.push(c_i32(xd));
            py.push(c_i32(yd));
        }

        // Column-major linear indices of the crossings, plus a sentinel at h*w.
        let m = px.len();
        let a = &mut s.a;
        a.clear();
        for j in 0..m {
            // C does the multiply in `int` and then casts to `uint`; wrapping
            // keeps us identical on the (pathological) overflow path.
            a.push((px[j].wrapping_mul(h as i32).wrapping_add(py[j])) as u32);
        }
        a.push((h as u64 * w as u64) as u32);
        a.sort_unstable();

        // Delta-encode, then collapse zero-length runs.
        let mut p: u32 = 0;
        for v in a.iter_mut() {
            let t = *v;
            *v = v.wrapping_sub(p);
            p = t;
        }
        let k2 = a.len();
        let mut b: Vec<u32> = Vec::with_capacity(k2);
        let mut j = 0usize;
        b.push(a[j]);
        j += 1;
        while j < k2 {
            if a[j] > 0 {
                b.push(a[j]);
                j += 1;
            } else {
                j += 1;
                if j < k2 {
                    let last = b.len() - 1;
                    b[last] = b[last].wrapping_add(a[j]);
                    j += 1;
                }
            }
        }
        Rle {
            h,
            w,
            cnts: tight(b),
        }
    }

    /// Deterministic polygons covering in-image, clipped, negative, sub-pixel,
    /// degenerate and far-out-of-image coordinates. Non-finite coordinates
    /// trace ~2^31 points on both implementations, as in the C original.
    fn polygon_cases() -> Vec<(Vec<f64>, u32, u32)> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cases = vec![
            (vec![], 5, 5),
            (vec![1.0, 1.0], 5, 5),
            (vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 4, 4),
            (vec![0.0, 0.0, 10.0, 0.0, 10.0, 10.0], 0, 0),
            (vec![-3.0, -2.0, 40.0, 1.5, 12.25, 50.0], 32, 24),
            (vec![-900.5, 1.0, 3.0, 2400.25, 5.0, -1.0], 8, 8),
            (vec![0.1, 0.1, 0.3, 0.1, 0.3, 0.3, 0.1, 0.3], 2, 2),
        ];
        for _ in 0..4000 {
            let (h, w) = (1 + (next() % 300) as u32, 1 + (next() % 300) as u32);
            let n = 3 + (next() % 30) as usize;
            // Full-image, small and far-out-of-image polygons.
            let scale: f64 = [1.0, 0.37, 11.0][(next() % 3) as usize];
            let xy = (0..n * 2)
                .map(|i| {
                    let limit = if i % 2 == 0 { w } else { h } as f64;
                    let r = (next() >> 11) as f64 / (1u64 << 53) as f64;
                    (r * 1.4 - 0.2) * limit * scale
                })
                .collect();
            cases.push((xy, h, w));
        }
        cases
    }

    #[test]
    fn column_divider_matches_hardware_division() {
        for h in (0..2000u32).chain([65535, 65536, 1 << 20, u32::MAX - 1, u32::MAX]) {
            let divider = ColumnDivider::new(h);
            let mut state = 0x9e37_79b9u64 ^ u64::from(h);
            for i in 0..2000u32 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                for t in [
                    i,
                    state as u32,
                    u32::MAX - i,
                    h.wrapping_mul(i),
                    h.wrapping_mul(i).wrapping_sub(1),
                ] {
                    let expected = if h == 0 { (0, 0) } else { (t / h, t % h) };
                    assert_eq!(divider.split(t), expected, "{t} / {h}");
                }
            }
        }
    }

    #[test]
    fn bbox_and_area_match_the_separate_passes() {
        let mut state = 0xdead_beef_cafe_f00du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..50000 {
            let h = (next() % 60) as u32;
            let w = (next() % 60) as u32;
            let n = (next() % 14) as usize;
            let scale = [1, 3, 50, 5000][case % 4];
            let mut cnts: Vec<u32> = (0..n).map(|_| (next() % scale) as u32).collect();
            if case % 97 == 0 && !cnts.is_empty() {
                cnts[0] = u32::MAX - 5; // wrapping cumulative counts
            }
            let r = Rle::new(h, w, cnts);
            let (bbox, area) = r.bbox_and_area();
            assert_eq!(
                bbox.map(f64::to_bits),
                r.to_bbox().map(f64::to_bits),
                "{r:?}"
            );
            assert_eq!(area, r.area(), "{r:?}");
        }
    }

    #[test]
    fn json_counts_decode_like_the_unescaped_string() {
        let mut state = 0x1234_5678_9abc_def1u64;
        for _ in 0..2000 {
            let len = (state % 400) as usize;
            let text: Vec<u8> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    48 + (state % 64) as u8
                })
                .collect();
            let json: Vec<u8> = text
                .iter()
                .flat_map(|&b| {
                    if b == b'\\' {
                        vec![b'\\', b'\\']
                    } else {
                        vec![b]
                    }
                })
                .collect();
            let expected = Rle::from_str(&text, 7, 9);
            assert_eq!(Rle::from_json_counts(&json, true, 7, 9), expected);
            assert_eq!(Rle::from_json_counts(&text, false, 7, 9), expected);
        }
    }

    #[test]
    fn streaming_rasteriser_matches_the_reference_bit_for_bit() {
        let mut scratch = PolyScratch::default();
        for (xy, h, w) in polygon_cases() {
            let expected = rle_fr_poly_reference(&xy, h, w);
            assert_eq!(
                rle_fr_poly_into(&xy, h, w, &mut scratch),
                expected,
                "{xy:?} {h}x{w}"
            );
        }
    }

    #[test]
    fn column_residue_test_matches_the_floor_check_for_every_residue() {
        for column in
            (-1_000_000..1_000_000).chain([i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX])
        {
            let xd = (column as f64 + 0.5) / 5.0 - 0.5;
            assert_eq!(xd.floor() == xd, column.rem_euclid(5) == 2, "{column}");
        }
    }

    #[test]
    fn encode_decode_roundtrip() {
        let h = 6u32;
        let w = 5u32;
        let mut mask = vec![0u8; (h * w) as usize];
        // Column-major: set a 2x2 block at rows 1..3, cols 2..4.
        for x in 2..4u32 {
            for y in 1..3u32 {
                mask[(x * h + y) as usize] = 1;
            }
        }
        let rle = Rle::encode(&mask, h, w);
        assert_eq!(rle.area(), 4);
        assert_eq!(rle.decode(), mask);
        let s = rle.to_string();
        assert_eq!(Rle::from_str(&s, h, w), rle);
        assert_eq!(rle.to_bbox(), [2.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    fn merge_union_and_intersect() {
        let h = 4u32;
        let w = 4u32;
        let mut a = vec![0u8; 16];
        let mut b = vec![0u8; 16];
        for i in 0..8 {
            a[i] = 1;
        }
        for i in 4..12 {
            b[i] = 1;
        }
        let ra = Rle::encode(&a, h, w);
        let rb = Rle::encode(&b, h, w);
        assert_eq!(merge(&[ra.clone(), rb.clone()], false).area(), 12);
        assert_eq!(merge(&[ra, rb], true).area(), 4);
    }

    #[test]
    fn bbox_iou_matches_hand_computation() {
        let dt = [[0.0, 0.0, 10.0, 10.0]];
        let gt = [[5.0, 5.0, 10.0, 10.0]];
        let mut out = vec![0.0; 1];
        bb_iou(&dt, &gt, &[0], &mut out);
        // intersection 25, union 175
        assert!((out[0] - 25.0 / 175.0).abs() < 1e-15);
    }

    #[test]
    fn crowd_iou_uses_detection_area() {
        let dt = [[0.0, 0.0, 10.0, 10.0]];
        let gt = [[0.0, 0.0, 100.0, 100.0]];
        let mut out = vec![0.0; 1];
        bb_iou(&dt, &gt, &[1], &mut out);
        assert!((out[0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn poly_square_area() {
        // A 10x10 axis-aligned square starting at (0, 0).
        let rle = rle_fr_poly(&[0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 0.0], 20, 20);
        assert_eq!(rle.area(), 100);
        assert_eq!(rle.to_bbox(), [0.0, 0.0, 10.0, 10.0]);
    }

    #[test]
    fn c_int_cast_follows_the_hardware_not_rust() {
        // Rust's `as i32` saturates and sends NaN to 0; the C this ports from
        // lowers to `cvttsd2si`, which sends both NaN and out-of-range to
        // INT_MIN. `rleFrPoly` reaches the NaN case on a repeated vertex, so
        // the difference is observable on real annotations.
        assert_eq!(c_i32(3.9), 3);
        assert_eq!(c_i32(-3.9), -3, "truncation is toward zero, not down");
        assert_eq!(c_i32(0.0), 0);
        assert_eq!(c_i32(f64::NAN), i32::MIN);
        assert_eq!(c_i32(f64::INFINITY), i32::MIN);
        assert_eq!(c_i32(f64::NEG_INFINITY), i32::MIN);
        assert_eq!(c_i32(2147483647.5), 2147483647);
        assert_eq!(c_i32(2147483648.0), i32::MIN);
        assert_eq!(c_i32(-2147483649.0), i32::MIN);
    }

    #[test]
    fn polygon_with_a_repeated_vertex_stays_a_valid_rle() {
        // A zero-length edge makes rleFrPoly divide by zero. The result is
        // whatever the C produces; what must hold is that we do not panic and
        // that the run lengths still tile the image.
        let poly = [5.0, 5.0, 5.0, 5.0, 5.0, 20.0, 20.0, 20.0, 20.0, 5.0];
        let r = rle_fr_poly(&poly, 32, 32);
        assert_eq!((r.h, r.w), (32, 32));
        assert_eq!(r.cnts.iter().map(|&c| c as u64).sum::<u64>(), 32 * 32);
    }

    #[test]
    fn polygon_outside_the_image_is_clipped() {
        let r = rle_fr_poly(&[-50.0, -50.0, -50.0, 5.0, 5.0, 5.0, 5.0, -50.0], 20, 20);
        assert_eq!(r.cnts.iter().map(|&c| c as u64).sum::<u64>(), 400);
        assert!(r.area() <= 400);
    }

    #[test]
    fn string_round_trip_survives_the_delta_rule() {
        // `rleToString` subtracts cnts[i-2] from index 3 onward, so most
        // encoded values are signed deltas. Anything that mishandles the sign
        // extension breaks here rather than on some rare mask.
        for cnts in [
            vec![0u32],
            vec![0, 1],
            vec![5, 3, 5, 3, 5],
            vec![1_000_000, 1, 999_999, 2],
            vec![0, 1, 0, 1, 0, 1],
            vec![u32::MAX / 4, 7, 3, 100_000],
            // A *shrinking* run: cnts[3] < cnts[1] makes the delta negative,
            // which is the only way into the sign-extension branch. Every
            // other case above happens to produce non-negative deltas, so
            // without this line the branch is never executed and the test
            // passes with sign extension deleted. Real masks hit it
            // constantly — a run getting shorter is the common case.
            vec![10, 5, 3, 2],
            vec![7, 200, 3, 1, 500, 2],
        ] {
            let r = Rle::new(64, 64, cnts.clone());
            assert_eq!(Rle::from_str(&r.to_string(), 64, 64).cnts, cnts, "{cnts:?}");
        }
        // Guard the guard: at least one case must actually go negative.
        let has_negative = {
            let c = [10i64, 5, 3, 2];
            (3..c.len()).any(|i| c[i] - c[i - 2] < 0)
        };
        assert!(
            has_negative,
            "the corpus no longer exercises negative deltas"
        );
    }

    #[test]
    fn encode_compares_bytes_not_truthiness() {
        // A mask holding a 2 produces a transition between 1 and 2, exactly as
        // the C does. Treating it as "non-zero" would merge the runs.
        let r = Rle::encode(&[0u8, 0, 2, 2, 1, 1], 6, 1);
        assert_eq!(r.cnts, vec![2, 2, 2]);
    }

    #[test]
    fn encode_runs_across_block_boundaries() {
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 257] {
            for first in [0, 1, 2, 255] {
                for second in [0, 1, 2, 255] {
                    for split in 0..=len {
                        let mut mask = vec![first; split];
                        mask.resize(len, second);
                        let mut expected = Vec::new();
                        let (mut previous, mut count) = (0, 0);
                        for &value in &mask {
                            if value != previous {
                                expected.push(count);
                                count = 0;
                                previous = value;
                            }
                            count += 1;
                        }
                        expected.push(count);
                        assert_eq!(Rle::encode(&mask, len as u32, 1).cnts, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn area_sums_the_odd_runs() {
        assert_eq!(Rle::new(4, 4, vec![2, 3, 4, 5, 2]).area(), 8);
        assert_eq!(Rle::new(4, 4, vec![16]).area(), 0);
    }

    #[test]
    fn bbox_of_degenerate_rles() {
        // An odd count means the trailing run of ones is not closed; the C
        // drops it, and so do we.
        assert_eq!(Rle::new(10, 10, vec![]).to_bbox(), [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(Rle::new(10, 10, vec![100]).to_bbox(), [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn merge_of_one_is_a_copy_and_of_none_is_empty() {
        let a = Rle::new(4, 4, vec![2, 14]);
        assert_eq!(merge(std::slice::from_ref(&a), false), a);
        assert_eq!(merge(&[], false), Rle::default());
    }

    #[test]
    fn merge_of_mismatched_sizes_collapses() {
        let a = Rle::new(4, 4, vec![16]);
        let b = Rle::new(5, 5, vec![25]);
        assert_eq!(merge(&[a, b], false), Rle::default());
    }

    #[test]
    fn iou_of_mismatched_sizes_is_negative_one() {
        // The bounding boxes overlap, so the pair survives the bbox pre-pass
        // and reaches the size check — which is the branch under test.
        let a = Rle::encode(&[1u8; 100], 10, 10);
        let b = Rle::encode(&[1u8; 144], 12, 12);
        let mut out = vec![0.0f64; 1];
        rle_iou(&[a], &[b], &[0], &mut out);
        assert_eq!(out[0], -1.0);
    }

    #[test]
    fn disjoint_boxes_are_exactly_zero() {
        let dt = [[0.0, 0.0, 5.0, 5.0]];
        let gt = [[100.0, 100.0, 5.0, 5.0]];
        let mut out = vec![9.0; 1];
        bb_iou(&dt, &gt, &[0], &mut out);
        assert_eq!(out[0], 0.0);
    }

    #[test]
    fn the_iou_bound_never_touches_a_pair_that_could_match() {
        // The whole safety argument for `rle_iou_refs_above` is one claim: for
        // every pair whose exact IoU reaches the floor, the shortcut returns
        // that exact value, bit for bit; the rest may be replaced by 0.0
        // because the matcher only ever asks whether they clear the floor.
        //
        // Boxes rasterised into masks give a spread of overlaps on both sides
        // of any floor, and their exact IoUs are known independently, so this
        // checks the claim rather than checking the shortcut against itself.
        let (h, w) = (64u32, 64u32);
        let dts: Vec<Rle> = (0..12)
            .map(|i| rle_fr_bbox(&[i as f64 * 2.0, 0.0, 20.0, 20.0], h, w))
            .collect();
        let gts: Vec<Rle> = (0..7)
            .map(|j| rle_fr_bbox(&[0.0, j as f64 * 3.0, 20.0, 20.0], h, w))
            .collect();
        let d: Vec<&Rle> = dts.iter().collect();
        let g: Vec<&Rle> = gts.iter().collect();
        let iscrowd = vec![0u8; g.len()];

        let mut exact = vec![0.0; d.len() * g.len()];
        rle_iou_refs(&d, &g, &iscrowd, &mut exact);

        for &floor in &[0.05, 0.3, 0.5, 0.75, 0.95] {
            let mut fast = vec![0.0; d.len() * g.len()];
            rle_iou_refs_above(&d, &g, &iscrowd, floor, &mut fast);
            let mut skipped = 0;
            for k in 0..exact.len() {
                if exact[k] >= floor {
                    assert_eq!(
                        fast[k], exact[k],
                        "floor {floor}: pair {k} can match, so it must be exact"
                    );
                } else {
                    assert!(
                        fast[k] < floor,
                        "floor {floor}: pair {k} cannot match, but {} would let it",
                        fast[k]
                    );
                    if fast[k] != exact[k] {
                        skipped += 1;
                    }
                }
            }
            // A test that never takes the shortcut proves nothing about it.
            assert!(skipped > 0, "floor {floor} skipped no pair at all");
        }
    }

    #[test]
    fn a_zero_floor_disables_the_iou_bound_entirely() {
        // With a zero threshold the matcher stops skipping low values and
        // starts ranking them: it takes the ground truth with the largest IoU
        // among those that clear the floor. Substituting 0.0 for a real 0.37
        // would then change which one wins, so the shortcut has to be off.
        let (h, w) = (32u32, 32u32);
        let dts = [rle_fr_bbox(&[0.0, 0.0, 10.0, 10.0], h, w)];
        let gts = [
            rle_fr_bbox(&[8.0, 0.0, 10.0, 10.0], h, w),
            rle_fr_bbox(&[9.0, 0.0, 10.0, 10.0], h, w),
        ];
        let d: Vec<&Rle> = dts.iter().collect();
        let g: Vec<&Rle> = gts.iter().collect();
        let iscrowd = vec![0u8; g.len()];

        let mut exact = vec![0.0; 2];
        rle_iou_refs(&d, &g, &iscrowd, &mut exact);
        let mut zero = vec![0.0; 2];
        rle_iou_refs_above(&d, &g, &iscrowd, 0.0, &mut zero);
        assert_eq!(zero, exact);
        assert!(exact[0] > exact[1] && exact[1] > 0.0, "fixture must rank");
    }

    #[test]
    fn the_iou_bound_uses_the_crowd_denominator() {
        // A crowd divides by the detection's own area, not the union, so a
        // small detection inside a large crowd scores 1.0. Bounding it with the
        // union rule would compute ~area_dt/area_crowd, decide it cannot reach
        // the floor, and throw away a match that COCO says is perfect.
        let (h, w) = (64u32, 64u32);
        let dts = [rle_fr_bbox(&[10.0, 10.0, 4.0, 4.0], h, w)];
        let gts = [rle_fr_bbox(&[0.0, 0.0, 60.0, 60.0], h, w)];
        let d: Vec<&Rle> = dts.iter().collect();
        let g: Vec<&Rle> = gts.iter().collect();

        let mut crowd = vec![0.0; 1];
        rle_iou_refs_above(&d, &g, &[1], 0.5, &mut crowd);
        assert_eq!(crowd[0], 1.0, "detection lies wholly inside the crowd");

        let mut plain = vec![0.0; 1];
        rle_iou_refs_above(&d, &g, &[0], 0.5, &mut plain);
        assert_eq!(plain[0], 0.0, "16/3600 as a union cannot reach 0.5");
    }

    #[test]
    fn iou_matrix_is_row_major_over_detections() {
        // out[d * n + g]: callers index [detection, ground truth], and a
        // transposed matrix would silently pair the wrong objects.
        //
        // The off-diagonal entries must differ from each other, or the matrix
        // is symmetric and a transpose is invisible. A permutation of the same
        // boxes is not enough — it gives [[0,1],[1,0]], which is symmetric —
        // so dt1 overlaps gt0 only partially.
        let dt = [[50.0, 50.0, 10.0, 10.0], [0.0, 0.0, 10.0, 20.0]];
        let gt = [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 10.0, 10.0]];
        let mut out = vec![0.0; 4];
        bb_iou(&dt, &gt, &[0, 0], &mut out);
        assert_eq!(out[0], 0.0, "dt0 vs gt0");
        assert_eq!(out[1], 1.0, "dt0 vs gt1");
        assert_eq!(out[2], 0.5, "dt1 vs gt0: 100 of 200");
        assert_eq!(out[3], 0.0, "dt1 vs gt1");
        assert_ne!(out[1], out[2], "fixture must not be transpose-symmetric");
    }

    #[test]
    fn bbox_widens_to_the_full_column_when_a_run_crosses() {
        // `rleToBbox` sets ys = 0, ye = h-1 as soon as a run of ones spans a
        // column boundary, because the run then covers every row in between.
        // A mask built from a single block never triggers it.
        let (h, w) = (8u32, 8u32);
        let mut mask = vec![0u8; 64];
        // Column-major: a run from (x=2, y=6) through (x=4, y=1) wraps two
        // column boundaries.
        for i in (2 * 8 + 6)..(4 * 8 + 2) {
            mask[i] = 1;
        }
        let r = Rle::encode(&mask, h, w);
        let bb = r.to_bbox();
        assert_eq!(bb[0], 2.0, "x start");
        assert_eq!(bb[2], 3.0, "spans columns 2..4");
        assert_eq!([bb[1], bb[3]], [0.0, 8.0], "y extent widens to the column");
    }

    #[test]
    fn boundary_matches_repeated_zero_padded_erosion() {
        let mut seed = 11u64;
        for (h, w) in [(1, 1), (3, 2), (6, 7), (15, 23), (24, 16)] {
            for holes in [0, 1, 7, 127, 255] {
                let pixels: Vec<u8> = (0..h * w)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        u8::from((seed >> 56) as u8 >= holes)
                    })
                    .collect();
                let input = Rle::encode(&pixels, h as u32, w as u32);
                let diag = ((h * h + w * w) as f64).sqrt();
                let mut eroded = pixels.clone();
                for radius in 1..=9 {
                    let mut next = vec![0; h * w];
                    for x in 1..w - 1 {
                        for y in 1..h - 1 {
                            next[x * h + y] = u8::from((x - 1..=x + 1).all(|xx| {
                                eroded[xx * h + y - 1..=xx * h + y + 1]
                                    .iter()
                                    .all(|&v| v == 1)
                            }));
                        }
                    }
                    eroded = next;
                    let expected: Vec<u8> =
                        pixels.iter().zip(&eroded).map(|(p, e)| p - e).collect();
                    assert_eq!(
                        rle_to_boundary(&input, f64::from(radius) / diag),
                        Rle::encode(&expected, h as u32, w as u32)
                    );
                }
            }
        }
    }

    #[test]
    fn boundary_erosion_ignores_exterior_empty_columns() {
        // Include masks on both canvas edges, interior offsets, and widths
        // below, at and above the three-pixel erosion window.
        let (h, w) = (9, 17);
        for width in [1, 2, 3, 7, w] {
            for left in [0, (w - width) / 2, w - width] {
                let inside =
                    |x: usize, y: usize| x >= left && x < left + width && (1..h - 1).contains(&y);
                let solid: Vec<u8> = (0..h * w).map(|i| u8::from(inside(i / h, i % h))).collect();
                let rim: Vec<u8> = (0..h * w)
                    .map(|i| {
                        let (x, y) = (i / h, i % h);
                        u8::from(
                            inside(x, y)
                                && (x == left || x + 1 == left + width || y == 1 || y == h - 2),
                        )
                    })
                    .collect();
                let encode = |pixels: &[u8]| Rle::encode(pixels, h as u32, w as u32);
                assert_eq!(rle_to_boundary(&encode(&solid), 0.0), encode(&rim));
            }
        }
    }

    #[test]
    fn boundary_keeps_half_pixel_radius_rounding() {
        // The default ratio gives 12.5 on these COCO image dimensions.
        // A full mask leaves its 349-by-474 interior after 13 erosions.
        let solid = Rle::new(375, 500, vec![0, 375 * 500]);
        assert_eq!(rle_to_boundary(&solid, 0.02).area(), 375 * 500 - 349 * 474);
    }

    #[test]
    fn boundary_dilation_never_rounds_down_to_zero() {
        // round(0.02 * diag) is 0 for a small image; without the floor of 1
        // nothing erodes and the boundary comes out empty.
        let (h, w) = (10u32, 10u32);
        assert_eq!(
            (0.02f64 * ((h * h + w * w) as f64).sqrt()).round() as i64,
            0,
            "fixture must be small enough that the floor is what saves it"
        );
        let mut mask = vec![0u8; 100];
        for x in 2..8u32 {
            for y in 2..8u32 {
                mask[(x * h + y) as usize] = 1;
            }
        }
        let solid = Rle::encode(&mask, h, w);
        let boundary = rle_to_boundary(&solid, 0.02);
        // 6x6 block eroded once leaves 4x4; the rim is 36 - 16.
        assert_eq!(boundary.area(), 20);
    }

    #[test]
    fn boundary_is_the_rim_of_the_mask() {
        let (h, w) = (20u32, 20u32);
        let mut mask = vec![0u8; (h * w) as usize];
        for x in 5..15u32 {
            for y in 5..15u32 {
                mask[(x * h + y) as usize] = 1;
            }
        }
        let solid = Rle::encode(&mask, h, w);
        assert_eq!(solid.area(), 100);

        // dilation = round(0.02 * sqrt(20^2 + 20^2)) = 1, so a 10x10 block
        // erodes to 8x8 and the rim is 100 - 64.
        let boundary = rle_to_boundary(&solid, 0.02);
        assert_eq!(boundary.area(), 36);
    }

    #[test]
    fn run_arrays_carry_no_capacity_slack() {
        // The RLEs are the bulk of live memory on a segmentation run, and they
        // are built by pushing, so trimming is what keeps them from costing
        // twice what they need.
        let r = rle_fr_poly(&[0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 0.0], 64, 64);
        assert_eq!(r.cnts.len(), r.cnts.capacity());
        let s = Rle::from_str(&r.to_string(), 64, 64);
        assert_eq!(s.cnts.len(), s.cnts.capacity());
    }

    #[test]
    fn scratch_reuse_does_not_change_results() {
        // PolyScratch is shared across polygons for speed; a stale buffer
        // would leak one polygon's trace into the next.
        let polys: [&[f64]; 3] = [
            &[0.0, 0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 0.0],
            &[2.0, 3.0, 2.0, 19.0, 17.0, 19.0, 17.0, 3.0],
            &[1.0, 1.0, 1.0, 4.0, 4.0, 4.0],
        ];
        let fresh: Vec<Rle> = polys.iter().map(|p| rle_fr_poly(p, 32, 32)).collect();
        let mut scratch = PolyScratch::default();
        let reused: Vec<Rle> = polys
            .iter()
            .map(|p| rle_fr_poly_into(p, 32, 32, &mut scratch))
            .collect();
        assert_eq!(fresh, reused);
    }
    /// Every value class the arithmetic can meet, so lanes that select
    /// against the overlap tests, NaN coordinates and signed zeros are all
    /// compared with the scalar kernel.
    fn awkward_boxes(n: usize, seed: u64) -> Vec<[f64; 4]> {
        let specials = [
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e-300,
            -1e-300,
            1e300,
            f64::MIN_POSITIVE / 4.0,
            3.0,
            -3.0,
        ];
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 11
        };
        (0..n)
            .map(|_| {
                let mut b = [0.0; 4];
                for v in &mut b {
                    let r = next();
                    *v = if r % 7 == 0 {
                        specials[(r / 7) as usize % specials.len()]
                    } else {
                        // Coarse grid values make exact touches and ties common.
                        ((r % 64) as f64 - 8.0) * 0.5
                    };
                }
                b
            })
            .collect()
    }

    #[test]
    fn branch_free_bbox_iou_matches_the_scalar_kernel() {
        for seed in 0..40u64 {
            let boxes = awkward_boxes(48, seed);
            let crowd: Vec<bool> = (0..48).map(|i| (i * 7 + seed as usize) % 5 == 0).collect();
            let dt_idx: Vec<u32> = (0..(seed as u32 % 23 + 1))
                .map(|i| (i * 5 + 1) % 48)
                .collect();
            let gt_idx: Vec<u32> = (0..(seed as u32 % 9 + 1))
                .map(|i| (i * 11 + 3) % 48)
                .collect();
            let (m, n) = (dt_idx.len(), gt_idx.len());
            let mut expected = vec![0.0; m * n];
            for (g, &gi) in gt_idx.iter().enumerate() {
                let gbox = &boxes[gi as usize];
                for (d, &di) in dt_idx.iter().enumerate() {
                    expected[d * n + g] = bbox_overlap(
                        &boxes[di as usize],
                        gbox,
                        gbox[2] * gbox[3],
                        crowd[gi as usize],
                    );
                }
            }
            let mut got = vec![-1.0; m * n];
            let mut best = Vec::new();
            bb_iou_indexed_best(
                &boxes,
                &boxes,
                &dt_idx,
                &gt_idx,
                &crowd,
                &mut got,
                Some(&mut best),
            );
            let same = |a: &[f64], b: &[f64]| {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            };
            assert!(same(&expected, &got), "seed {seed}");
            let folded: Vec<f64> = expected
                .chunks_exact(n)
                .map(|row| {
                    row.iter().fold(f64::NEG_INFINITY, |b, &v| {
                        if b.is_nan() || v.is_nan() || v > b {
                            v
                        } else {
                            b
                        }
                    })
                })
                .collect();
            assert!(same(&folded, &best), "best, seed {seed}");
            // Both compiled versions of the kernel, whichever one dispatch picks.
            let mut columns = BoxColumns::default();
            columns.gather(&boxes, &dt_idx);
            let cols = [
                &columns.x1[..],
                &columns.y1[..],
                &columns.x2[..],
                &columns.y2[..],
                &columns.area[..],
            ];
            let transpose = |rows: &[f64]| {
                let mut t = vec![0.0; m * n];
                for (g, row) in rows.chunks_exact(m).enumerate() {
                    for (d, &v) in row.iter().enumerate() {
                        t[d * n + g] = v;
                    }
                }
                t
            };
            let mut rows = vec![0.0; m * n];
            overlap_rows(cols, &boxes, &gt_idx, &crowd, &mut rows);
            assert!(same(&expected, &transpose(&rows)), "baseline, seed {seed}");
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let mut rows = vec![0.0; m * n];
                unsafe { overlap_rows_avx2(cols, &boxes, &gt_idx, &crowd, &mut rows) };
                assert!(same(&expected, &transpose(&rows)), "avx2, seed {seed}");
            }
        }
    }

    #[test]
    fn indexed_bbox_iou_preserves_permutations_repeats_and_crowds() {
        let boxes = [
            [0.0, 0.0, 8.0, 8.0],
            [2.0, 1.0, 3.0, 4.0],
            [-1.0, -2.0, 0.0, 3.0],
            [50.0, 60.0, 2.0, 2.0],
        ];
        let crowd = [false, true, false, true];
        for (di, gi) in [
            (vec![3u32, 1, 0, 1], vec![1u32, 0, 2, 1]),
            (vec![], vec![0]),
            (vec![1], vec![]),
        ] {
            let d: Vec<_> = di.iter().map(|&i| boxes[i as usize]).collect();
            let g: Vec<_> = gi.iter().map(|&i| boxes[i as usize]).collect();
            let c: Vec<_> = gi.iter().map(|&i| crowd[i as usize] as u8).collect();
            let mut gathered = vec![0.0; di.len() * gi.len()];
            let mut borrowed = gathered.clone();
            bb_iou(&d, &g, &c, &mut gathered);
            bb_iou_indexed(&boxes, &boxes, &di, &gi, &crowd, &mut borrowed);
            assert!(gathered
                .iter()
                .zip(&borrowed)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
