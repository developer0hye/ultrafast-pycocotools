//! Precision, recall and F1 from per-detection outcomes.
//!
//! The input is what [`Evaluator::outcomes`](crate::eval::Evaluator::outcomes)
//! reports: one outcome byte per detection and IoU threshold, the same bytes
//! accumulation reads, plus the non-ignored ground truth per category. Counting
//! them, rather than matching again, keeps these numbers consistent with AP.
//!
//! A score threshold applies *after* matching, which equals matching only the
//! detections that pass it: matching visits an (image, category)'s detections
//! in stable descending score order and each match depends only on earlier
//! detections; `score >= s` keeps a prefix of that order (ties at `s` are all
//! kept and adjacent, NaN sorts last and fails), and a prefix matches the same
//! without the rest. `maxDets` truncation is a prefix too.
//!
//! The arithmetic is fixed so that every caller gets the same bits:
//! `tp / (tp + fp)` and `tp / (tp + fn)` divide integer counts converted once,
//! `f1 = (2 * p * r) / (p + r)`, zero denominators give 0, and the macro mean
//! sums categories one at a time in ascending category id, then divides.

use crate::eval::{desc_key, FALSE_POSITIVE, IGNORED, TRUE_POSITIVE};
use rayon::prelude::*;

/// Which detections count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    /// Every detection, NaN scores included.
    All,
    /// `score >= threshold`.
    AtLeast(f64),
    /// Per IoU threshold, the score cut that maximizes F1 (`micro`, or macro).
    BestF1 { micro: bool },
}

/// Per-category, micro and macro values. `T x R` arrays are threshold-major.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    /// `R` reported category ids, ascending.
    pub category_ids: Vec<i64>,
    /// `T`; `-inf` for [`Cut::All`], `+inf` when a sweep has nothing to keep.
    pub score_thr: Vec<f64>,
    pub tp: Vec<i64>,
    pub fp: Vec<i64>,
    pub fn_: Vec<i64>,
    pub precision: Vec<f64>,
    pub recall: Vec<f64>,
    pub f1: Vec<f64>,
    /// `T` each.
    pub micro_tp: Vec<i64>,
    pub micro_fp: Vec<i64>,
    pub micro_fn: Vec<i64>,
    pub micro_precision: Vec<f64>,
    pub micro_recall: Vec<f64>,
    pub micro_f1: Vec<f64>,
    pub macro_precision: Vec<f64>,
    pub macro_recall: Vec<f64>,
    pub macro_f1: Vec<f64>,
}

#[inline]
fn divide(num: f64, den: f64) -> f64 {
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Precision, recall and F1 of one set of counts.
#[inline]
pub fn ratios(tp: i64, fp: i64, fn_: i64) -> (f64, f64, f64) {
    let precision = divide(tp as f64, (tp + fp) as f64);
    let recall = divide(tp as f64, (tp + fn_) as f64);
    let f1 = divide(2.0 * precision * recall, precision + recall);
    (precision, recall, f1)
}

/// F1 as `2 tp / (2 tp + fp + fn)`: one rounding of exact integers, so within
/// eps/2 of the real F1, while [`ratios`] rounds five times and lands within
/// 3 eps of it. Only the macro sweep's running sum uses it; the gap is part of
/// [`sweep_tolerance`].
#[inline]
fn quick_f1(tp: i64, fp: i64, fn_: i64) -> f64 {
    divide((2 * tp) as f64, (2 * tp + fp + fn_) as f64)
}

/// The distinct ids of `a` and `b`, ascending, and each entry's position
/// among them. Category ids are small integers in practice, so a table over
/// their range replaces sorting one id per entry.
pub fn category_slots(a: &[i64], b: &[i64]) -> (Vec<i64>, Vec<u32>, Vec<u32>) {
    let all = || a.iter().chain(b);
    let (lo, hi) = all().fold((i64::MAX, i64::MIN), |(lo, hi), &c| (lo.min(c), hi.max(c)));
    // The table is worth it only when it is not much larger than the input,
    // the same rule `Grouping::build` uses for its counting sort.
    let limit = 4 * (a.len() + b.len()) as i64 + 1024;
    if lo <= hi && hi.checked_sub(lo).is_some_and(|span| span < limit) {
        let mut slot = vec![u32::MAX; (hi - lo + 1) as usize];
        for &c in all() {
            slot[(c - lo) as usize] = 0;
        }
        let mut ids = Vec::new();
        for (offset, entry) in slot.iter_mut().enumerate() {
            if *entry == 0 {
                *entry = ids.len() as u32;
                ids.push(lo + offset as i64);
            }
        }
        let map = |v: &[i64]| v.iter().map(|&c| slot[(c - lo) as usize]).collect();
        return (ids, map(a), map(b));
    }
    let mut ids: Vec<i64> = all().copied().collect();
    ids.sort_unstable();
    ids.dedup();
    let map = |v: &[i64]| {
        v.iter()
            .map(|c| ids.binary_search(c).expect("collected above") as u32)
            .collect()
    };
    let (sa, sb) = (map(a), map(b));
    (ids, sa, sb)
}

/// Left-to-right mean, 0 when empty.
fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = 0.0;
    let mut n = 0usize;
    for v in values {
        total += v;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        total / n as f64
    }
}

/// Summarize detections given as category ids, scores and `D x T` outcomes,
/// with `(category id, non-ignored ground truth)` pairs.
///
/// Categories are reported when they have non-ignored ground truth or a
/// detection that is not ignored at some threshold; macro values average the
/// reported categories with ground truth. `exhaustive` evaluates every cut of
/// a macro sweep exactly instead of only the candidates (for tests).
#[allow(clippy::too_many_arguments)]
pub fn summarize(
    det_cat: &[i64],
    score: &[f64],
    outcome: &[u8],
    t_n: usize,
    gt_cat: &[i64],
    npig_in: &[i64],
    cut: Cut,
    exhaustive: bool,
) -> Summary {
    let d_n = score.len();
    assert_eq!(det_cat.len(), d_n);
    assert_eq!(outcome.len(), d_n * t_n);
    assert_eq!(gt_cat.len(), npig_in.len());

    // Every category id seen, ascending, and each detection's index into it.
    let (ids, cat, gt_slot) = category_slots(det_cat, gt_cat);
    let k_n = ids.len();
    let mut npig = vec![0i64; k_n];
    for (&k, &v) in gt_slot.iter().zip(npig_in) {
        npig[k as usize] += v;
    }
    let sequential = crate::eval::run_on_caller(score.len());
    let score_thr: Vec<f64> = match cut {
        Cut::All => vec![f64::NEG_INFINITY; t_n],
        Cut::AtLeast(v) => vec![v; t_n],
        Cut::BestF1 { micro } => best_thresholds(
            &cat, score, outcome, t_n, &npig, micro, exhaustive, sequential,
        ),
    };

    let all_have_gt = npig.iter().all(|&n| n > 0);
    // Single fused pass over `outcome` for `counted` (only when some category
    // lacks GT) and `K x T` (category-major) branchless TP/FP counts.
    let (counted, tp_kt, fp_kt) = if t_n == 0 {
        (vec![false; k_n], Vec::new(), Vec::new())
    } else {
        let count_range = |start: usize, end: usize| {
            let mut counted = if all_have_gt {
                Vec::new()
            } else {
                vec![false; k_n]
            };
            let mut tp = vec![0i64; k_n * t_n];
            let mut fp = vec![0i64; k_n * t_n];
            let check_thr = cut != Cut::All;
            if t_n == 1 {
                let thr0 = score_thr[0];
                for d in start..end {
                    let o = outcome[d];
                    if o == IGNORED {
                        continue;
                    }
                    let k = cat[d] as usize;
                    if !all_have_gt {
                        counted[k] = true;
                    }
                    // `!(s >= thr)` rather than `s < thr`: a NaN score fails a threshold.
                    #[allow(clippy::neg_cmp_op_on_partial_ord)]
                    if check_thr && !(score[d] >= thr0) {
                        continue;
                    }
                    tp[k] += (o == TRUE_POSITIVE) as i64;
                    fp[k] += (o == FALSE_POSITIVE) as i64;
                }
            } else {
                for d in start..end {
                    let k = cat[d] as usize;
                    let s = score[d];
                    let base = k * t_n;
                    let row = &outcome[d * t_n..(d + 1) * t_n];
                    let mut any = false;
                    for t in 0..t_n {
                        let o = row[t];
                        any |= o != IGNORED;
                        #[allow(clippy::neg_cmp_op_on_partial_ord)]
                        let pass = (!check_thr || s >= score_thr[t]) as i64;
                        tp[base + t] += pass & ((o == TRUE_POSITIVE) as i64);
                        fp[base + t] += pass & ((o == FALSE_POSITIVE) as i64);
                    }
                    if !all_have_gt && any {
                        counted[k] = true;
                    }
                }
            }
            (counted, tp, fp)
        };

        if sequential || d_n < 8192 {
            count_range(0, d_n)
        } else {
            let chunk = (d_n / (rayon::current_num_threads() * 4)).max(4096);
            let n_chunks = d_n.div_ceil(chunk);
            (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let s = c * chunk;
                    let e = (s + chunk).min(d_n);
                    count_range(s, e)
                })
                .reduce(
                    || {
                        (
                            if all_have_gt {
                                Vec::new()
                            } else {
                                vec![false; k_n]
                            },
                            vec![0i64; k_n * t_n],
                            vec![0i64; k_n * t_n],
                        )
                    },
                    |mut a, b| {
                        for (ac, bc) in a.0.iter_mut().zip(b.0) {
                            *ac |= bc;
                        }
                        for (at, bt) in a.1.iter_mut().zip(b.1) {
                            *at += bt;
                        }
                        for (af, bf) in a.2.iter_mut().zip(b.2) {
                            *af += bf;
                        }
                        a
                    },
                )
        }
    };

    let reported: Vec<usize> = if all_have_gt {
        (0..k_n).collect()
    } else {
        (0..k_n).filter(|&k| npig[k] > 0 || counted[k]).collect()
    };
    let r_n = reported.len();
    let mut out = Summary {
        category_ids: reported.iter().map(|&k| ids[k]).collect(),
        score_thr,
        ..Summary::default()
    };
    out.tp.reserve(t_n * r_n);
    out.fp.reserve(t_n * r_n);
    out.fn_.reserve(t_n * r_n);
    out.precision.reserve(t_n * r_n);
    out.recall.reserve(t_n * r_n);
    out.f1.reserve(t_n * r_n);
    for t in 0..t_n {
        let (mut mtp, mut mfp, mut mfn) = (0i64, 0i64, 0i64);
        let row = out.precision.len();
        for &k in &reported {
            let tp_k = tp_kt[k * t_n + t];
            let fp_k = fp_kt[k * t_n + t];
            let f = npig[k] - tp_k;
            let (p, r, f1) = ratios(tp_k, fp_k, f);
            out.tp.push(tp_k);
            out.fp.push(fp_k);
            out.fn_.push(f);
            out.precision.push(p);
            out.recall.push(r);
            out.f1.push(f1);
            mtp += tp_k;
            mfp += fp_k;
            mfn += f;
        }
        let (p, r, f1) = ratios(mtp, mfp, mfn);
        out.micro_tp.push(mtp);
        out.micro_fp.push(mfp);
        out.micro_fn.push(mfn);
        out.micro_precision.push(p);
        out.micro_recall.push(r);
        out.micro_f1.push(f1);
        let with_gt = |values: &[f64]| {
            mean(
                reported
                    .iter()
                    .enumerate()
                    .filter(|&(_, &k)| npig[k] > 0)
                    .map(|(j, _)| values[row + j]),
            )
        };
        let mp = with_gt(&out.precision);
        let mr = with_gt(&out.recall);
        let mf = with_gt(&out.f1);
        out.macro_precision.push(mp);
        out.macro_recall.push(mr);
        out.macro_f1.push(mf);
    }
    debug_assert_eq!(out.tp.len(), t_n * r_n);
    out
}

/// Inverse of [`desc_key`] for any non-NaN score other than `-0.0`.
#[inline]
fn undesc_key(key: u64) -> f64 {
    let ascending = !key;
    let bits = if ascending >> 63 == 1 {
        ascending & !(1u64 << 63)
    } else {
        key
    };
    f64::from_bits(bits)
}

/// Self-contained 16-byte detection for fast threshold sweeps (`t_n <= 16` and
/// no `-0.0` scores), avoiding post-sort random gathers of `score`/`cat`/`outcome`.
#[derive(Clone, Copy)]
struct PackedEntry {
    key: u64,
    /// Two bits per threshold `t`: 0 = IGNORED, 1 = TRUE_POSITIVE, 2 = FALSE_POSITIVE.
    packed: u32,
    /// Macro column index (`u32::MAX` when the category has no ground truth).
    col: u32,
}

#[allow(clippy::too_many_arguments)]
fn best_thresholds_packed(
    cat: &[u32],
    score: &[f64],
    outcome: &[u8],
    t_n: usize,
    npig: &[i64],
    micro: bool,
    exhaustive: bool,
    sequential: bool,
) -> Option<Vec<f64>> {
    const NEG_ZERO_BITS: u64 = (-0.0f64).to_bits();
    let d_n = score.len();
    let mut column = Vec::new();
    let mut npig_gt = Vec::new();
    if !micro {
        column.resize(npig.len(), u32::MAX);
        for (k, &v) in npig.iter().enumerate() {
            if v > 0 {
                column[k] = npig_gt.len() as u32;
                npig_gt.push(v);
            }
        }
    }

    let pack_range = |start: usize, end: usize| -> Option<Vec<PackedEntry>> {
        let mut out = Vec::with_capacity(end - start);
        if t_n == 1 {
            for d in start..end {
                let s = score[d];
                if s.to_bits() == NEG_ZERO_BITS {
                    return None;
                }
                if s.is_nan() {
                    continue;
                }
                let packed = (outcome[d] as u32).min(2);
                if packed == 0 {
                    continue;
                }
                let col = if micro { 0 } else { column[cat[d] as usize] };
                out.push(PackedEntry {
                    key: desc_key(s),
                    packed,
                    col,
                });
            }
        } else {
            for d in start..end {
                let s = score[d];
                if s.to_bits() == NEG_ZERO_BITS {
                    return None;
                }
                if s.is_nan() {
                    continue;
                }
                let row = &outcome[d * t_n..(d + 1) * t_n];
                let mut packed = 0u32;
                for (t, &o) in row.iter().enumerate() {
                    packed |= (o as u32).min(2) << (2 * t);
                }
                if packed == 0 {
                    continue;
                }
                let col = if micro { 0 } else { column[cat[d] as usize] };
                out.push(PackedEntry {
                    key: desc_key(s),
                    packed,
                    col,
                });
            }
        }
        Some(out)
    };

    let mut entries: Vec<PackedEntry> = if sequential || d_n < 16_384 {
        pack_range(0, d_n)?
    } else {
        let chunk = (d_n / (rayon::current_num_threads() * 4)).max(8192);
        let n_chunks = d_n.div_ceil(chunk);
        let parts: Vec<Option<Vec<PackedEntry>>> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let s = c * chunk;
                let e = (s + chunk).min(d_n);
                pack_range(s, e)
            })
            .collect();
        let parts: Vec<Vec<PackedEntry>> = parts.into_iter().collect::<Option<_>>()?;
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total);
        for p in parts {
            merged.extend_from_slice(&p);
        }
        merged
    };

    if entries.is_empty() {
        return Some(vec![f64::INFINITY; t_n]);
    }
    // DESIGN.md rule 2 exception: `entries` contains no `NaN` and no `-0.0`,
    // so every equal-key entry has identical `f64` bits. Within a tied-score
    // group, micro counts are exact integer sums; in macro mode, the running
    // F1 sum depends on `dirty` order only within `sweep_tolerance`, and the
    // final cut decision uses exact integer counts at group boundaries. Thus
    // unstable sort by `key` is bit-identical to stable sort and avoids
    // allocating a merge buffer.
    if !sequential && entries.len() >= 8192 {
        entries.par_sort_unstable_by_key(|e| e.key);
    } else {
        entries.sort_unstable_by_key(|e| e.key);
    }

    let npig_total: i64 = npig.iter().sum();
    let res = if micro {
        if sequential || t_n == 1 {
            best_micro_packed_range(&entries, 0, t_n, npig_total)
        } else {
            let threads = rayon::current_num_threads().min(t_n);
            let step = t_n.div_ceil(threads);
            let ranges: Vec<(usize, usize)> = (0..t_n)
                .step_by(step)
                .map(|t0| (t0, (t0 + step).min(t_n)))
                .collect();
            ranges
                .into_par_iter()
                .flat_map(|(t0, t1)| best_micro_packed_range(&entries, t0, t1, npig_total))
                .collect()
        }
    } else if sequential || t_n == 1 {
        (0..t_n)
            .map(|t| best_macro_packed(&entries, t, &npig_gt, exhaustive))
            .collect()
    } else {
        (0..t_n)
            .into_par_iter()
            .map(|t| best_macro_packed(&entries, t, &npig_gt, exhaustive))
            .collect()
    };
    Some(res)
}

/// Branchless multi-threshold micro F1 sweep over [`PackedEntry`] for
/// thresholds `t0..t1` in one pass, with exact division-free pruning:
/// `ratios(tp, fp, npig_total - tp).2 <= (2 * tp) / (tp + fp + npig_total) + 4 * eps`,
/// so `2 * tp <= (top - 16 * eps) * (tp + fp + npig_total)` cannot beat `top`.
fn best_micro_packed_range(
    entries: &[PackedEntry],
    t0: usize,
    t1: usize,
    npig_total: i64,
) -> Vec<f64> {
    let m = t1 - t0;
    let shift0 = 2 * t0;
    let mut tp = [0i64; 16];
    let mut fp = [0i64; 16];
    let mut prev_tot = [0i64; 16];
    let mut has_any = [false; 16];
    let mut top = [f64::NEG_INFINITY; 16];
    let mut rhs = [f64::NEG_INFINITY; 16];
    let mut best_key = [0u64; 16];

    #[inline(always)]
    fn eval_cut(
        tp: i64,
        fp: i64,
        npig_total: i64,
        key: u64,
        top: &mut f64,
        rhs_coeff: &mut f64,
        best_key: &mut u64,
    ) {
        if *top >= 0.0 {
            if tp == 0 || npig_total == 0 {
                return;
            }
            let num = 2.0 * tp as f64;
            let den = tp as f64 + fp as f64 + npig_total as f64;
            if num <= *rhs_coeff * den {
                return;
            }
        }
        let (_, _, f1) = ratios(tp, fp, npig_total - tp);
        if f1 > *top {
            *top = f1;
            *rhs_coeff = f1 - 16.0 * f64::EPSILON;
            *best_key = key;
        }
    }

    let mut group_key = entries[0].key;
    for e in entries {
        if e.key != group_key {
            for j in 0..m {
                let tot = tp[j] + fp[j];
                if tot != prev_tot[j] {
                    prev_tot[j] = tot;
                    has_any[j] = true;
                    eval_cut(
                        tp[j],
                        fp[j],
                        npig_total,
                        group_key,
                        &mut top[j],
                        &mut rhs[j],
                        &mut best_key[j],
                    );
                }
            }
            group_key = e.key;
        }
        let mut p = e.packed >> shift0;
        for j in 0..m {
            tp[j] += (p & 1) as i64;
            fp[j] += ((p >> 1) & 1) as i64;
            p >>= 2;
        }
    }
    for j in 0..m {
        let tot = tp[j] + fp[j];
        if tot != prev_tot[j] {
            has_any[j] = true;
            eval_cut(
                tp[j],
                fp[j],
                npig_total,
                group_key,
                &mut top[j],
                &mut rhs[j],
                &mut best_key[j],
            );
        }
    }
    (0..m)
        .map(|j| {
            if has_any[j] {
                undesc_key(best_key[j])
            } else {
                f64::INFINITY
            }
        })
        .collect()
}

/// Macro F1 sweep over [`PackedEntry`] with per-cut batched `quick_f1` updates
/// and online candidate pruning.
fn best_macro_packed(
    entries: &[PackedEntry],
    t: usize,
    npig_gt: &[i64],
    exhaustive: bool,
) -> f64 {
    let shift = 2 * t;
    let n_gt = npig_gt.len();
    if exhaustive {
        let mut tp = vec![0i64; n_gt];
        let mut fp = vec![0i64; n_gt];
        let mut has_group = false;
        let mut group_key = 0u64;
        let mut top = f64::NEG_INFINITY;
        let mut best_key = 0u64;
        for e in entries {
            let o = (e.packed >> shift) & 3;
            if o == 0 {
                continue;
            }
            if has_group {
                if e.key != group_key {
                    let value =
                        mean((0..n_gt).map(|c| ratios(tp[c], fp[c], npig_gt[c] - tp[c]).2));
                    if value > top {
                        top = value;
                        best_key = group_key;
                    }
                    group_key = e.key;
                }
            } else {
                has_group = true;
                group_key = e.key;
            }
            if e.col != u32::MAX {
                let k = e.col as usize;
                tp[k] += (o & 1) as i64;
                fp[k] += (o >> 1) as i64;
            }
        }
        if !has_group {
            return f64::INFINITY;
        }
        let value = mean((0..n_gt).map(|c| ratios(tp[c], fp[c], npig_gt[c] - tp[c]).2));
        if value > top {
            best_key = group_key;
        }
        return undesc_key(best_key);
    }

    let mut tp = vec![0i64; n_gt];
    let mut fp = vec![0i64; n_gt];
    let mut f1 = vec![0.0f64; n_gt];
    let mut in_dirty = vec![0u8; n_gt];
    let mut dirty: Vec<u32> = Vec::with_capacity(n_gt.min(256));
    let prune_margin = 4.0 * sweep_tolerance(entries.len(), n_gt);
    let mut cands: Vec<(usize, u64, f64)> = Vec::with_capacity(64);

    let mut total = 0.0f64;
    let mut top = f64::NEG_INFINITY;
    let mut n_kept = 0usize;
    let mut any_gt_ever = false;
    let mut has_group = false;
    let mut first_group_key: Option<u64> = None;
    let mut group_key = 0u64;
    let mut group_end_pos = 0usize;

    #[allow(clippy::too_many_arguments)]
    let flush_group = |end_pos: usize,
                       key: u64,
                       dirty: &mut Vec<u32>,
                       in_dirty: &mut [u8],
                       tp: &[i64],
                       fp: &[i64],
                       f1: &mut [f64],
                       total: &mut f64,
                       top: &mut f64,
                       cands: &mut Vec<(usize, u64, f64)>,
                       first_group_key: &mut Option<u64>| {
        let first = first_group_key.is_none();
        if first {
            *first_group_key = Some(key);
        }
        // Keep the very first cut even when it only touches `npig == 0`
        // categories: if every later cut also achieves macro F1 == 0, ties
        // go to the highest threshold (cut 0), matching `best_macro_cut`.
        if dirty.is_empty() && !first {
            return;
        }
        for &k in dirty.iter() {
            let k = k as usize;
            in_dirty[k] = 0;
            let after = quick_f1(tp[k], fp[k], npig_gt[k] - tp[k]);
            *total += after - f1[k];
            f1[k] = after;
        }
        dirty.clear();
        let cur = *total;
        if cur > *top + prune_margin {
            cands.clear();
            *top = cur;
            cands.push((end_pos, key, cur));
        } else if cur > *top {
            *top = cur;
            cands.push((end_pos, key, cur));
        } else if cur >= *top - prune_margin {
            cands.push((end_pos, key, cur));
        }
    };

    for (pos, e) in entries.iter().enumerate() {
        let o = (e.packed >> shift) & 3;
        if o == 0 {
            continue;
        }
        if has_group {
            if e.key != group_key {
                flush_group(
                    group_end_pos,
                    group_key,
                    &mut dirty,
                    &mut in_dirty,
                    &tp,
                    &fp,
                    &mut f1,
                    &mut total,
                    &mut top,
                    &mut cands,
                    &mut first_group_key,
                );
                group_key = e.key;
            }
        } else {
            has_group = true;
            group_key = e.key;
        }
        group_end_pos = pos;
        n_kept += 1;
        if e.col != u32::MAX {
            let k = e.col as usize;
            tp[k] += (o & 1) as i64;
            fp[k] += (o >> 1) as i64;
            if in_dirty[k] == 0 {
                in_dirty[k] = 1;
                dirty.push(e.col);
            }
            any_gt_ever = true;
        }
    }
    if !has_group {
        return f64::INFINITY;
    }
    flush_group(
        group_end_pos,
        group_key,
        &mut dirty,
        &mut in_dirty,
        &tp,
        &fp,
        &mut f1,
        &mut total,
        &mut top,
        &mut cands,
        &mut first_group_key,
    );
    if n_gt == 0 || !any_gt_ever {
        return undesc_key(first_group_key.unwrap());
    }

    let margin = 2.0 * sweep_tolerance(n_kept, n_gt);
    cands.retain(|&(_, _, run)| run >= top - margin);

    tp.fill(0);
    fp.fill(0);
    let mut best_val = f64::NEG_INFINITY;
    let mut best_key = cands[0].1;
    let mut cand_i = 0usize;
    let last_pos = cands.last().unwrap().0;
    for (pos, e) in entries[..=last_pos].iter().enumerate() {
        let o = (e.packed >> shift) & 3;
        if o != 0 && e.col != u32::MAX {
            let k = e.col as usize;
            tp[k] += (o & 1) as i64;
            fp[k] += (o >> 1) as i64;
        }
        if pos == cands[cand_i].0 {
            let value = mean((0..n_gt).map(|c| ratios(tp[c], fp[c], npig_gt[c] - tp[c]).2));
            if value > best_val {
                best_val = value;
                best_key = cands[cand_i].1;
            }
            cand_i += 1;
        }
    }
    undesc_key(best_key)
}

/// The score cut that maximizes F1 at each IoU threshold.
///
/// Candidates are the distinct scores of detections that count (not ignored,
/// not NaN), so a cut never splits tied scores. Ties in F1 go to the highest
/// threshold; with nothing to keep the threshold is `+inf`.
#[allow(clippy::too_many_arguments)]
fn best_thresholds(
    cat: &[u32],
    score: &[f64],
    outcome: &[u8],
    t_n: usize,
    npig: &[i64],
    micro: bool,
    exhaustive: bool,
    sequential: bool,
) -> Vec<f64> {
    if t_n == 0 {
        return Vec::new();
    }
    if t_n <= 16 {
        if let Some(res) = best_thresholds_packed(
            cat, score, outcome, t_n, npig, micro, exhaustive, sequential,
        ) {
            return res;
        }
    }
    best_thresholds_fallback(
        cat, score, outcome, t_n, npig, micro, exhaustive, sequential,
    )
}

/// Previous reference / fallback sweep (`t_n > 16` or `-0.0` present):
/// stable sort once and sweep per threshold.
#[allow(clippy::too_many_arguments)]
fn best_thresholds_fallback(
    cat: &[u32],
    score: &[f64],
    outcome: &[u8],
    t_n: usize,
    npig: &[i64],
    micro: bool,
    exhaustive: bool,
    sequential: bool,
) -> Vec<f64> {
    let mut keyed: Vec<(u64, u32)> = score
        .iter()
        .enumerate()
        .map(|(d, &s)| (desc_key(s), d as u32))
        .collect();
    if !sequential && keyed.len() >= 8192 {
        keyed.par_sort_by_key(|&(key, _)| key);
    } else {
        keyed.sort_by_key(|&(key, _)| key);
    }
    // Gathered once in sorted order, so every pass below reads sequentially.
    let s_score: Vec<f64> = keyed.iter().map(|&(_, d)| score[d as usize]).collect();
    let s_cat: Vec<u32> = keyed.iter().map(|&(_, d)| cat[d as usize]).collect();
    let s_out: Vec<u8> = if t_n == 1 {
        keyed.iter().map(|&(_, d)| outcome[d as usize]).collect()
    } else {
        let mut rows = Vec::with_capacity(outcome.len());
        for &(_, d) in &keyed {
            rows.extend_from_slice(&outcome[d as usize * t_n..(d as usize + 1) * t_n]);
        }
        rows
    };
    drop(keyed);
    // Filtering a strictly distinct stream cannot introduce a score tie.
    // In that case each live detection is its own cutoff at every IoU.
    let distinct_macro = !micro && s_score.windows(2).all(|pair| pair[0] != pair[1]);
    let npig_total: i64 = npig.iter().sum();
    // Thresholds are independent; each computes only its own value. Small
    // inputs stay on the calling thread, as `outcomes()` does.
    let per_threshold = |t: usize| {
        if distinct_macro {
            let (mut cats, mut hits, mut positions) = (Vec::new(), Vec::new(), Vec::new());
            for (i, &s) in s_score.iter().enumerate() {
                let o = s_out[i * t_n + t];
                if o != IGNORED && !s.is_nan() {
                    positions.push(i as u32);
                    cats.push(s_cat[i]);
                    hits.push(o == TRUE_POSITIVE);
                }
            }
            if positions.is_empty() {
                return f64::INFINITY;
            }
            let pick = best_macro_cut(&cats, &hits, positions.len(), |j| j, npig, exhaustive);
            return s_score[positions[pick] as usize];
        }

        // Each distinct live score is one cut. Visit tied detections in stable
        // order and keep the last live score's bits (including signed zero).
        let (mut cuts, mut scores) = (Vec::new(), Vec::new());
        let (mut cats, mut hits) = (Vec::new(), Vec::new());
        let (mut count, mut tp) = (0usize, 0i64);
        let (mut top, mut best) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut previous = None;
        let mut finish = |score: f64, count: usize, tp: i64| {
            if micro {
                let f1 = ratios(tp, count as i64 - tp, npig_total - tp).2;
                if f1 > top {
                    top = f1;
                    best = score;
                }
            } else {
                scores.push(score);
                cuts.push(count - 1);
            }
        };
        for (i, &s) in s_score.iter().enumerate() {
            let o = s_out[i * t_n + t];
            if o == IGNORED || s.is_nan() {
                continue;
            }
            if let Some(last) = previous {
                if s != last {
                    finish(last, count, tp);
                }
            }
            previous = Some(s);
            count += 1;
            if micro {
                tp += i64::from(o == TRUE_POSITIVE);
            } else {
                cats.push(s_cat[i]);
                hits.push(o == TRUE_POSITIVE);
            }
        }
        let Some(last) = previous else {
            return f64::INFINITY;
        };
        finish(last, count, tp);
        if micro {
            best
        } else {
            scores[best_macro_cut(&cats, &hits, cuts.len(), |j| cuts[j], npig, exhaustive)]
        }
    };
    if sequential {
        (0..t_n).map(per_threshold).collect()
    } else {
        (0..t_n).into_par_iter().map(per_threshold).collect()
    }
}

/// Bound on |running macro-F1 sum - left-to-right sum|, with a factor 2 to
/// spare.
///
/// The running sum adds `n_dets` differences of [`quick_f1`] values in [0, 1];
/// each difference rounds by at most eps/2 and each addition by at most eps/2
/// times a partial sum, which stays within `n_gt + 1`: in all at most
/// `n_dets * (n_gt + 1) * eps / 2`. The differences telescope, so what is left
/// of the F1 values themselves is the current one per category, each within
/// 3.5 eps of the [`ratios`] value: `3.5 * n_gt * eps`. The left-to-right sum
/// of `n_gt` values rounds by at most `n_gt * n_gt * eps / 2`. The sum of the
/// three is below `((n_dets + n_gt) * (n_gt + 1) + 4 * n_gt) * eps / 2`; this
/// returns twice that. The caller widens the margin to `2 * tol` because both
/// the best cut and the running maximum carry the error.
pub fn sweep_tolerance(n_dets: usize, n_gt: usize) -> f64 {
    ((n_dets + n_gt) as f64 * (n_gt + 1) as f64 + 4.0 * n_gt as f64) * f64::EPSILON
}

/// Index into `cuts` of the highest cut with the largest macro F1.
///
/// Exact without evaluating every cut. A running sum, updated only by the
/// category each detection belongs to, gives every cut's macro-F1 sum within
/// `tol` of the left-to-right sum a fixed threshold computes. The best cut's
/// running sum is then at least `max - 2 * tol`, so only cuts within that
/// margin are evaluated with the fixed-threshold arithmetic, and the largest of
/// those, highest threshold first, is the answer. A cut that adds no detection
/// of a category with ground truth has the same counts as the cut before it and
/// a lower threshold, so it never wins and is skipped.
fn best_macro_cut(
    cats: &[u32],
    hits: &[bool],
    n_cuts: usize,
    cut_at: impl Fn(usize) -> usize,
    npig: &[i64],
    exhaustive: bool,
) -> usize {
    // Categories with ground truth, in ascending id: the macro mean's order.
    let n_gt = npig.iter().filter(|&&v| v > 0).count();
    if n_gt == 0 {
        return 0;
    }
    let (mapped, counts);
    let (cols, npig_gt) = if n_gt == npig.len() {
        (cats, npig)
    } else {
        let mut column = vec![u32::MAX; npig.len()];
        let mut positive = Vec::with_capacity(n_gt);
        for (k, &v) in npig.iter().enumerate() {
            if v > 0 {
                column[k] = positive.len() as u32;
                positive.push(v);
            }
        }
        mapped = cats.iter().map(|&k| column[k as usize]).collect::<Vec<_>>();
        if mapped.iter().all(|&k| k == u32::MAX) {
            return 0;
        }
        counts = positive;
        (mapped.as_slice(), counts.as_slice())
    };

    let candidates: Vec<usize> = if exhaustive {
        (0..n_cuts).collect()
    } else {
        let mut tp = vec![0i64; n_gt];
        let mut fp = vec![0i64; n_gt];
        let mut f1 = vec![0.0f64; n_gt];
        let mut running = Vec::with_capacity(n_cuts);
        let mut moved = Vec::with_capacity(n_cuts);
        let (mut total, mut next, mut counted, mut last) = (0.0f64, 0usize, 0usize, usize::MAX);
        for j in 0..n_cuts {
            let c = cut_at(j);
            while next <= c {
                let k = cols[next];
                if k != u32::MAX {
                    let k = k as usize;
                    if hits[next] {
                        tp[k] += 1;
                    } else {
                        fp[k] += 1;
                    }
                    let after = quick_f1(tp[k], fp[k], npig_gt[k] - tp[k]);
                    total += after - f1[k];
                    f1[k] = after;
                    counted += 1;
                }
                next += 1;
            }
            running.push(total);
            moved.push(counted != last);
            last = counted;
        }
        let top = running.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let margin = 2.0 * sweep_tolerance(cats.len(), n_gt);
        (0..n_cuts)
            .filter(|&j| moved[j] && running[j] >= top - margin)
            .collect()
    };

    // Exact macro F1 at the candidates, walking the detections once.
    let mut tp = vec![0i64; n_gt];
    let mut fp = vec![0i64; n_gt];
    let mut next = 0usize;
    let (mut at, mut top) = (candidates[0], f64::NEG_INFINITY);
    for &j in &candidates {
        let c = cut_at(j);
        while next <= c {
            let k = cols[next];
            if k != u32::MAX {
                if hits[next] {
                    tp[k as usize] += 1;
                } else {
                    fp[k as usize] += 1;
                }
            }
            next += 1;
        }
        let value = mean((0..n_gt).map(|k| ratios(tp[k], fp[k], npig_gt[k] - tp[k]).2));
        if value > top {
            top = value;
            at = j;
        }
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    const TP: u8 = TRUE_POSITIVE;
    const FP: u8 = FALSE_POSITIVE;
    const IG: u8 = IGNORED;

    #[test]
    fn hand_computed_values_and_zero_denominators() {
        // Category 1 found once of two, category 2 missed, category 3 only a
        // false positive.
        let s = summarize(
            &[1, 1, 3],
            &[0.9, 0.8, 0.7],
            &[TP, FP, FP],
            1,
            &[1, 2, 3],
            &[2, 1, 0],
            Cut::All,
            false,
        );
        assert_eq!(s.category_ids, vec![1, 2, 3]);
        assert_eq!(
            (s.tp, s.fp, s.fn_),
            (vec![1, 0, 0], vec![1, 0, 1], vec![1, 1, 0])
        );
        assert_eq!(s.precision, vec![0.5, 0.0, 0.0]);
        assert_eq!(s.f1, vec![0.5, 0.0, 0.0]);
        assert_eq!((s.micro_tp[0], s.micro_fp[0], s.micro_fn[0]), (1, 2, 2));
        assert_eq!(s.micro_precision[0], 1.0 / 3.0);
        assert_eq!(s.macro_f1[0], 0.25);
        assert_eq!(s.score_thr, vec![f64::NEG_INFINITY]);
    }

    #[test]
    fn nan_scores_count_only_without_a_threshold() {
        let args = (&[1i64, 1][..], &[f64::NAN, 0.5][..], &[TP, TP][..]);
        let all = summarize(args.0, args.1, args.2, 1, &[1], &[2], Cut::All, false);
        let cut = summarize(
            args.0,
            args.1,
            args.2,
            1,
            &[1],
            &[2],
            Cut::AtLeast(0.0),
            false,
        );
        assert_eq!((all.tp[0], cut.tp[0]), (2, 1));
        let best = summarize(
            args.0,
            args.1,
            args.2,
            1,
            &[1],
            &[2],
            Cut::BestF1 { micro: false },
            false,
        );
        assert_eq!(best.score_thr, vec![0.5]);
    }

    #[test]
    fn best_f1_breaks_ties_toward_the_highest_threshold() {
        // Cutting at 0.9 or at 0.5 both give F1 2/3 for the single category;
        // the second false positive at 0.4 lowers it.
        let s = summarize(
            &[1, 2, 1, 1],
            &[0.9, 0.7, 0.5, 0.4],
            &[TP, FP, TP, FP],
            1,
            &[1],
            &[3],
            Cut::BestF1 { micro: false },
            false,
        );
        assert_eq!(s.score_thr, vec![0.5]);
        let first = summarize(
            &[1, 1],
            &[0.9, 0.5],
            &[TP, FP],
            1,
            &[1],
            &[1],
            Cut::BestF1 { micro: true },
            false,
        );
        assert_eq!(first.score_thr, vec![0.9]);
    }

    #[test]
    fn tied_zero_cut_retains_the_last_counted_scores_bits() {
        // Both zeros are equal for sorting. The second threshold ignores the
        // last detection, so its cutoff keeps the sign of the first zero.
        for micro in [false, true] {
            let cut = best_thresholds(
                &[0, 0, 0, 0],
                &[0.75, 0.0, -0.0, f64::NAN],
                &[FP, FP, TP, TP, TP, IG, TP, TP],
                2,
                &[2],
                micro,
                false,
                true,
            );
            assert_eq!(cut[0].to_bits(), (-0.0_f64).to_bits());
            assert_eq!(cut[1].to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn macro_sweep_without_ground_truth_detections_keeps_the_top_cut() {
        let s = summarize(
            &[2, 2, 1],
            &[0.9, 0.4, 0.6],
            &[FP, FP, FP, FP, IG, TP],
            2,
            &[1, 2],
            &[1, 0],
            Cut::BestF1 { micro: false },
            false,
        );
        assert_eq!(s.score_thr, vec![0.9, 0.6]);
        assert_eq!(s.macro_f1, vec![0.0, 1.0]);
    }

    #[test]
    fn category_slots_with_dense_and_sparse_ids() {
        assert_eq!(
            category_slots(&[5, 3, 5, -2], &[9, 3]),
            (vec![-2, 3, 5, 9], vec![2, 1, 2, 0], vec![3, 1])
        );
        assert_eq!(
            category_slots(&[i64::MAX, 0], &[i64::MIN]),
            (vec![i64::MIN, 0, i64::MAX], vec![2, 1], vec![0])
        );
        assert_eq!(category_slots(&[], &[]), (vec![], vec![], vec![]));
        // Sparse ids take the sorted path.
        assert_eq!(
            category_slots(&[1 << 40, 3], &[3]),
            (vec![3, 1 << 40], vec![1, 0], vec![0])
        );
    }

    #[test]
    fn sort_key_orders_like_cmp_desc_score() {
        let values = [
            0.5,
            -0.0,
            0.0,
            f64::NAN,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e-300,
            -1e-300,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE / 2.0,
        ];
        for &a in &values {
            for &b in &values {
                assert_eq!(
                    desc_key(a).cmp(&desc_key(b)),
                    crate::eval::cmp_desc_score(a, b),
                    "{a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn sweep_does_not_depend_on_the_thread_layout() {
        let mut seed = 9u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let n = 5000;
        let cat: Vec<u32> = (0..n).map(|_| next(7) as u32).collect();
        let score: Vec<f64> = (0..n).map(|_| next(200) as f64 / 200.0).collect();
        let outcome: Vec<u8> = (0..n * 4).map(|_| [IG, TP, FP][next(3) as usize]).collect();
        let npig: Vec<i64> = (0..7).map(|k| if k == 0 { 0 } else { 300 + k }).collect();
        for micro in [false, true] {
            let seq = best_thresholds(&cat, &score, &outcome, 4, &npig, micro, false, true);
            let par = best_thresholds(&cat, &score, &outcome, 4, &npig, micro, false, false);
            assert!(seq
                .iter()
                .zip(&par)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn candidate_search_equals_exhaustive_search() {
        // Replay the original tied-score cases, then include continuous scores
        // and inputs where all categories have ground truth.
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..40 {
            let n = 3000;
            let (mut cats, mut scores, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..n {
                let c = (next() * 12.0) as i64;
                cats.push(c);
                let raw = next();
                scores.push(if case < 20 || case % 2 == 0 {
                    (raw * 100.0).round() / 100.0
                } else {
                    raw
                });
                for _ in 0..2 {
                    let u = next();
                    outcome.push(if c < 2 || u > 0.55 {
                        FP
                    } else if u < 0.1 {
                        IG
                    } else {
                        TP
                    });
                }
            }
            let ids: Vec<i64> = (0..12).collect();
            let npig: Vec<i64> = ids
                .iter()
                .map(|&c| {
                    if c < 2 && (case < 20 || case % 4 < 2) {
                        0
                    } else {
                        150 + c
                    }
                })
                .collect();
            for micro in [false, true] {
                let fast = summarize(
                    &cats,
                    &scores,
                    &outcome,
                    2,
                    &ids,
                    &npig,
                    Cut::BestF1 { micro },
                    false,
                );
                let slow = summarize(
                    &cats,
                    &scores,
                    &outcome,
                    2,
                    &ids,
                    &npig,
                    Cut::BestF1 { micro },
                    true,
                );
                assert_eq!(fast, slow);
            }
        }
    }

    #[test]
    fn undesc_key_inverts_desc_key_for_non_nan_non_neg_zero() {
        let values = [
            0.5,
            0.0,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e-300,
            -1e-300,
            f64::MAX,
            f64::MIN,
            f64::MIN_POSITIVE,
            f64::MIN_POSITIVE / 2.0,
            -f64::MIN_POSITIVE / 2.0,
        ];
        for &v in &values {
            assert_eq!(undesc_key(desc_key(v)).to_bits(), v.to_bits(), "{v}");
        }
    }

    #[test]
    fn packed_and_fallback_sweeps_agree_with_exhaustive_across_edge_cases() {
        // Exercise packed (t_n <= 16, no -0.0) and fallback (t_n > 16 or -0.0)
        // paths across NaN scores, -0.0 ties, all-ignored thresholds, empty GT
        // categories, and single-detection inputs.
        let mut seed = 1337u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        for &(t_n, with_neg_zero, with_nan) in &[
            (1usize, false, false),
            (10, false, true),
            (16, false, true),
            (17, false, false),
            (4, true, true),
        ] {
            let n = 600;
            let cats: Vec<i64> = (0..n).map(|_| next(6) as i64).collect();
            let scores: Vec<f64> = (0..n)
                .map(|i| {
                    if with_nan && i % 23 == 0 {
                        f64::NAN
                    } else if with_neg_zero && i % 19 == 0 {
                        -0.0
                    } else if i % 17 == 0 {
                        0.0
                    } else {
                        next(40) as f64 / 40.0 - 0.1
                    }
                })
                .collect();
            let mut outcome = Vec::with_capacity(n * t_n);
            for i in 0..n {
                for t in 0..t_n {
                    let o = if t == t_n - 1 && t_n > 2 {
                        IG
                    } else {
                        [IG, TP, FP][next(3) as usize]
                    };
                    outcome.push(if cats[i] == 0 && o == TP { FP } else { o });
                }
            }
            let ids: Vec<i64> = (0..6).collect();
            let npig = vec![0, 50, 80, 0, 120, 40];
            for micro in [false, true] {
                let fast = summarize(
                    &cats,
                    &scores,
                    &outcome,
                    t_n,
                    &ids,
                    &npig,
                    Cut::BestF1 { micro },
                    false,
                );
                let slow = summarize(
                    &cats,
                    &scores,
                    &outcome,
                    t_n,
                    &ids,
                    &npig,
                    Cut::BestF1 { micro },
                    true,
                );
                assert_eq!(fast, slow, "t_n={t_n} neg0={with_neg_zero} nan={with_nan} micro={micro}");
                assert!(fast
                    .score_thr
                    .iter()
                    .zip(&slow.score_thr)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn macro_best_f1_keeps_first_cut_when_leading_group_has_no_gt_and_all_gt_dets_are_fp() {
        // Highest-scoring group only contains a category with npig == 0, and
        // later GT-category detections are all FP so every cut has macro F1 == 0.
        // Ties must go to the highest threshold (0.9), matching best_macro_cut.
        let fast = summarize(
            &[2, 1],
            &[0.9, 0.6],
            &[FP, FP],
            1,
            &[1, 2],
            &[1, 0],
            Cut::BestF1 { micro: false },
            false,
        );
        let slow = summarize(
            &[2, 1],
            &[0.9, 0.6],
            &[FP, FP],
            1,
            &[1, 2],
            &[1, 0],
            Cut::BestF1 { micro: false },
            true,
        );
        assert_eq!(fast.score_thr, vec![0.9]);
        assert_eq!(fast, slow);

        // Two-threshold variant: threshold 0 hits the zero-TP case while
        // threshold 1 has a TP at the lower score.
        let fast2 = summarize(
            &[2, 1],
            &[0.9, 0.6],
            &[FP, FP, FP, TP],
            2,
            &[1, 2],
            &[1, 0],
            Cut::BestF1 { micro: false },
            false,
        );
        let slow2 = summarize(
            &[2, 1],
            &[0.9, 0.6],
            &[FP, FP, FP, TP],
            2,
            &[1, 2],
            &[1, 0],
            Cut::BestF1 { micro: false },
            true,
        );
        assert_eq!(fast2.score_thr, vec![0.9, 0.6]);
        assert_eq!(fast2, slow2);
    }

    #[test]
    fn packed_matches_fallback_across_shapes_and_parallel_thresholds() {
        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        // Cover small + large (>16384 parallel packing & >8192 par_sort) inputs,
        // t_n in [1, 2, 10, 16], micro/macro, npig == 0 categories, 0-TP IoU
        // columns, heavy score ties, and NaN scores.
        for &(n, t_n) in &[(1200usize, 1usize), (1500, 2), (2500, 10), (20_000, 16)] {
            let n_cats = 12usize;
            let cat: Vec<u32> = (0..n).map(|_| next(n_cats as u64) as u32).collect();
            let score: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 97 == 0 {
                        f64::NAN
                    } else if i % 5 == 0 {
                        (next(30) as f64) / 30.0
                    } else {
                        (next(10_000) as f64) / 10_000.0
                    }
                })
                .collect();
            let mut outcome = Vec::with_capacity(n * t_n);
            for i in 0..n {
                let has_gt = cat[i] >= 3;
                for t in 0..t_n {
                    let o = if t + 1 == t_n && t_n >= 10 {
                        // Last IoU column has zero TPs (exercises zero-F1 tie breaks).
                        if next(4) == 0 { IG } else { FP }
                    } else if t == t_n.saturating_sub(2) && t_n >= 10 {
                        // All-ignored column.
                        IG
                    } else {
                        let raw = [IG, TP, FP][next(3) as usize];
                        if !has_gt && raw == TP { FP } else { raw }
                    };
                    outcome.push(o);
                }
            }
            let npig: Vec<i64> = (0..n_cats)
                .map(|c| if c < 3 { 0 } else { 80 + c as i64 * 17 })
                .collect();
            for micro in [false, true] {
                for sequential in [true, false] {
                    let packed = best_thresholds_packed(
                        &cat, &score, &outcome, t_n, &npig, micro, false, sequential,
                    )
                    .expect("no -0.0 and t_n <= 16");
                    let fallback = best_thresholds_fallback(
                        &cat, &score, &outcome, t_n, &npig, micro, false, sequential,
                    );
                    assert_eq!(packed.len(), fallback.len());
                    for (t, (a, b)) in packed.iter().zip(&fallback).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "n={n} t_n={t_n} micro={micro} seq={sequential} t={t}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }
}
