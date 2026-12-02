//! COCO detection / segmentation / keypoint evaluation.
//!
//! A port of `pycocotools.cocoeval.COCOeval` that aims to be numerically
//! identical to it, not merely close. The places where that costs something
//! are called out in comments; the short list is:
//!
//! * every sort is stable, because pycocotools passes `kind='mergesort'` and
//!   the greedy matcher is order-sensitive — with ties in detection score, an
//!   unstable sort changes which ground truth gets claimed and moves AP;
//! * precision is `tp / (fp + tp + eps)` with `eps = np.spacing(1)`, not
//!   `tp / (fp + tp)`. Those differ by one ULP whenever `fp + tp == 1`, which
//!   is the first point of every curve;
//! * the IoU and recall threshold grids are supplied by the caller, which
//!   builds them with `np.linspace`. Reconstructing them as `start + i * step`
//!   lands one ULP off at several points and shifts AP by ~1e-6 — this is a
//!   real, measured failure mode of other reimplementations, not a
//!   hypothetical.
//!
//! Structurally the difference from pycocotools is the loop nest. Upstream
//! computes every IoU, materialises `K*A*I` result dicts, then accumulates.
//! Here the outer loop is over categories and the whole (IoU -> match ->
//! accumulate) chain runs inside it, so live memory is one category's worth of
//! intermediates instead of the whole dataset's.
//!
//! The matching loops are written with explicit indices because they walk
//! several parallel arrays at once (ious, the ignore-sorted permutation, the
//! match table) and because they have to stay readable next to the Python they
//! are a port of.
#![allow(clippy::needless_range_loop)]

use crate::group::{Grouping, Run, RunJoin};
use crate::rle::{self, Rle};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;
use std::time::Instant;

/// Where the evaluation spent its time, in nanoseconds.
///
/// Values are **summed across worker threads**, so on a parallel phase they
/// exceed wall-clock time — deliberately. The sum says where the CPU went; the
/// caller's wall-clock says whether it parallelised. Comparing the two is what
/// distinguishes "this phase is expensive" from "this phase is serialised".
///
/// Timers sit at category granularity (a few hundred `Instant::now()` calls
/// per run), so the instrumentation cannot distort what it measures.
#[derive(Default, Debug)]
pub struct Timings {
    /// Building the sparse (image, category) index.
    pub group_ns: AtomicU64,
    /// `computeIoU` / `computeOks`, including the per-image detection sort.
    pub iou_ns: AtomicU64,
    /// `evaluateImg`: the greedy matcher.
    pub match_ns: AtomicU64,
    /// `accumulate`: the score sort and the PR curves.
    pub accumulate_ns: AtomicU64,
}

impl Timings {
    #[inline]
    fn add(counter: &AtomicU64, start: Instant) {
        counter.fetch_add(start.elapsed().as_nanos() as u64, AtomicOrdering::Relaxed);
    }

    /// `(group, iou, match, accumulate)` in seconds.
    pub fn as_secs(&self) -> [f64; 4] {
        let g = |c: &AtomicU64| c.load(AtomicOrdering::Relaxed) as f64 / 1e9;
        [
            g(&self.group_ns),
            g(&self.iou_ns),
            g(&self.match_ns),
            g(&self.accumulate_ns),
        ]
    }
}

/// `np.spacing(1)`.
pub const EPS: f64 = f64::EPSILON;

/// Smallest slice of images a nested parallel split will hand to a worker.
///
/// Below this the split costs more than the work; above it, uneven categories
/// get spread across idle workers.
const PAR_MIN_IMAGES: usize = 64;

/// Below this many ground truths plus detections, `outcomes()` and the
/// best-F1 sweep run on the calling thread.
const SEQUENTIAL_MAX_INSTANCES: usize = 1 << 10;

/// Whether work over `instances` annotations should stay on the calling
/// thread. Handing a job to the pool costs the hand-off and wakes the workers,
/// which then spin: below about a thousand annotations that cost more wall
/// time than the split saved, and several times the CPU time; with a
/// one-thread pool the hand-off buys nothing at all. Each unit writes only its
/// own slots, so the thread layout never changes a result.
pub(crate) fn run_on_caller(instances: usize) -> bool {
    instances < SEQUENTIAL_MAX_INSTANCES || rayon::current_num_threads() == 1
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IouType {
    Segm,
    Bbox,
    Keypoints,
    /// Extension: `min(mask IoU, boundary IoU)`, per Boundary IoU (CVPR'21).
    Boundary,
}

/// Per-annotation geometry, stored column-wise so a million annotations do
/// not each pay for the largest variant.
#[derive(Debug)]
pub enum GeomStore {
    Bboxes(Vec<[f64; 4]>),
    /// Immutable file geometry shared with the input handle.
    SharedBboxes(Arc<Vec<[f64; 4]>>),
    Masks(Vec<Rle>),
    /// Masks whose compressed COCO `counts` strings stay in the immutable
    /// input snapshot until an IoU needs them. See [`MaskRef`].
    EncodedMasks {
        raw: Arc<Vec<u8>>,
        masks: Vec<MaskRef>,
    },
    Boundaries {
        masks: Vec<Rle>,
        boundaries: Vec<Rle>,
    },
    /// Masks whose boundary RLEs are computed lazily during IoU evaluation,
    /// only for non-crowd pairs whose mask IoU clears the matching floor.
    LazyBoundaries {
        masks: Box<GeomStore>,
        dilation_ratio: f64,
    },
    /// Flat x/y pairs; visibility is retained only for ground truth.
    Keypoints {
        data: Vec<f64>,
        visible: Vec<bool>,
        /// Optional scalar-row to coordinate offset map for capped file inputs.
        /// Unused rows retain their scalar metadata but have no coordinate payload.
        offsets: Vec<usize>,
        k: usize,
    },
}

/// One mask of [`GeomStore::EncodedMasks`].
///
/// Every annotation lies in exactly one `(image, category)` cell (one image
/// cell with `useCats = 0`), and `compute_iou` runs once per cell, so an
/// encoded mask is decoded at most once per evaluation into the per-thread
/// [`SEGM_ARENA`] using [`rle::decode_json_counts_into`], which produces the
/// exact same run array as `Rle::from_str`.
#[derive(Clone, Debug)]
pub enum MaskRef {
    /// Already decoded or rasterised (polygons, run lists, escaped strings,
    /// box fallbacks, and unused placeholders).
    Ready(Rle),
    /// `counts` bytes at `raw[start..start + len]` for an `h x w` image.
    /// `escaped` marks JSON text whose only escapes are `\\` pairs (the RLE
    /// alphabet includes a backslash); each pair stands for one backslash.
    Encoded {
        start: usize,
        len: u32,
        h: u32,
        w: u32,
        escaped: bool,
    },
}

/// Per-thread scratch for decoding [`GeomStore::EncodedMasks`] into a flat run
/// arena without allocating a fresh `Vec<u32>` per mask.
#[derive(Default)]
struct SegmArena {
    arena: Vec<u32>,
    dt_slots: Vec<DecodedSlot>,
    gt_slots: Vec<DecodedSlot>,
    iscrowd: Vec<u8>,
    dt_map: Vec<u32>,
    gt_map: Vec<u32>,
    b_arena: Vec<u32>,
    b_dt_slots: Vec<(u32, u32, usize, usize)>,
    b_gt_slots: Vec<(u32, u32, usize, usize)>,
    bout: Vec<f64>,
    b_scratch: rle::BoundaryScratch,
}

#[derive(Clone, Copy)]
enum DecodedSlot {
    Ready(u32),
    Arena {
        h: u32,
        w: u32,
        start: usize,
        end: usize,
    },
}

std::thread_local! {
    static SEGM_ARENA: std::cell::RefCell<SegmArena> =
        std::cell::RefCell::new(SegmArena::default());
}

impl GeomStore {
    fn is_plain_masks(&self) -> bool {
        matches!(self, Self::Masks(_) | Self::EncodedMasks { .. })
    }

    fn decode_into_arena(&self, idx: &[u32], arena: &mut Vec<u32>, slots: &mut Vec<DecodedSlot>) {
        slots.clear();
        match self {
            Self::Masks(_) => {
                slots.extend(idx.iter().map(|&i| DecodedSlot::Ready(i)));
            }
            Self::EncodedMasks { raw, masks } => {
                for &i in idx {
                    match &masks[i as usize] {
                        MaskRef::Ready(_) => slots.push(DecodedSlot::Ready(i)),
                        &MaskRef::Encoded {
                            start,
                            len,
                            h,
                            w,
                            escaped,
                        } => {
                            let text = &raw[start..start + len as usize];
                            let (a, b) = rle::decode_json_counts_into(text, escaped, arena);
                            slots.push(DecodedSlot::Arena {
                                h,
                                w,
                                start: a,
                                end: b,
                            });
                        }
                    }
                }
            }
            _ => unreachable!("decode_into_arena called on non-mask store"),
        }
    }

    #[inline]
    fn view_of<'a>(&'a self, slot: DecodedSlot, arena: &'a [u32]) -> rle::RleView<'a> {
        match slot {
            DecodedSlot::Ready(i) => {
                let r = match self {
                    Self::Masks(v) => &v[i as usize],
                    Self::EncodedMasks { masks, .. } => match &masks[i as usize] {
                        MaskRef::Ready(r) => r,
                        _ => unreachable!(),
                    },
                    _ => unreachable!(),
                };
                rle::RleView {
                    h: r.h,
                    w: r.w,
                    cnts: &r.cnts,
                }
            }
            DecodedSlot::Arena { h, w, start, end } => rle::RleView {
                h,
                w,
                cnts: &arena[start..end],
            },
        }
    }

    fn bbox_slice(&self) -> Option<&[[f64; 4]]> {
        match self {
            Self::Bboxes(v) => Some(v),
            Self::SharedBboxes(v) => Some(v),
            _ => None,
        }
    }
}

/// Annotations in struct-of-arrays form.
#[derive(Debug)]
pub struct Instances {
    pub ids: Vec<i64>,
    pub scores: Vec<f64>,
    pub areas: Vec<f64>,
    /// Read for ground truth only; may be empty for detections.
    pub iscrowd: Vec<bool>,
    /// Ground truth only: the `ignore` flag pycocotools derives in `_prepare`.
    /// May be empty for detections.
    pub ignore: Vec<bool>,
    /// LVIS extension: a detection of a category that is not exhaustively
    /// annotated in this image is ignored rather than counted as a false
    /// positive. Empty for plain COCO.
    pub lvis_mark: Vec<bool>,
    /// Keypoint runs only: the ground-truth box OKS uses for its fall-back
    /// distance and for the CrowdPose area substitute.
    pub bboxes: Vec<[f64; 4]>,
    /// Slot indices resolved against `EvalParams::img_ids` / `cat_ids`;
    /// `u32::MAX` for annotations outside the evaluation.
    pub img_slot: Vec<u32>,
    pub cat_slot: Vec<u32>,
    pub geom: GeomStore,
}

impl Instances {
    pub fn len(&self) -> usize {
        self.img_slot.len()
    }
    pub fn is_empty(&self) -> bool {
        self.img_slot.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct EvalParams {
    pub img_ids: Vec<i64>,
    pub cat_ids: Vec<i64>,
    pub iou_thrs: Vec<f64>,
    pub rec_thrs: Vec<f64>,
    /// Ascending, as pycocotools sorts them in `evaluate()`.
    pub max_dets: Vec<usize>,
    pub area_rng: Vec<[f64; 2]>,
    pub use_cats: bool,
    pub iou_type: IouType,
    pub kpt_sigmas: Vec<f64>,
    /// CrowdPose ground truth has no usable `area`; fall back to
    /// `0.53 * w * h`.
    pub use_area: bool,
}

/// Accumulated curves, laid out exactly like the numpy arrays pycocotools
/// stores in `self.eval`.
#[derive(Debug)]
pub struct EvalResult {
    /// `[T, R, K, A, M]`
    pub counts: [usize; 5],
    /// Original category slots when empty categories were omitted from storage.
    pub category_slots: Option<Vec<usize>>,
    /// `T*R*K*A*M`, C order
    pub precision: Vec<f64>,
    /// `T*K*A*M`, C order
    pub recall: Vec<f64>,
    /// `T*R*K*A*M`, C order
    pub scores: Vec<f64>,
}

/// One evaluated detection, with the verdict the AP arithmetic gave it.
///
/// `ignore` is the deciding field and the reason this is not just a list of
/// matches: a detection that matched a crowd region, or that falls outside the
/// area range, counts as neither a true nor a false positive. Anything built
/// on top of this (confusion matrices, TP/FP listings, calibration) has to
/// respect that or it will disagree with the AP printed next to it.
#[derive(Clone, Copy, Debug)]
pub struct DetRecord {
    pub img_id: i64,
    pub cat_id: i64,
    pub dt_id: i64,
    pub score: f64,
    /// Matched ground-truth id, or -1.
    pub gt_id: i64,
    /// IoU with the matched ground truth; 0.0 when unmatched.
    pub iou: f64,
    pub ignore: bool,
}

/// One evaluated ground truth.
#[derive(Clone, Copy, Debug)]
pub struct GtRecord {
    pub img_id: i64,
    pub cat_id: i64,
    pub gt_id: i64,
    /// Ignored: a crowd region, or outside the area range.
    pub ignore: bool,
    pub matched: bool,
}

/// Every evaluated detection's outcome at every IoU threshold, for one area
/// range: the bytes accumulation reads, before any score ordering.
///
/// Precision, recall and F1 are counted from these rather than from a matching
/// of their own, so they cannot disagree with AP. Detections come in category
/// slot order, then image order, then the stable score order matching used.
#[derive(Clone, Debug, Default)]
pub struct Outcomes {
    pub cat_slot: Vec<u32>,
    pub img_id: Vec<i64>,
    pub score: Vec<f64>,
    /// `D * T`, detection-major: `IGNORED`, `TRUE_POSITIVE` or `FALSE_POSITIVE`.
    pub outcome: Vec<u8>,
    /// Per category slot: ground truth that is not ignored in this area range
    /// (`npig` in pycocotools' accumulate).
    pub npig: Vec<u64>,
}

/// The `evalImgs` entry for one (image, category, area range), in the shape
/// pycocotools exposes.
#[derive(Clone, Debug)]
pub struct ImgEval {
    pub img_id: i64,
    pub cat_id: i64,
    pub area_idx: usize,
    pub max_det: usize,
    pub dt_ids: Vec<i64>,
    pub gt_ids: Vec<i64>,
    pub dt_scores: Vec<f64>,
    pub gt_ignore: Vec<bool>,
    /// `T * D`, matched ground-truth id or 0 (pycocotools' `dtMatches`).
    pub dt_matches: Vec<i64>,
    /// `T * G`, matched detection id or 0 (`gtMatches`).
    pub gt_matches: Vec<i64>,
    /// `T * D`
    pub dt_ignore: Vec<bool>,
}

/// Stable descending order by score, NaN last.
///
/// pycocotools sorts `np.argsort(-scores, kind='mergesort')`. Negating and
/// sorting ascending is the same permutation as sorting descending — including
/// for `-0.0`, which compares equal to `0.0` either way — and numpy puts NaN
/// last.
#[inline]
pub(crate) fn cmp_desc_score(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.partial_cmp(&a).unwrap(),
    }
}

/// A key whose ascending order is [`cmp_desc_score`]'s order: descending
/// score, `-0.0` equal to `0.0`, NaN last and equal to NaN.
#[inline]
pub(crate) fn desc_key(score: f64) -> u64 {
    if score.is_nan() {
        return u64::MAX;
    }
    // `+ 0.0` turns -0.0 into 0.0. The bit flip makes the integer order the
    // numeric order; the final `!` reverses it. No finite score maps to MAX.
    let bits = (score + 0.0).to_bits();
    let ascending = if bits >> 63 == 1 {
        !bits
    } else {
        bits | 1 << 63
    };
    !ascending
}

/// Sort detection indices stably into [`cmp_desc_score`] order.
///
/// Detector output usually arrives in score order, which a stable sort leaves
/// as it is, so that is checked first. Otherwise the sort runs on
/// [`desc_key`]s, whose order is `cmp_desc_score`'s; a stable sort by keys
/// that order the same gives the same permutation.
fn sort_by_score<'a>(
    scores: &[f64],
    idx: &'a [u32],
    cap: usize,
    keys: &mut Vec<(u64, u32)>,
) -> Cow<'a, [u32]> {
    if idx
        .windows(2)
        .all(|w| cmp_desc_score(scores[w[0] as usize], scores[w[1] as usize]) != Ordering::Greater)
    {
        return Cow::Borrowed(&idx[..cap.min(idx.len())]);
    }
    keys.clear();
    keys.extend(idx.iter().map(|&i| (desc_key(scores[i as usize]), i)));
    keys.sort_by_key(|&(key, _)| key);
    Cow::Owned(keys.iter().take(cap).map(|&(_, i)| i).collect())
}

/// Geometry is only read for the largest per-image evaluation limit. Keep
/// scalar rows intact, but allow the loader to omit decoded mask payload for
/// detections outside that limit. Reuse matching's category-major grouping and
/// stable score ordering, including class-agnostic ties and NaNs.
pub fn detection_geometry_keep(
    dt: &Instances,
    category_count: usize,
    use_cats: bool,
    max_det: usize,
) -> Vec<bool> {
    let n_groups = if use_cats { category_count } else { 1 };
    let mut keep = vec![true; dt.len()];
    // Most image/category groups never reach the cap. When the slot grid is
    // small, count first and sort only overflowing groups, instead of building
    // and sorting a second complete CSR index before the matching engine does.
    // Bound the temporary grid by the input size; sparse large-taxonomy inputs
    // retain the ordinary sparse grouping path below.
    let image_count = dt
        .img_slot
        .iter()
        .copied()
        .filter(|&i| i != u32::MAX)
        .max()
        .map_or(0, |i| i as usize + 1);
    if let Some(cells) = image_count
        .checked_mul(n_groups)
        .filter(|&n| n <= dt.len().saturating_mul(2))
    {
        let key = |i: usize| {
            dt.img_slot[i] as usize * n_groups + if use_cats { dt.cat_slot[i] as usize } else { 0 }
        };
        let valid = |i: usize| dt.img_slot[i] != u32::MAX && dt.cat_slot[i] != u32::MAX;
        if max_det == 0 {
            for i in 0..dt.len() {
                if valid(i) {
                    keep[i] = false;
                }
            }
            return keep;
        }
        let mut counts = vec![0u32; cells];
        for i in 0..dt.len() {
            if valid(i) {
                counts[key(i)] += 1;
            }
        }
        // Bucket overflowing cells contiguously in O(N) instead of sorting all
        // overflowing rows globally. Within each cell, `(desc_key, [cat], idx)`
        // is a strict total order matching the stable sort, so linear-time
        // `select_nth_unstable(max_det)` selects the exact same kept set.
        let mut cell_starts = vec![u32::MAX; cells];
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        let mut total_over = 0u32;
        for (cell, &cnt) in counts.iter().enumerate() {
            if cnt as usize > max_det {
                cell_starts[cell] = total_over;
                ranges.push((total_over, cnt));
                total_over += cnt;
            }
        }
        if total_over == 0 {
            return keep;
        }
        let mut cursors = cell_starts;
        if use_cats {
            let mut buckets = vec![(0u64, 0u32); total_over as usize];
            for i in 0..dt.len() {
                if valid(i) {
                    let c = key(i);
                    let pos = cursors[c];
                    if pos != u32::MAX {
                        buckets[pos as usize] = (desc_key(dt.scores[i]), i as u32);
                        cursors[c] = pos + 1;
                    }
                }
            }
            for (start, len) in ranges {
                let slice = &mut buckets[start as usize..(start + len) as usize];
                if !slice.windows(2).all(|w| w[0] <= w[1]) {
                    slice.select_nth_unstable(max_det);
                }
                for &(_, idx) in &slice[max_det..] {
                    keep[idx as usize] = false;
                }
            }
        } else {
            let mut buckets = vec![(0u64, 0u32, 0u32); total_over as usize];
            for i in 0..dt.len() {
                if valid(i) {
                    let c = key(i);
                    let pos = cursors[c];
                    if pos != u32::MAX {
                        buckets[pos as usize] =
                            (desc_key(dt.scores[i]), dt.cat_slot[i], i as u32);
                        cursors[c] = pos + 1;
                    }
                }
            }
            for (start, len) in ranges {
                let slice = &mut buckets[start as usize..(start + len) as usize];
                if !slice.windows(2).all(|w| w[0] <= w[1]) {
                    slice.select_nth_unstable(max_det);
                }
                for &(_, _, idx) in &slice[max_det..] {
                    keep[idx as usize] = false;
                }
            }
        }
        return keep;
    }
    let groups = Grouping::build(&dt.img_slot, &dt.cat_slot, n_groups, use_cats);
    let mut order = Vec::new();
    for group in 0..n_groups {
        for run in groups.group(group) {
            if run.len as usize <= max_det {
                continue;
            }
            order.clear();
            order.extend_from_slice(groups.indices(run));
            order.sort_by(|&a, &b| cmp_desc_score(dt.scores[a as usize], dt.scores[b as usize]));
            for &index in &order[max_det..] {
                keep[index as usize] = false;
            }
        }
    }
    keep
}

/// Everything one image contributes to one category.
struct CatImage<'a> {
    img_slot: u32,
    gt_idx: &'a [u32],
    /// Score-sorted, truncated to `max_dets.last()`.
    dt_idx: Cow<'a, [u32]>,
    /// Row-major `D x G`; empty when either side is empty, which is the `[]`
    /// pycocotools' `computeIoU` returns.
    ious: Vec<f64>,
    /// Per detection, the largest IoU over all ground truths, or NaN if any is
    /// NaN; empty with `ious`. See `evaluate_img_into`.
    best_iou: Vec<f64>,
    /// Largest value in `best_iou` (or NaN if any entry is NaN; `-inf` when empty).
    max_iou: f64,
}

impl CatImage<'_> {
    fn empty() -> Self {
        CatImage {
            img_slot: 0,
            gt_idx: &[],
            dt_idx: Cow::Borrowed(&[]),
            ious: Vec::new(),
            best_iou: Vec::new(),
            max_iou: f64::NEG_INFINITY,
        }
    }
}

const DET_ALL_IGNORED: u32 = u32::MAX;
const DET_ALL_FP: u32 = u32::MAX - 1;
const DET_ALL_TP: u32 = u32::MAX - 2;

/// Per-image match result for one area range, in the compact form
/// accumulation needs.
#[derive(Default)]
struct ImgMatch {
    /// `T * D`, ground-truth slot or -1. Kept only for `evalImgs` / `per_instance`.
    dt_match: Vec<i32>,
    /// Per detection: uniform tag (`DET_ALL_IGNORED`, `DET_ALL_FP`, `DET_ALL_TP`)
    /// or byte offset into `mixed_outcomes` where `T` outcomes sit contiguously.
    det_tag: Vec<u32>,
    /// Threshold outcomes for detections whose verdicts differ across thresholds.
    mixed_outcomes: Vec<u8>,
    /// Number of non-ignored ground truths in this area range.
    n_non_ignore: u32,
    /// `G`, in ignore-sorted order. Kept only for `evalImgs` / `per_instance`.
    gt_ignore: Vec<bool>,
    /// Permutation applied to the ground truth (ignore-sorted, stable).
    gt_perm: Vec<u32>,
}

impl ImgMatch {
    #[inline]
    fn outcome_at(&self, d: usize, t: usize) -> u8 {
        match self.det_tag[d] {
            DET_ALL_IGNORED => IGNORED,
            DET_ALL_FP => FALSE_POSITIVE,
            DET_ALL_TP => TRUE_POSITIVE,
            off => self.mixed_outcomes[off as usize + t],
        }
    }
}

pub struct Evaluator {
    pub params: EvalParams,
    gt: Instances,
    dt: Instances,
    gt_groups: Grouping,
    dt_groups: Grouping,
    n_groups: usize,
    timings: Timings,
}

impl Evaluator {
    pub fn new(params: EvalParams, gt: Instances, dt: Instances) -> Evaluator {
        // With useCats = 0 everything collapses into a single group, but the
        // grouping still sorts by category inside each image so the merged
        // list matches pycocotools' category-major concatenation.
        let n_groups = if params.use_cats {
            params.cat_ids.len()
        } else {
            1
        };
        let timings = Timings::default();
        let t = Instant::now();
        let (gt_groups, dt_groups) = if gt.len() + dt.len() >= 8192 {
            rayon::join(
                || Grouping::build(&gt.img_slot, &gt.cat_slot, n_groups, params.use_cats),
                || Grouping::build(&dt.img_slot, &dt.cat_slot, n_groups, params.use_cats),
            )
        } else {
            (
                Grouping::build(&gt.img_slot, &gt.cat_slot, n_groups, params.use_cats),
                Grouping::build(&dt.img_slot, &dt.cat_slot, n_groups, params.use_cats),
            )
        };
        Timings::add(&timings.group_ns, t);
        Evaluator {
            params,
            gt,
            dt,
            gt_groups,
            dt_groups,
            n_groups,
            timings,
        }
    }

    /// Apply LVIS ignore semantics without cloning Python annotation dictionaries.
    pub fn configure_lvis(
        &mut self,
        gt_ignore: Vec<bool>,
        non_exhaustive: Vec<(i64, i64)>,
        preserve_crowds: bool,
    ) -> Result<(), String> {
        if gt_ignore.len() != self.gt.len() {
            return Err("LVIS ignore flags do not match ground-truth length".into());
        }
        self.gt.ignore = gt_ignore;
        if !preserve_crowds {
            self.gt.iscrowd.fill(false);
        }
        let pairs: std::collections::HashSet<(i64, i64)> = non_exhaustive.into_iter().collect();
        self.dt.lvis_mark.resize(self.dt.len(), false);
        for i in 0..self.dt.len() {
            let pair = self
                .params
                .img_ids
                .get(self.dt.img_slot[i] as usize)
                .zip(self.params.cat_ids.get(self.dt.cat_slot[i] as usize));
            self.dt.lvis_mark[i] = pair
                .map(|(&image, &category)| pairs.contains(&(image, category)))
                .unwrap_or(false);
        }
        Ok(())
    }

    /// Per-phase timings accumulated so far. See [`Timings`].
    pub fn timings(&self) -> &Timings {
        &self.timings
    }

    pub fn gt_instances(&self) -> &Instances {
        &self.gt
    }
    pub fn dt_instances(&self) -> &Instances {
        &self.dt
    }

    /// `computeIoU` / `computeOks` for every image of one category.
    fn prepare_category(&self, k: usize) -> Vec<CatImage<'_>> {
        let max_det = self.params.max_dets.last().copied().unwrap_or(0);
        let gt_runs = self.gt_groups.group(k);
        let dt_runs = self.dt_groups.group(k);
        let joins: Vec<(u32, Option<Run>, Option<Run>)> = RunJoin::new(gt_runs, dt_runs).collect();
        // Nested inside the per-category fan-out. Categories are wildly
        // uneven — `person` alone is a third of COCO's annotations — so
        // splitting only by category leaves one worker with the tail while
        // eleven idle. Keep small categories and single-threaded runs on the
        // current thread to avoid Rayon join overhead and reuse `keys`.
        if joins.len() < PAR_MIN_IMAGES * 2 || rayon::current_num_threads() == 1 {
            let mut keys = Vec::new();
            let mut out = Vec::with_capacity(joins.len());
            for &(img_slot, gr, dr) in &joins {
                let mut cell = CatImage::empty();
                self.fill_cell(img_slot, gr, dr, max_det, &mut cell, &mut keys);
                out.push(cell);
            }
            return out;
        }
        joins
            .par_iter()
            .with_min_len(PAR_MIN_IMAGES)
            .map_init(Vec::new, |keys, &(img_slot, gr, dr)| {
                let mut cell = CatImage::empty();
                self.fill_cell(img_slot, gr, dr, max_det, &mut cell, keys);
                cell
            })
            .collect()
    }

    /// One image of one category: its detections in stable score order cut
    /// to `max_det`, and their IoU with its ground truth. Fills `cell`'s
    /// buffers in place so a caller can reuse them across images.
    fn fill_cell<'a>(
        &'a self,
        img_slot: u32,
        gr: Option<Run>,
        dr: Option<Run>,
        max_det: usize,
        cell: &mut CatImage<'a>,
        keys: &mut Vec<(u64, u32)>,
    ) {
        cell.img_slot = img_slot;
        cell.gt_idx = gr
            .map(|r: Run| self.gt_groups.indices(&r))
            .unwrap_or_default();
        let detections = dr.map(|r| self.dt_groups.indices(&r)).unwrap_or_default();
        cell.dt_idx = sort_by_score(&self.dt.scores, detections, max_det, keys);
        if let (Some(dv), Some(gv), false, false) = (
            self.dt.geom.bbox_slice(),
            self.gt.geom.bbox_slice(),
            cell.dt_idx.is_empty(),
            cell.gt_idx.is_empty(),
        ) {
            // Boxes compute each detection's best IoU with the matrix.
            cell.ious.clear();
            cell.ious.resize(cell.dt_idx.len() * cell.gt_idx.len(), 0.0);
            rle::bb_iou_indexed_best(
                dv,
                gv,
                &cell.dt_idx,
                cell.gt_idx,
                &self.gt.iscrowd,
                &mut cell.ious,
                Some(&mut cell.best_iou),
            );
            cell.max_iou = cell.best_iou.iter().fold(f64::NEG_INFINITY, |best, &v| {
                if best.is_nan() {
                    best
                } else if v.is_nan() || v > best {
                    v
                } else {
                    best
                }
            });
            return;
        }
        self.compute_iou_into(&cell.dt_idx, cell.gt_idx, &mut cell.ious);
        cell.best_iou.clear();
        cell.max_iou = f64::NEG_INFINITY;
        if !cell.ious.is_empty() {
            let mut max_iou = f64::NEG_INFINITY;
            cell.best_iou
                .extend(cell.ious.chunks_exact(cell.gt_idx.len()).map(|row| {
                    let row_best = row.iter().fold(f64::NEG_INFINITY, |best, &v| {
                        if best.is_nan() || v.is_nan() || v > best {
                            v
                        } else {
                            best
                        }
                    });
                    if !max_iou.is_nan() && (row_best.is_nan() || row_best > max_iou) {
                        max_iou = row_best;
                    }
                    row_best
                }));
            cell.max_iou = max_iou;
        }
    }

    /// Row-major `D x G` IoU, or empty when either side has no entries.
    /// The lowest IoU any match can be made at.
    ///
    /// `evaluate_img` compares against `min(thr, 1 - 1e-10)`, so this is the
    /// floor over every threshold. A pair below it is skipped at all of them,
    /// which is what lets `rle_iou_refs_above` stop short of an exact answer.
    /// Zero (or a caller asking for a zero threshold) turns that off — see the
    /// note on `rle_iou_refs_above`.
    fn match_floor(&self) -> f64 {
        self.params
            .iou_thrs
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .min(1.0 - 1e-10)
            .max(0.0)
    }

    fn compute_iou_into(&self, dt_idx: &[u32], gt_idx: &[u32], out: &mut Vec<f64>) {
        out.clear();
        if dt_idx.is_empty() || gt_idx.is_empty() {
            return;
        }
        let (m, n) = (dt_idx.len(), gt_idx.len());
        out.resize(m * n, 0.0);
        let out = &mut out[..];
        if let (Some(dv), Some(gv)) = (self.dt.geom.bbox_slice(), self.gt.geom.bbox_slice()) {
            rle::bb_iou_indexed(dv, gv, dt_idx, gt_idx, &self.gt.iscrowd, out);
            return;
        }
        let floor = self.match_floor();

        if self.dt.geom.is_plain_masks() && self.gt.geom.is_plain_masks() {
            SEGM_ARENA.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.arena.clear();
                let SegmArena {
                    arena,
                    dt_slots,
                    gt_slots,
                    iscrowd: sc_crowd,
                    ..
                } = &mut *sc;
                sc_crowd.clear();
                sc_crowd.extend(gt_idx.iter().map(|&g| self.gt.iscrowd[g as usize] as u8));
                self.dt.geom.decode_into_arena(dt_idx, arena, dt_slots);
                self.gt.geom.decode_into_arena(gt_idx, arena, gt_slots);
                let dv: Vec<rle::RleView<'_>> = dt_slots
                    .iter()
                    .map(|&s| self.dt.geom.view_of(s, arena))
                    .collect();
                let gv: Vec<rle::RleView<'_>> = gt_slots
                    .iter()
                    .map(|&s| self.gt.geom.view_of(s, arena))
                    .collect();
                rle::rle_iou_views_above(&dv, &gv, sc_crowd, floor, out);
                // Release oversized arenas after unusually large cells (e.g.
                // high-resolution crowded LVIS cells) so worker threads do not
                // retain tens of megabytes after evaluation returns.
                const MAX_ARENA_CAP: usize = 1_000_000;
                if arena.capacity() > MAX_ARENA_CAP {
                    *arena = Vec::new();
                }
            });
            return;
        }
        if let (
            GeomStore::LazyBoundaries {
                masks: dm,
                dilation_ratio,
            },
            GeomStore::LazyBoundaries { masks: gm, .. },
        ) = (&self.dt.geom, &self.gt.geom)
        {
            if dm.is_plain_masks() && gm.is_plain_masks() {
                let dilation_ratio = *dilation_ratio;
                let skip_below =
                    floor > 0.0 && self.params.iou_thrs.iter().all(|&t| t >= floor);
                SEGM_ARENA.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    sc.arena.clear();
                    let SegmArena {
                        arena,
                        dt_slots,
                        gt_slots,
                        iscrowd: sc_crowd,
                        dt_map,
                        gt_map,
                        b_arena,
                        b_dt_slots,
                        b_gt_slots,
                        bout,
                        b_scratch,
                    } = &mut *sc;
                    sc_crowd.clear();
                    sc_crowd.extend(gt_idx.iter().map(|&g| self.gt.iscrowd[g as usize] as u8));
                    dm.decode_into_arena(dt_idx, arena, dt_slots);
                    gm.decode_into_arena(gt_idx, arena, gt_slots);
                    let dv: Vec<rle::RleView<'_>> = dt_slots
                        .iter()
                        .map(|&s| dm.view_of(s, arena))
                        .collect();
                    let gv: Vec<rle::RleView<'_>> = gt_slots
                        .iter()
                        .map(|&s| gm.view_of(s, arena))
                        .collect();
                    rle::rle_iou_views_above(&dv, &gv, sc_crowd, floor, out);

                    // `min(mask_iou, boundary_iou) <= mask_iou`: any pair whose
                    // mask IoU is already below the lowest matching threshold
                    // cannot match at any threshold, and crowd GTs keep plain
                    // mask IoU. Compute boundaries only for masks in surviving
                    // non-crowd pairs.
                    dt_map.clear();
                    dt_map.resize(m, u32::MAX);
                    gt_map.clear();
                    gt_map.resize(n, u32::MAX);
                    let mut any_need = false;
                    for di in 0..m {
                        let row = di * n;
                        for gi in 0..n {
                            if sc_crowd[gi] != 0 {
                                continue;
                            }
                            if skip_below && out[row + gi] < floor {
                                continue;
                            }
                            dt_map[di] = 0;
                            gt_map[gi] = 0;
                            any_need = true;
                        }
                    }
                    if any_need {
                        b_arena.clear();
                        b_dt_slots.clear();
                        b_gt_slots.clear();
                        for di in 0..m {
                            if dt_map[di] == 0 {
                                dt_map[di] = b_dt_slots.len() as u32;
                                let (s, e) = rle::rle_to_boundary_view_into(
                                    dv[di],
                                    dilation_ratio,
                                    b_scratch,
                                    b_arena,
                                );
                                b_dt_slots.push((dv[di].h, dv[di].w, s, e));
                            }
                        }
                        for gi in 0..n {
                            if gt_map[gi] == 0 {
                                gt_map[gi] = b_gt_slots.len() as u32;
                                let (s, e) = rle::rle_to_boundary_view_into(
                                    gv[gi],
                                    dilation_ratio,
                                    b_scratch,
                                    b_arena,
                                );
                                b_gt_slots.push((gv[gi].h, gv[gi].w, s, e));
                            }
                        }
                        let bdv: Vec<rle::RleView<'_>> = b_dt_slots
                            .iter()
                            .map(|&(h, w, s, e)| rle::RleView {
                                h,
                                w,
                                cnts: &b_arena[s..e],
                            })
                            .collect();
                        let bgv: Vec<rle::RleView<'_>> = b_gt_slots
                            .iter()
                            .map(|&(h, w, s, e)| rle::RleView {
                                h,
                                w,
                                cnts: &b_arena[s..e],
                            })
                            .collect();
                        let n_dt_b = bdv.len();
                        let n_gt_b = bgv.len();
                        bout.clear();
                        bout.resize(n_dt_b * n_gt_b, 0.0);
                        rle::rle_iou_views_above(&bdv, &bgv, &[], floor, bout);
                        for di in 0..m {
                            let cdi = dt_map[di];
                            if cdi == u32::MAX {
                                continue;
                            }
                            let row = di * n;
                            let brow = cdi as usize * n_gt_b;
                            for gi in 0..n {
                                let cgi = gt_map[gi];
                                if cgi == u32::MAX {
                                    continue;
                                }
                                let idx = row + gi;
                                out[idx] = out[idx].min(bout[brow + cgi as usize]);
                            }
                        }
                    }
                    const MAX_ARENA_CAP: usize = 1_000_000;
                    if arena.capacity() > MAX_ARENA_CAP {
                        *arena = Vec::new();
                    }
                    if b_arena.capacity() > MAX_ARENA_CAP {
                        *b_arena = Vec::new();
                    }
                    b_scratch.trim(MAX_ARENA_CAP);
                });
                return;
            }
        }
        // Pose never consumes crowd flags in the OKS kernel.
        let iscrowd: Vec<u8> = if self.params.iou_type == IouType::Keypoints {
            Vec::new()
        } else {
            gt_idx
                .iter()
                .map(|&g| self.gt.iscrowd[g as usize] as u8)
                .collect()
        };
        match (&self.dt.geom, &self.gt.geom) {
            (
                GeomStore::Boundaries {
                    masks: dm,
                    boundaries: db,
                },
                GeomStore::Boundaries {
                    masks: gm,
                    boundaries: gb,
                },
            ) => {
                let d: Vec<&Rle> = dt_idx.iter().map(|&i| &dm[i as usize]).collect();
                let g: Vec<&Rle> = gt_idx.iter().map(|&i| &gm[i as usize]).collect();
                rle::rle_iou_refs_above(&d, &g, &iscrowd, floor, out);
                let d: Vec<&Rle> = dt_idx.iter().map(|&i| &db[i as usize]).collect();
                let g: Vec<&Rle> = gt_idx.iter().map(|&i| &gb[i as usize]).collect();
                let mut bout = vec![0.0f64; m * n];
                rle::rle_iou_refs_above(&d, &g, &iscrowd, floor, &mut bout);
                // Crowd ground truth keeps the plain mask IoU.
                for gi in 0..n {
                    if iscrowd[gi] != 0 {
                        continue;
                    }
                    for di in 0..m {
                        let i = di * n + gi;
                        out[i] = out[i].min(bout[i]);
                    }
                }
            }
            (
                GeomStore::Keypoints {
                    data: dd,
                    offsets,
                    k,
                    ..
                },
                GeomStore::Keypoints {
                    data: gd, visible, ..
                },
            ) => {
                self.compute_oks(dt_idx, gt_idx, dd, gd, visible, offsets, *k, out);
            }
            _ => panic!("ground truth and detection geometry kinds disagree"),
        }
    }

    /// `computeOks`, following pycocotools' exact operation order.
    ///
    /// The divisions are applied one at a time (`/ vars / area / 2`), which is
    /// not the same in floating point as dividing by the product, so they stay
    /// separate here.
    #[allow(clippy::too_many_arguments)]
    fn compute_oks(
        &self,
        dt_idx: &[u32],
        gt_idx: &[u32],
        dd: &[f64],
        gd: &[f64],
        visible: &[bool],
        offsets: &[usize],
        k: usize,
        out: &mut [f64],
    ) {
        // Exact IEEE 754 binary64 underflow threshold: `exp(-746.0) == +0.0`
        // (smallest subnormal is `2^-1074 ≈ exp(-744.44)` and halfway to zero
        // is `exp(-745.133)`), and `sum` starts at `+0.0` and only accumulates
        // non-negative `exp(...)` terms. `!(e >= 746.0)` stays true for `NaN`,
        // preserving NaN propagation identically.
        const EXP_ZERO_THRESHOLD: f64 = 746.0;
        let n = gt_idx.len();
        let mut vars_stack = [0.0f64; 32];
        let mut vars_heap = Vec::new();
        let vars: &[f64] = if self.params.kpt_sigmas.len() <= 32 {
            for (dst, &s) in vars_stack.iter_mut().zip(&self.params.kpt_sigmas) {
                *dst = (s * 2.0) * (s * 2.0);
            }
            &vars_stack[..self.params.kpt_sigmas.len()]
        } else {
            vars_heap.extend(self.params.kpt_sigmas.iter().map(|s| (s * 2.0) * (s * 2.0)));
            &vars_heap
        };
        let mut vis_stack = [(0usize, 0.0f64, 0.0f64, 0.0f64); 32];
        let mut vis_heap: Vec<(usize, f64, f64, f64)> = Vec::new();

        for (j, &gi) in gt_idx.iter().enumerate() {
            let g = &gd[(gi as usize) * k * 2..(gi as usize + 1) * k * 2];
            let v = &visible[gi as usize * k..(gi as usize + 1) * k];
            let bb = self.gt.bboxes[gi as usize];
            let area = if self.params.use_area {
                self.gt.areas[gi as usize]
            } else {
                bb[3] * bb[2] * 0.53
            };
            let area_eps = area + EPS;

            let vis_slice: &[(usize, f64, f64, f64)] = if k <= 32 {
                let mut count = 0usize;
                for t in 0..k {
                    if v[t] {
                        vis_stack[count] = (t * 2, g[t * 2], g[t * 2 + 1], vars[t]);
                        count += 1;
                    }
                }
                &vis_stack[..count]
            } else {
                vis_heap.clear();
                for t in 0..k {
                    if v[t] {
                        vis_heap.push((t * 2, g[t * 2], g[t * 2 + 1], vars[t]));
                    }
                }
                &vis_heap
            };

            if !vis_slice.is_empty() {
                let vis_cnt = vis_slice.len() as f64;
                for (i, &di) in dt_idx.iter().enumerate() {
                    let start = if offsets.is_empty() {
                        di as usize * k * 2
                    } else {
                        offsets[di as usize]
                    };
                    let d = &dd[start..start + k * 2];
                    let mut sum = 0.0f64;
                    for &(t2, gx, gy, var) in vis_slice {
                        let dx = d[t2] - gx;
                        let dy = d[t2 + 1] - gy;
                        let e = (dx * dx + dy * dy) / var / area_eps / 2.0;
                        if !(e >= EXP_ZERO_THRESHOLD) {
                            sum += (-e).exp();
                        }
                    }
                    out[i * n + j] = sum / vis_cnt;
                }
            } else {
                let (x0, x1) = (bb[0] - bb[2], bb[0] + bb[2] * 2.0);
                let (y0, y1) = (bb[1] - bb[3], bb[1] + bb[3] * 2.0);
                let kf = k as f64;
                for (i, &di) in dt_idx.iter().enumerate() {
                    let start = if offsets.is_empty() {
                        di as usize * k * 2
                    } else {
                        offsets[di as usize]
                    };
                    let d = &dd[start..start + k * 2];
                    let mut sum = 0.0f64;
                    for t in 0..k {
                        let (xd, yd) = (d[t * 2], d[t * 2 + 1]);
                        let dx = f64::max(0.0, x0 - xd) + f64::max(0.0, xd - x1);
                        let dy = f64::max(0.0, y0 - yd) + f64::max(0.0, yd - y1);
                        let e = (dx * dx + dy * dy) / vars[t] / area_eps / 2.0;
                        if !(e >= EXP_ZERO_THRESHOLD) {
                            sum += (-e).exp();
                        }
                    }
                    out[i * n + j] = sum / kf;
                }
            }
        }
    }

    /// `evaluateImg` for one image and area range.
    fn evaluate_img(&self, ci: &CatImage<'_>, area_idx: usize) -> Option<ImgMatch> {
        let mut out = ImgMatch::default();
        let mut scratch = MatchScratch::default();
        self.evaluate_img_into(ci, area_idx, &mut out, &mut scratch, true);
        Some(out)
    }

    /// `evaluateImg`, writing into caller-owned buffers.
    ///
    /// Reusing `out` across area ranges is what keeps this off the allocator:
    /// at Objects365 scale the per-image vectors were 20 million allocations,
    /// and sixteen threads contending for the heap costs more than the
    /// matching itself. `keep_matches` retains `dt_match` in `out`.
    fn evaluate_img_into(
        &self,
        ci: &CatImage<'_>,
        area_idx: usize,
        out: &mut ImgMatch,
        scratch: &mut MatchScratch,
        keep_matches: bool,
    ) {
        // RunJoin already excludes groups with neither GT nor detections.
        // A zero maxDets may empty a real detection-only group afterwards;
        // pycocotools still exposes its empty evalImgs record, not None.
        let a_rng = self.params.area_rng[area_idx];
        let t_n = self.params.iou_thrs.len();
        let g_n = ci.gt_idx.len();
        let d_n = ci.dt_idx.len();
        // Destructured so the matcher can hold several of these at once;
        // borrowing them one field at a time through `out` would not compile.
        let ImgMatch {
            dt_match,
            det_tag,
            mixed_outcomes,
            n_non_ignore,
            gt_ignore,
            gt_perm,
        } = out;
        // Ignore flags, then a stable partition that puts them last.
        let ignore = &mut scratch.ignore;
        ignore.clear();
        ignore.extend(ci.gt_idx.iter().map(|&g| {
            let g = g as usize;
            let a = self.gt.areas[g];
            self.gt.ignore[g] || a < a_rng[0] || a > a_rng[1]
        }));
        gt_perm.clear();
        // Stable binary partition without a comparison sort or its scratch allocation.
        gt_perm.extend((0..g_n as u32).filter(|&i| !ignore[i as usize]));
        let non_ig = gt_perm.len();
        *n_non_ignore = non_ig as u32;
        gt_perm.extend((0..g_n as u32).filter(|&i| ignore[i as usize]));
        gt_ignore.clear();
        if keep_matches {
            gt_ignore.extend(gt_perm.iter().map(|&i| ignore[i as usize]));
        }

        dt_match.clear();
        if keep_matches {
            dt_match.resize(t_n * d_n, -1);
        }
        mixed_outcomes.clear();
        det_tag.clear();
        det_tag.reserve(d_n);
        let has_lvis = !self.dt.lvis_mark.is_empty();
        for &d in ci.dt_idx.iter() {
            let d = d as usize;
            let area = self.dt.areas[d];
            let ignored =
                area < a_rng[0] || area > a_rng[1] || (has_lvis && self.dt.lvis_mark[d]);
            det_tag.push(if ignored {
                DET_ALL_IGNORED
            } else {
                DET_ALL_FP
            });
        }
        if g_n == 0 || ci.ious.is_empty() || t_n == 0 {
            return;
        }
        let dt_match_opt = if keep_matches {
            Some(&mut dt_match[..])
        } else {
            None
        };
        self.match_detections_core(
            ci,
            gt_perm,
            non_ig,
            det_tag,
            mixed_outcomes,
            dt_match_opt,
            scratch,
        );
    }

    /// Match one candidate cell (`g_n > 0`, `!ious.is_empty()`, `t_n > 0`,
    /// `!(max_iou < floor)`) into `cell_tags` (pre-seeded with initial
    /// area/LVIS tags), appending any mixed-verdict threshold slices into
    /// `mixed_outcomes`.
    fn match_candidate_cell(
        &self,
        ci: &CatImage<'_>,
        a_rng: [f64; 2],
        cell_tags: &mut [u32],
        mixed_outcomes: &mut Vec<u8>,
        scratch: &mut MatchScratch,
    ) {
        let g_n = ci.gt_idx.len();
        let ignore = &mut scratch.ignore;
        ignore.clear();
        ignore.extend(ci.gt_idx.iter().map(|&g| {
            let g = g as usize;
            let a = self.gt.areas[g];
            self.gt.ignore[g] || a < a_rng[0] || a > a_rng[1]
        }));
        let mut gt_perm = std::mem::take(&mut scratch.gt_perm);
        gt_perm.clear();
        gt_perm.extend((0..g_n as u32).filter(|&i| !ignore[i as usize]));
        let non_ig = gt_perm.len();
        gt_perm.extend((0..g_n as u32).filter(|&i| ignore[i as usize]));
        self.match_detections_core(
            ci,
            &gt_perm,
            non_ig,
            cell_tags,
            mixed_outcomes,
            None,
            scratch,
        );
        scratch.gt_perm = gt_perm;
    }

    #[allow(clippy::too_many_arguments)]
    fn match_detections_core(
        &self,
        ci: &CatImage<'_>,
        gt_perm: &[u32],
        non_ig: usize,
        det_tag: &mut [u32],
        mixed_outcomes: &mut Vec<u8>,
        mut dt_match: Option<&mut [i32]>,
        scratch: &mut MatchScratch,
    ) {
        let thrs = &self.params.iou_thrs;
        let t_n = thrs.len();
        let g_n = ci.gt_idx.len();
        let d_n = ci.dt_idx.len();
        let gt_crowd = &mut scratch.gt_crowd;
        gt_crowd.clear();
        gt_crowd.extend(
            gt_perm
                .iter()
                .map(|&gsrc| self.gt.iscrowd[ci.gt_idx[gsrc as usize] as usize]),
        );

        #[inline(always)]
        fn record_match(
            det_tag: &mut [u32],
            mixed_outcomes: &mut Vec<u8>,
            dind: usize,
            tind: usize,
            t_n: usize,
            outcome: u8,
        ) {
            if t_n == 1 {
                det_tag[dind] = match outcome {
                    IGNORED => DET_ALL_IGNORED,
                    TRUE_POSITIVE => DET_ALL_TP,
                    _ => DET_ALL_FP,
                };
                return;
            }
            let tag = det_tag[dind];
            let base = match tag {
                DET_ALL_IGNORED => IGNORED,
                DET_ALL_FP => FALSE_POSITIVE,
                DET_ALL_TP => TRUE_POSITIVE,
                off => {
                    mixed_outcomes[off as usize + tind] = outcome;
                    return;
                }
            };
            if outcome == base {
                return;
            }
            let off = u32::try_from(mixed_outcomes.len())
                .expect("mixed_outcomes offset exceeds u32 range");
            debug_assert!(off < DET_ALL_TP);
            mixed_outcomes.resize(mixed_outcomes.len() + t_n, base);
            mixed_outcomes[off as usize + tind] = outcome;
            det_tag[dind] = off;
        }

        if t_n == 1 {
            // pycocotools clamps the effective threshold at `1 - 1e-10` so a
            // near-perfect match still passes at threshold 1.0. Checking
            // `best_iou[dind] < thr_clamped` never skips when `best_iou` is NaN
            // (IEEE 754 `NaN < x` is false).
            let thr_clamped = f64::min(thrs[0], 1.0 - 1e-10);
            if g_n <= 64 {
                // With `g_n <= 64`, `matched_mask` and `crowd_mask` track
                // `gt_matched[gind]` and `gt_crowd[gind]` in one register:
                // `((matched_mask & !crowd_mask) >> gind) & 1 != 0` holds iff
                // `gt_matched[gind] && !gt_crowd[gind]`, and because `gt_perm`
                // puts all non-ignored ground truths in `0..non_ig`,
                // `gind >= non_ig` is identical to `gt_ignore[gind]`.
                let mut crowd_mask = 0u64;
                for (gind, &c) in gt_crowd.iter().enumerate() {
                    if c {
                        crowd_mask |= 1u64 << gind;
                    }
                }
                let mut matched_mask = 0u64;
                for dind in 0..d_n {
                    if ci.best_iou[dind] < thr_clamped {
                        continue;
                    }
                    let mut best = thr_clamped;
                    let mut m: i32 = -1;
                    let row = &ci.ious[dind * g_n..(dind + 1) * g_n];
                    for gind in 0..g_n {
                        if ((matched_mask & !crowd_mask) >> gind) & 1 != 0 {
                            continue;
                        }
                        // Once matched to a non-ignored GT (`m < non_ig`),
                        // stop at the first ignored GT: pycocotools never
                        // replaces a real match with an ignored one, and all
                        // remaining GTs are ignored.
                        if m > -1 && (m as usize) < non_ig && gind >= non_ig {
                            break;
                        }
                        let v = row[gt_perm[gind] as usize];
                        if v < best {
                            continue;
                        }
                        best = v;
                        m = gind as i32;
                    }
                    if m >= 0 {
                        let mu = m as usize;
                        if let Some(dm) = dt_match.as_deref_mut() {
                            dm[dind] = m;
                        }
                        let outcome = if mu >= non_ig { IGNORED } else { TRUE_POSITIVE };
                        record_match(det_tag, mixed_outcomes, dind, 0, 1, outcome);
                        matched_mask |= 1u64 << mu;
                    }
                }
            } else {
                let gt_matched = &mut scratch.gt_matched;
                gt_matched.clear();
                gt_matched.resize(g_n, false);
                for dind in 0..d_n {
                    if ci.best_iou[dind] < thr_clamped {
                        continue;
                    }
                    let mut best = thr_clamped;
                    let mut m: i32 = -1;
                    let row = &ci.ious[dind * g_n..(dind + 1) * g_n];
                    for gind in 0..g_n {
                        if gt_matched[gind] && !gt_crowd[gind] {
                            continue;
                        }
                        if m > -1 && (m as usize) < non_ig && gind >= non_ig {
                            break;
                        }
                        let v = row[gt_perm[gind] as usize];
                        if v < best {
                            continue;
                        }
                        best = v;
                        m = gind as i32;
                    }
                    if m >= 0 {
                        let mu = m as usize;
                        if let Some(dm) = dt_match.as_deref_mut() {
                            dm[dind] = m;
                        }
                        let outcome = if mu >= non_ig { IGNORED } else { TRUE_POSITIVE };
                        record_match(det_tag, mixed_outcomes, dind, 0, 1, outcome);
                        gt_matched[mu] = true;
                    }
                }
            }
            return;
        }

        // Multiple IoU thresholds: pre-filter detections and `(gind, iou)` pairs
        // against the lowest effective threshold `floor = min_t min(thr_t, 1 - 1e-10)`.
        // Exactness: for every threshold `t`, the initial `best` is
        // `thr_clamped >= floor` and `best` only increases, so any omitted pair
        // has `v < floor <= best` (and is not NaN) and would take `if v < best { continue }`
        // at every threshold. Retained pairs keep ascending `gind` order, so tie
        // breaking and the first-ignored-GT `break` behave identically.
        let floor = thrs
            .iter()
            .fold(f64::INFINITY, |f, &t| f64::min(f, f64::min(t, 1.0 - 1e-10)));
        let (scan_pairs, active_dets) = (&mut scratch.scan_pairs, &mut scratch.active_dets);
        scan_pairs.clear();
        active_dets.clear();
        for dind in 0..d_n {
            let best = ci.best_iou[dind];
            if best >= floor || best.is_nan() {
                let start = scan_pairs.len() as u32;
                let row = &ci.ious[dind * g_n..(dind + 1) * g_n];
                for gind in 0..g_n {
                    let v = row[gt_perm[gind] as usize];
                    if v >= floor || v.is_nan() {
                        scan_pairs.push((gind as u32, v));
                    }
                }
                let end = scan_pairs.len() as u32;
                if end > start {
                    active_dets.push((dind as u32, start, end));
                }
            }
        }
        if active_dets.is_empty() {
            return;
        }

        if g_n <= 64 {
            // Same `u64` bitmask equivalence as the `t_n == 1` path above:
            // `blocked = matched_mask & !crowd_mask` marks exactly those GTs
            // with `gt_matched[gind] && !gt_crowd[gind]`.
            let mut crowd_mask = 0u64;
            for (gind, &c) in gt_crowd.iter().enumerate() {
                if c {
                    crowd_mask |= 1u64 << gind;
                }
            }
            let non_crowd_mask = !crowd_mask;
            for (tind, &thr) in thrs.iter().enumerate() {
                let thr_clamped = f64::min(thr, 1.0 - 1e-10);
                let mut matched_mask = 0u64;
                for &(dind_u32, s, e) in active_dets.iter() {
                    let dind = dind_u32 as usize;
                    if ci.best_iou[dind] < thr_clamped {
                        continue;
                    }
                    let mut best = thr_clamped;
                    let mut m: i32 = -1;
                    let blocked = matched_mask & non_crowd_mask;
                    for &(gind_u32, v) in &scan_pairs[s as usize..e as usize] {
                        let gind = gind_u32 as usize;
                        if (blocked >> gind) & 1 != 0 {
                            continue;
                        }
                        if m > -1 && (m as usize) < non_ig && gind >= non_ig {
                            break;
                        }
                        if v < best {
                            continue;
                        }
                        best = v;
                        m = gind as i32;
                    }
                    if m >= 0 {
                        let mu = m as usize;
                        if let Some(dm) = dt_match.as_deref_mut() {
                            dm[tind * d_n + dind] = m;
                        }
                        let outcome = if mu >= non_ig { IGNORED } else { TRUE_POSITIVE };
                        record_match(det_tag, mixed_outcomes, dind, tind, t_n, outcome);
                        matched_mask |= 1u64 << mu;
                    }
                }
            }
        } else {
            let gt_matched = &mut scratch.gt_matched;
            gt_matched.clear();
            gt_matched.resize(g_n, false);
            for (tind, &thr) in thrs.iter().enumerate() {
                let thr_clamped = f64::min(thr, 1.0 - 1e-10);
                gt_matched.fill(false);
                for &(dind_u32, s, e) in active_dets.iter() {
                    let dind = dind_u32 as usize;
                    if ci.best_iou[dind] < thr_clamped {
                        continue;
                    }
                    let mut best = thr_clamped;
                    let mut m: i32 = -1;
                    for &(gind_u32, v) in &scan_pairs[s as usize..e as usize] {
                        let gind = gind_u32 as usize;
                        if gt_matched[gind] && !gt_crowd[gind] {
                            continue;
                        }
                        if m > -1 && (m as usize) < non_ig && gind >= non_ig {
                            break;
                        }
                        if v < best {
                            continue;
                        }
                        best = v;
                        m = gind as i32;
                    }
                    if m >= 0 {
                        let mu = m as usize;
                        if let Some(dm) = dt_match.as_deref_mut() {
                            dm[tind * d_n + dind] = m;
                        }
                        let outcome = if mu >= non_ig { IGNORED } else { TRUE_POSITIVE };
                        record_match(det_tag, mixed_outcomes, dind, tind, t_n, outcome);
                        gt_matched[mu] = true;
                    }
                }
            }
        }

        // Collapse any mixed detection whose verdicts ended up uniform across
        // all thresholds back to a uniform tag. Exactness: `det_tag[dind]` is
        // read only through `outcome_at` and the equivalent tag branches in
        // `accumulate_area` / `outcomes_on`, which yield the exact same outcome
        // byte at every threshold `0..t_n` whether stored uniformly or in a
        // slice of `t_n` identical bytes.
        for &(dind_u32, _, _) in active_dets.iter() {
            let dind = dind_u32 as usize;
            let tag = det_tag[dind];
            if tag < DET_ALL_TP {
                let slice = &mixed_outcomes[tag as usize..tag as usize + t_n];
                let first = slice[0];
                if slice[1..].iter().all(|&o| o == first) {
                    det_tag[dind] = match first {
                        IGNORED => DET_ALL_IGNORED,
                        TRUE_POSITIVE => DET_ALL_TP,
                        _ => DET_ALL_FP,
                    };
                }
            }
        }
    }

    /// Run the whole evaluation.
    ///
    /// `collect_eval_imgs` materialises the pycocotools-shaped per-image
    /// records. It is off by default because building them is what makes
    /// upstream's memory profile bad, and almost nothing reads them.
    pub fn run(&self, collect_eval_imgs: bool) -> (EvalResult, Vec<Option<ImgEval>>) {
        self.run_with_sparse_curves(collect_eval_imgs, false)
    }

    /// Omit all-minus-one category slices from stored curves for LVIS summaries.
    /// The engine still owns all categories, detections and diagnostic indices.
    pub fn run_with_sparse_curves(
        &self,
        collect_eval_imgs: bool,
        compact: bool,
    ) -> (EvalResult, Vec<Option<ImgEval>>) {
        let p = &self.params;
        let (t_n, r_n) = (p.iou_thrs.len(), p.rec_thrs.len());
        let slots = (compact && !collect_eval_imgs && p.use_cats)
            .then(|| {
                (0..self.n_groups)
                    .filter(|&k| !self.gt_groups.group(k).is_empty())
                    .collect::<Vec<_>>()
            })
            .filter(|slots| slots.len() < self.n_groups && slots.len() <= self.n_groups / 2);
        let k_n = slots.as_ref().map_or(self.n_groups, Vec::len);
        let (a_n, m_n) = (p.area_rng.len(), p.max_dets.len());
        let i_n = p.img_ids.len();

        // Workers publish one category at a time into the final C-order arrays.
        // Keeping every CatOut until a final transpose duplicates all output tensors.
        // Zero allocation leaves unused pages demand-paged. Workers overwrite
        // every packed active slice (including its -1 entries). Public curve
        // access expands that prefix backwards inside this same allocation.
        let allocate = |rows| {
            let len = rows * self.n_groups * a_n * m_n;
            if slots.is_some() {
                vec![0.0; len]
            } else {
                vec![-1.0; len]
            }
        };
        let output = std::sync::Mutex::new(EvalResult {
            counts: [t_n, r_n, self.n_groups, a_n, m_n],
            category_slots: None,
            precision: allocate(t_n * r_n),
            recall: allocate(t_n),
            scores: allocate(t_n * r_n),
        });
        let floor = p
            .iou_thrs
            .iter()
            .fold(f64::INFINITY, |f, &t| f64::min(f, f64::min(t, 1.0 - 1e-10)));
        let per_cat: Vec<Vec<Option<ImgEval>>> = (0..k_n)
            .into_par_iter()
            .map(|slot| {
                let k = slots.as_ref().map_or(slot, |indices| indices[slot]);
                // With no ground truth, every area has npig == 0 and all
                // outputs retain their initial -1. Diagnostics can still
                // expose real detections in such a category.
                if !collect_eval_imgs && self.gt_groups.group(k).is_empty() {
                    return Vec::new();
                }
                let mut npig_by_area = Vec::new();
                if !collect_eval_imgs {
                    npig_by_area.resize(a_n, 0usize);
                    for run in self.gt_groups.group(k) {
                        for &g in self.gt_groups.indices(run) {
                            let g = g as usize;
                            if self.gt.ignore[g] {
                                continue;
                            }
                            let area = self.gt.areas[g];
                            for (a, rng) in p.area_rng.iter().enumerate() {
                                if !(area < rng[0] || area > rng[1]) {
                                    npig_by_area[a] += 1;
                                }
                            }
                        }
                    }
                    if npig_by_area.iter().all(|&n| n == 0) {
                        if slots.is_some() {
                            // Packed sparse buffers start at 0.0; publish `-1.0`
                            // for this active slot even when all GTs are ignored.
                            let mut result = output.lock().expect("evaluation output lock poisoned");
                            let am = a_n * m_n;
                            for t in 0..t_n {
                                let dst = (t * k_n + slot) * am;
                                result.recall[dst..dst + am].fill(-1.0);
                                for r in 0..r_n {
                                    let dst = ((t * r_n + r) * k_n + slot) * am;
                                    result.precision[dst..dst + am].fill(-1.0);
                                    result.scores[dst..dst + am].fill(-1.0);
                                }
                            }
                        }
                        return Vec::new();
                    }
                }
                let t = Instant::now();
                let work = self.prepare_category(k);
                Timings::add(&self.timings.iou_ns, t);
                let mut out = CatOut {
                    // -1 is pycocotools' "this category has no ground truth
                    // here" sentinel; summarize() filters on s > -1.
                    precision: vec![-1.0; t_n * r_n * a_n * m_n],
                    recall: vec![-1.0; t_n * a_n * m_n],
                    scores: vec![-1.0; t_n * r_n * a_n * m_n],
                    eval_imgs: Vec::new(),
                };
                let mut buf = AccumBuf::default();
                if !collect_eval_imgs && p.max_dets.windows(2).all(|w| w[0] <= w[1]) {
                    let t_ord = Instant::now();
                    let score_order = self.build_score_order(&work, floor, t_n);
                    Timings::add(&self.timings.accumulate_ns, t_ord);
                    let total_dets = score_order.order_areas.len();
                    let mut score_tags = vec![0u32; total_dets];
                    let mut flat_mixed: Vec<u8> = Vec::new();
                    let mut cell_tags: Vec<u32> = Vec::new();
                    let mut scratch = MatchScratch::default();
                    let use_par_match = score_order.match_cells.len() >= PAR_MIN_IMAGES * 2
                        && rayon::current_num_threads() > 1;
                    for a in 0..a_n {
                        let npig = npig_by_area[a];
                        if npig == 0 {
                            continue;
                        }
                        let a_rng = p.area_rng[a];
                        let t = Instant::now();
                        flat_mixed.clear();
                        // Fill base area/LVIS tags sequentially in score order
                        // so `accumulate_area_score_order` streams linearly with
                        // zero random memory accesses.
                        if score_order.order_lvis.is_empty() {
                            let lo = a_rng[0];
                            let hi = a_rng[1];
                            for (dst, &area) in
                                score_tags.iter_mut().zip(&score_order.order_areas)
                            {
                                *dst = if area < lo || area > hi {
                                    DET_ALL_IGNORED
                                } else {
                                    DET_ALL_FP
                                };
                            }
                        } else {
                            let lo = a_rng[0];
                            let hi = a_rng[1];
                            for ((dst, &area), &lvis) in score_tags
                                .iter_mut()
                                .zip(&score_order.order_areas)
                                .zip(&score_order.order_lvis)
                            {
                                *dst = if area < lo || area > hi || lvis != 0 {
                                    DET_ALL_IGNORED
                                } else {
                                    DET_ALL_FP
                                };
                            }
                        }
                        if !use_par_match {
                            for &(cell_idx, det_start) in &score_order.match_cells {
                                let ci = &work[cell_idx as usize];
                                let d_n = ci.dt_idx.len();
                                let map = &score_order.flat_to_order
                                    [det_start as usize..det_start as usize + d_n];
                                cell_tags.clear();
                                cell_tags.extend(map.iter().map(|&pos| score_tags[pos as usize]));
                                self.match_candidate_cell(
                                    ci,
                                    a_rng,
                                    &mut cell_tags,
                                    &mut flat_mixed,
                                    &mut scratch,
                                );
                                for (&pos, &tag) in map.iter().zip(&cell_tags) {
                                    score_tags[pos as usize] = tag;
                                }
                            }
                        } else {
                            let parts: Vec<(Vec<(u32, u32)>, Vec<u8>)> = score_order
                                .match_cells
                                .par_chunks(PAR_MIN_IMAGES)
                                .map_init(
                                    || (MatchScratch::default(), Vec::<u32>::new()),
                                    |(sc, local_tags), chunk| {
                                        let mut updates = Vec::new();
                                        let mut local_mixed = Vec::new();
                                        for &(cell_idx, det_start) in chunk {
                                            let ci = &work[cell_idx as usize];
                                            let d_n = ci.dt_idx.len();
                                            let map = &score_order.flat_to_order
                                                [det_start as usize..det_start as usize + d_n];
                                            local_tags.clear();
                                            local_tags.extend(
                                                map.iter().map(|&pos| score_tags[pos as usize]),
                                            );
                                            self.match_candidate_cell(
                                                ci,
                                                a_rng,
                                                local_tags,
                                                &mut local_mixed,
                                                sc,
                                            );
                                            for (&pos, &tag) in map.iter().zip(local_tags.iter()) {
                                                if tag != score_tags[pos as usize] {
                                                    updates.push((pos, tag));
                                                }
                                            }
                                        }
                                        (updates, local_mixed)
                                    },
                                )
                                .collect();
                            for (updates, local_mixed) in parts {
                                let base = u32::try_from(flat_mixed.len())
                                    .expect("flat_mixed offset exceeds u32 range");
                                for (pos, tag) in updates {
                                    score_tags[pos as usize] =
                                        if tag < DET_ALL_TP { tag + base } else { tag };
                                }
                                flat_mixed.extend_from_slice(&local_mixed);
                            }
                        }
                        Timings::add(&self.timings.match_ns, t);
                        let t = Instant::now();
                        Self::recall_sample_counts(&p.rec_thrs, npig, &mut buf.sample_tp);
                        self.accumulate_area_score_order(
                            &score_order,
                            &score_tags,
                            &flat_mixed,
                            npig,
                            a,
                            t_n,
                            r_n,
                            a_n,
                            m_n,
                            &mut buf,
                            &mut out,
                        );
                        Timings::add(&self.timings.accumulate_ns, t);
                    }
                } else {
                    // Allocated once per category and refilled for each area
                    // range: which images contribute depends only on whether they
                    // have annotations, which does not vary by area.
                    let mut matches: Vec<ImgMatch> = Vec::new();
                    let mut order: Vec<(u64, u32, u32)> = Vec::new();
                    let mut order_ready = false;
                    for a in 0..a_n {
                        let t = Instant::now();
                        if matches.is_empty() {
                            matches.resize_with(work.len(), ImgMatch::default);
                        }
                        matches
                            .par_iter_mut()
                            .zip(work.par_iter())
                            .with_min_len(PAR_MIN_IMAGES)
                            .for_each_init(MatchScratch::default, |scratch, (mm, ci)| {
                                self.evaluate_img_into(ci, a, mm, scratch, true);
                            });
                        Timings::add(&self.timings.match_ns, t);
                        let t = Instant::now();
                        if !order_ready {
                            self.build_order(&work, &mut order);
                            order_ready = true;
                        }
                        let npig: usize = matches.iter().map(|mm| mm.n_non_ignore as usize).sum();
                        if npig > 0 {
                            Self::recall_sample_counts(&p.rec_thrs, npig, &mut buf.sample_tp);
                            self.accumulate_area(
                                &work, &matches, &order, npig, a, t_n, r_n, a_n, m_n, &mut buf,
                                &mut out,
                            );
                        }
                        Timings::add(&self.timings.accumulate_ns, t);
                        out.eval_imgs
                            .extend(self.materialise_eval_imgs(&work, &matches, k, a, i_n));
                    }
                }
                {
                    // Copying disjoint category slots changes no arithmetic or ordering.
                    // The short lock avoids unsafe shared writes; matching stays parallel.
                    let mut result = output.lock().expect("evaluation output lock poisoned");
                    let am = a_n * m_n;
                    for t in 0..t_n {
                        let dst = (t * k_n + slot) * am;
                        result.recall[dst..dst + am]
                            .copy_from_slice(&out.recall[t * am..t * am + am]);
                        for r in 0..r_n {
                            let src = (t * r_n + r) * am;
                            let dst = ((t * r_n + r) * k_n + slot) * am;
                            result.precision[dst..dst + am]
                                .copy_from_slice(&out.precision[src..src + am]);
                            result.scores[dst..dst + am]
                                .copy_from_slice(&out.scores[src..src + am]);
                        }
                    }
                }
                out.eval_imgs
            })
            .collect();

        // Indexed parallel collection preserves the public [K][A][I] diagnostic order.
        let eval_imgs = per_cat.into_iter().flatten().collect();
        let mut result = output
            .into_inner()
            .expect("evaluation output lock poisoned");
        result.category_slots = slots;
        (result, eval_imgs)
    }

    /// Expand the compact per-image matches into pycocotools' `evalImgs`
    /// dicts, re-inserting `None` for images with neither ground truth nor
    /// detections so positional indexing still works.
    fn materialise_eval_imgs(
        &self,
        work: &[CatImage<'_>],
        matches: &[ImgMatch],
        k: usize,
        a: usize,
        i_n: usize,
    ) -> Vec<Option<ImgEval>> {
        let p = &self.params;
        let t_n = p.iou_thrs.len();
        let max_det = p.max_dets.last().copied().unwrap_or(0);
        let mut out: Vec<Option<ImgEval>> = vec![None; i_n];
        for (ci, mm) in work.iter().zip(matches.iter()) {
            let g_n = ci.gt_idx.len();
            let d_n = ci.dt_idx.len();
            let gt_ids: Vec<i64> = mm
                .gt_perm
                .iter()
                .map(|&i| self.gt.ids[ci.gt_idx[i as usize] as usize])
                .collect();
            let dt_ids: Vec<i64> = ci.dt_idx.iter().map(|&i| self.dt.ids[i as usize]).collect();
            // pycocotools stores matched *ids*, with 0 meaning unmatched.
            let mut dt_matches = vec![0i64; t_n * d_n];
            let mut gt_matches = vec![0i64; t_n * g_n];
            for t in 0..t_n {
                for d in 0..d_n {
                    let m = mm.dt_match[t * d_n + d];
                    if m >= 0 {
                        dt_matches[t * d_n + d] = gt_ids[m as usize];
                        gt_matches[t * g_n + m as usize] = dt_ids[d];
                    }
                }
            }
            out[ci.img_slot as usize] = Some(ImgEval {
                img_id: p.img_ids[ci.img_slot as usize],
                cat_id: if p.use_cats { p.cat_ids[k] } else { -1 },
                area_idx: a,
                max_det,
                dt_ids,
                gt_ids,
                dt_scores: ci
                    .dt_idx
                    .iter()
                    .map(|&d| self.dt.scores[d as usize])
                    .collect(),
                gt_ignore: mm.gt_ignore.clone(),
                dt_matches,
                gt_matches,
                dt_ignore: (0..t_n * d_n)
                    .map(|i| mm.outcome_at(i % d_n, i / d_n) == IGNORED)
                    .collect(),
            });
        }
        out
    }

    /// Stable descending score order across every detection in `work` (already
    /// capped per image at `max_dets.last()`). Filtering a stable sort by
    /// `d < max_dets[m]` keeps the exact same stable order as pycocotools'
    /// per-image `[0:maxDet]` slice followed by `argsort(-dtScores, kind='mergesort')`,
    /// because `desc_key` induces the exact same order as `cmp_desc_score` and
    /// `par_sort_by_key` / `sort_by_key` are both stable.
    fn build_order(&self, work: &[CatImage<'_>], order: &mut Vec<(u64, u32, u32)>) {
        order.clear();
        let total: usize = work.iter().map(|c| c.dt_idx.len()).sum();
        order.reserve(total);
        for (i, cell) in work.iter().enumerate() {
            for (rank, &d) in cell.dt_idx.iter().enumerate() {
                order.push((desc_key(self.dt.scores[d as usize]), i as u32, rank as u32));
            }
        }
        if order.len() >= 8192 && rayon::current_num_threads() > 1 {
            order.par_sort_by_key(|&(key, _, _)| key);
        } else {
            order.sort_by_key(|&(key, _, _)| key);
        }
    }

    /// Stable descending score order across all detections in `work`, storing
    /// detection areas, LVIS flags, and `m_start` limits directly in score
    /// order so every area range fills and accumulates tags sequentially.
    fn build_score_order(&self, work: &[CatImage<'_>], floor: f64, t_n: usize) -> ScoreOrder {
        let max_dets = &self.params.max_dets;
        let m_n = max_dets.len();
        let mut total_dets = 0usize;
        let mut match_cells = Vec::new();
        for (i, ci) in work.iter().enumerate() {
            let d_n = ci.dt_idx.len();
            if d_n > 0
                && !ci.gt_idx.is_empty()
                && !ci.ious.is_empty()
                && t_n > 0
                && !(ci.max_iou < floor)
            {
                match_cells.push((i as u32, total_dets as u32));
            }
            total_dets += d_n;
        }
        let mut flat_dt_idx = Vec::with_capacity(total_dets);
        let mut first_pos = vec![u32::MAX; m_n];
        let mut order_m_start = Vec::with_capacity(total_dets);
        let mut order_dt_idx = Vec::with_capacity(total_dets);
        let mut order_areas = Vec::with_capacity(total_dets);
        let has_lvis = !self.dt.lvis_mark.is_empty();
        let mut order_lvis = Vec::with_capacity(if has_lvis { total_dets } else { 0 });
        let mut flat_to_order = vec![0u32; total_dets];

        if m_n <= 4 && total_dets < (1 << 30) {
            let mut sort_buf: Vec<(u64, u32)> = Vec::with_capacity(total_dets);
            let mut flat_idx = 0u32;
            for cell in work {
                let mut m_start = 0u32;
                for (rank, &d) in cell.dt_idx.iter().enumerate() {
                    while (m_start as usize) < m_n && rank >= max_dets[m_start as usize] {
                        m_start += 1;
                    }
                    flat_dt_idx.push(d);
                    sort_buf.push((
                        desc_key(self.dt.scores[d as usize]),
                        flat_idx | (m_start << 30),
                    ));
                    flat_idx += 1;
                }
            }
            if sort_buf.len() >= 8192 && rayon::current_num_threads() > 1 {
                sort_buf.par_sort_by_key(|&(key, _)| key);
            } else {
                sort_buf.sort_by_key(|&(key, _)| key);
            }
            let mut unseen = m_n;
            for (n, &(_, payload)) in sort_buf.iter().enumerate() {
                let f_idx = (payload & 0x3FFF_FFFF) as usize;
                let m_start = (payload >> 30) as usize;
                if unseen > 0 {
                    for m in m_start..m_n {
                        if first_pos[m] == u32::MAX {
                            first_pos[m] = n as u32;
                            unseen -= 1;
                        }
                    }
                }
                let dt_i = flat_dt_idx[f_idx];
                flat_to_order[f_idx] = n as u32;
                order_m_start.push(m_start as u32);
                order_dt_idx.push(dt_i);
                order_areas.push(self.dt.areas[dt_i as usize]);
                if has_lvis {
                    order_lvis.push(u8::from(self.dt.lvis_mark[dt_i as usize]));
                }
            }
        } else {
            let mut sort_buf: Vec<(u64, u32, u32)> = Vec::with_capacity(total_dets);
            let mut flat_idx = 0u32;
            for cell in work {
                let mut m_start = 0u32;
                for (rank, &d) in cell.dt_idx.iter().enumerate() {
                    while (m_start as usize) < m_n && rank >= max_dets[m_start as usize] {
                        m_start += 1;
                    }
                    flat_dt_idx.push(d);
                    sort_buf.push((desc_key(self.dt.scores[d as usize]), flat_idx, m_start));
                    flat_idx += 1;
                }
            }
            if sort_buf.len() >= 8192 && rayon::current_num_threads() > 1 {
                sort_buf.par_sort_by_key(|&(key, _, _)| key);
            } else {
                sort_buf.sort_by_key(|&(key, _, _)| key);
            }
            let mut unseen = m_n;
            for (n, &(_, f_idx, m_start)) in sort_buf.iter().enumerate() {
                let f_idx = f_idx as usize;
                let m_start = m_start as usize;
                if unseen > 0 {
                    for m in m_start..m_n {
                        if first_pos[m] == u32::MAX {
                            first_pos[m] = n as u32;
                            unseen -= 1;
                        }
                    }
                }
                let dt_i = flat_dt_idx[f_idx];
                flat_to_order[f_idx] = n as u32;
                order_m_start.push(m_start as u32);
                order_dt_idx.push(dt_i);
                order_areas.push(self.dt.areas[dt_i as usize]);
                if has_lvis {
                    order_lvis.push(u8::from(self.dt.lvis_mark[dt_i as usize]));
                }
            }
        }

        ScoreOrder {
            order_m_start,
            order_dt_idx,
            order_areas,
            order_lvis,
            flat_to_order,
            match_cells,
            first_pos,
        }
    }

    /// Score-ordered linear streaming equivalent of [`Self::accumulate_area`].
    #[allow(clippy::too_many_arguments)]
    fn accumulate_area_score_order(
        &self,
        order: &ScoreOrder,
        score_tags: &[u32],
        flat_mixed: &[u8],
        npig: usize,
        a: usize,
        t_n: usize,
        r_n: usize,
        a_n: usize,
        m_n: usize,
        buf: &mut AccumBuf,
        out: &mut CatOut,
    ) {
        if m_n == 0 || t_n == 0 {
            return;
        }
        let mt = m_n * t_n;
        if buf.hits.len() < mt {
            buf.hits.resize_with(mt, Vec::new);
        }
        for h in &mut buf.hits[..mt] {
            h.clear();
        }
        buf.fp_all.clear();
        buf.fp_all.resize(m_n, 0);
        buf.fp_extra.clear();
        buf.fp_extra.resize(mt, 0);

        let fp_all = &mut buf.fp_all;
        let fp_extra = &mut buf.fp_extra;
        let hits = &mut buf.hits;

        if m_n == 3 {
            let mut fa0 = 0u32;
            let mut fa1 = 0u32;
            let mut fa2 = 0u32;
            for (n, (&tag, &m_start)) in score_tags.iter().zip(&order.order_m_start).enumerate() {
                if tag == DET_ALL_IGNORED {
                    continue;
                }
                let m_start = m_start as usize;
                if tag == DET_ALL_FP {
                    fa2 += 1;
                    if m_start <= 1 {
                        fa1 += 1;
                        if m_start == 0 {
                            fa0 += 1;
                        }
                    }
                } else if tag == DET_ALL_TP {
                    let n32 = n as u32;
                    let fas = [fa0, fa1, fa2];
                    for m in m_start..3 {
                        let base = m * t_n;
                        let fa = fas[m];
                        for t in 0..t_n {
                            hits[base + t].push((fa + fp_extra[base + t], n32));
                        }
                    }
                } else {
                    let n32 = n as u32;
                    let slice = &flat_mixed[tag as usize..tag as usize + t_n];
                    let fas = [fa0, fa1, fa2];
                    for m in m_start..3 {
                        let base = m * t_n;
                        let fa = fas[m];
                        for (t, &o) in slice.iter().enumerate() {
                            if o == TRUE_POSITIVE {
                                hits[base + t].push((fa + fp_extra[base + t], n32));
                            } else if o == FALSE_POSITIVE {
                                fp_extra[base + t] += 1;
                            }
                        }
                    }
                }
            }
            fp_all[0] = fa0;
            fp_all[1] = fa1;
            fp_all[2] = fa2;
        } else if m_n == 1 {
            let mut fa0 = 0u32;
            for (n, &tag) in score_tags.iter().enumerate() {
                if tag == DET_ALL_IGNORED {
                    continue;
                }
                if tag == DET_ALL_FP {
                    fa0 += 1;
                } else if tag == DET_ALL_TP {
                    let n32 = n as u32;
                    for t in 0..t_n {
                        hits[t].push((fa0 + fp_extra[t], n32));
                    }
                } else {
                    let n32 = n as u32;
                    let slice = &flat_mixed[tag as usize..tag as usize + t_n];
                    for (t, &o) in slice.iter().enumerate() {
                        if o == TRUE_POSITIVE {
                            hits[t].push((fa0 + fp_extra[t], n32));
                        } else if o == FALSE_POSITIVE {
                            fp_extra[t] += 1;
                        }
                    }
                }
            }
            fp_all[0] = fa0;
        } else {
            for (n, (&tag, &m_start)) in score_tags.iter().zip(&order.order_m_start).enumerate() {
                if tag == DET_ALL_IGNORED {
                    continue;
                }
                let m_start = m_start as usize;
                if tag == DET_ALL_FP {
                    for m in m_start..m_n {
                        fp_all[m] += 1;
                    }
                } else if tag == DET_ALL_TP {
                    let n32 = n as u32;
                    for m in m_start..m_n {
                        let base = m * t_n;
                        let fa = fp_all[m];
                        for t in 0..t_n {
                            hits[base + t].push((fa + fp_extra[base + t], n32));
                        }
                    }
                } else {
                    let n32 = n as u32;
                    let slice = &flat_mixed[tag as usize..tag as usize + t_n];
                    for m in m_start..m_n {
                        let base = m * t_n;
                        let fa = fp_all[m];
                        for (t, &o) in slice.iter().enumerate() {
                            if o == TRUE_POSITIVE {
                                hits[base + t].push((fa + fp_extra[base + t], n32));
                            } else if o == FALSE_POSITIVE {
                                fp_extra[base + t] += 1;
                            }
                        }
                    }
                }
            }
        }

        let npig_f = npig as f64;
        let need = &buf.sample_tp;
        let first_pos = &order.first_pos;
        let score_of = |pos: usize| self.dt.scores[order.order_dt_idx[pos] as usize];

        for m in 0..m_n {
            let has_dets = first_pos[m] != u32::MAX;
            let base = m * t_n;
            let fa = fp_all[m];
            for t in 0..t_n {
                let sample = |ri: usize| (t * r_n + ri) * a_n * m_n + a * m_n + m;
                let h = &hits[base + t];
                let tp = h.len();
                out.recall[(t * a_n + a) * m_n + m] =
                    if !has_dets { 0.0 } else { tp as f64 / npig_f };

                let mut pending = r_n;
                while pending > 0 && (!has_dets || need[pending - 1] > tp) {
                    pending -= 1;
                    out.precision[sample(pending)] = 0.0;
                    out.scores[sample(pending)] = 0.0;
                }
                if !has_dets {
                    continue;
                }

                let mut envelope = if tp == 0 {
                    let fp = (fa + fp_extra[base + t]) as f64;
                    0.0 / (fp + 0.0 + EPS)
                } else {
                    f64::NEG_INFINITY
                };
                for k in (1..=tp).rev() {
                    let (fp_k, n_pos) = h[k - 1];
                    let value = k as f64 / (fp_k as f64 + k as f64 + EPS);
                    if value > envelope {
                        envelope = value;
                    }
                    if pending > 0 && need[pending - 1] == k {
                        let score = score_of(n_pos as usize);
                        while pending > 0 && need[pending - 1] == k {
                            pending -= 1;
                            out.precision[sample(pending)] = envelope;
                            out.scores[sample(pending)] = score;
                        }
                    }
                }
                if pending > 0 {
                    let first_score = score_of(first_pos[m] as usize);
                    while pending > 0 {
                        pending -= 1;
                        out.precision[sample(pending)] = envelope;
                        out.scores[sample(pending)] = first_score;
                    }
                }
            }
        }
    }

    /// For each recall sample `i`, the true-positive count at which the curve
    /// is sampled: the fewest `tp` for which `!(tp as f64 / npig as f64 < r)`
    /// holds for `r = rec_thrs[i]` and every earlier threshold, or `npig + 1`
    /// if none does.
    ///
    /// The comparison is the one made on each recall value, and it is monotone
    /// in `tp` because correctly rounded division is. Samples are assigned in
    /// threshold order, so a sample never precedes an earlier one; the running
    /// maximum keeps that for unsorted custom grids. NaN thresholds give 0, as
    /// `!(x < NaN)` is always true.
    fn recall_sample_counts(rec_thrs: &[f64], npig: usize, out: &mut Vec<usize>) {
        let npig_f = npig as f64;
        out.clear();
        let mut previous = 0;
        out.extend(rec_thrs.iter().map(|&r| {
            let (mut lo, mut hi) = (0usize, npig + 1);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if !((mid as f64 / npig_f) < r) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            previous = previous.max(lo);
            previous
        }));
    }

    /// The body of pycocotools' `accumulate` for all `maxDets` limits of one
    /// `(category, area)` in a single pass over `order`.
    ///
    /// Exactness:
    /// - Splitting false positives into `fp_all[m]` (from `DET_ALL_FP`, uniform
    ///   across all thresholds) and `fp_extra[m * t_n + t]` (from mixed
    ///   detections) preserves the exact running FP count `fp_all[m] + fp_extra[...]`
    ///   before each true positive for every `(m, t)` pair.
    /// - Between consecutive true positives, FP count only increases while TP
    ///   is constant, so precision `tp / (fp + tp + EPS)` can only decrease.
    ///   Therefore the right-to-left monotone precision envelope takes its
    ///   maximum exclusively at true-positive positions (or at the final point
    ///   when `tp == 0`), and `EPS` is kept verbatim in `(fp + tp + EPS)`.
    ///
    /// `npig` is the number of non-ignored ground truths, which must be
    /// positive; the caller skips the area otherwise, as pycocotools does.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_area(
        &self,
        work: &[CatImage<'_>],
        matches: &[ImgMatch],
        order: &[(u64, u32, u32)],
        npig: usize,
        a: usize,
        t_n: usize,
        r_n: usize,
        a_n: usize,
        m_n: usize,
        buf: &mut AccumBuf,
        out: &mut CatOut,
    ) {
        if m_n == 0 || t_n == 0 {
            return;
        }
        let max_dets = &self.params.max_dets;
        let mt = m_n * t_n;
        if buf.hits.len() < mt {
            buf.hits.resize_with(mt, Vec::new);
        }
        for h in &mut buf.hits[..mt] {
            h.clear();
        }
        buf.fp_all.clear();
        buf.fp_all.resize(m_n, 0);
        buf.fp_extra.clear();
        buf.fp_extra.resize(mt, 0);
        buf.first_pos.clear();
        buf.first_pos.resize(m_n, u32::MAX);

        let fp_all = &mut buf.fp_all;
        let fp_extra = &mut buf.fp_extra;
        let first_pos = &mut buf.first_pos;
        let hits = &mut buf.hits;
        let mut unseen_first = m_n;

        for (n, &(_, img_i, d)) in order.iter().enumerate() {
            let d_usize = d as usize;
            if unseen_first > 0 {
                for m in 0..m_n {
                    if d_usize < max_dets[m] && first_pos[m] == u32::MAX {
                        first_pos[m] = n as u32;
                        unseen_first -= 1;
                    }
                }
            }
            let mm = &matches[img_i as usize];
            let tag = mm.det_tag[d_usize];
            if tag == DET_ALL_IGNORED {
                continue;
            }
            if tag == DET_ALL_FP {
                for m in 0..m_n {
                    if d_usize < max_dets[m] {
                        fp_all[m] += 1;
                    }
                }
            } else if tag == DET_ALL_TP {
                let n32 = n as u32;
                for m in 0..m_n {
                    if d_usize < max_dets[m] {
                        let base = m * t_n;
                        let fa = fp_all[m];
                        for t in 0..t_n {
                            hits[base + t].push((fa + fp_extra[base + t], n32));
                        }
                    }
                }
            } else {
                let n32 = n as u32;
                let slice = &mm.mixed_outcomes[tag as usize..tag as usize + t_n];
                for m in 0..m_n {
                    if d_usize < max_dets[m] {
                        let base = m * t_n;
                        let fa = fp_all[m];
                        for (t, &o) in slice.iter().enumerate() {
                            if o == TRUE_POSITIVE {
                                hits[base + t].push((fa + fp_extra[base + t], n32));
                            } else if o == FALSE_POSITIVE {
                                fp_extra[base + t] += 1;
                            }
                        }
                    }
                }
            }
        }

        let npig_f = npig as f64;
        let need = &buf.sample_tp;
        let score_of = |pos: usize| {
            let (_, img_i, d) = order[pos];
            self.dt.scores[work[img_i as usize].dt_idx[d as usize] as usize]
        };

        for m in 0..m_n {
            let has_dets = first_pos[m] != u32::MAX;
            let base = m * t_n;
            let fa = fp_all[m];
            for t in 0..t_n {
                let sample = |ri: usize| (t * r_n + ri) * a_n * m_n + a * m_n + m;
                let h = &hits[base + t];
                let tp = h.len();
                out.recall[(t * a_n + a) * m_n + m] =
                    if !has_dets { 0.0 } else { tp as f64 / npig_f };

                let mut pending = r_n;
                while pending > 0 && (!has_dets || need[pending - 1] > tp) {
                    pending -= 1;
                    out.precision[sample(pending)] = 0.0;
                    out.scores[sample(pending)] = 0.0;
                }
                if !has_dets {
                    continue;
                }

                let mut envelope = if tp == 0 {
                    let fp = (fa + fp_extra[base + t]) as f64;
                    0.0 / (fp + 0.0 + EPS)
                } else {
                    f64::NEG_INFINITY
                };
                for k in (1..=tp).rev() {
                    let (fp_k, n_pos) = h[k - 1];
                    let value = k as f64 / (fp_k as f64 + k as f64 + EPS);
                    if value > envelope {
                        envelope = value;
                    }
                    if pending > 0 && need[pending - 1] == k {
                        let score = score_of(n_pos as usize);
                        while pending > 0 && need[pending - 1] == k {
                            pending -= 1;
                            out.precision[sample(pending)] = envelope;
                            out.scores[sample(pending)] = score;
                        }
                    }
                }
                if pending > 0 {
                    let first_score = score_of(first_pos[m] as usize);
                    while pending > 0 {
                        pending -= 1;
                        out.precision[sample(pending)] = envelope;
                        out.scores[sample(pending)] = first_score;
                    }
                }
            }
        }
    }

    /// Per-instance verdicts for one (IoU threshold, area range, maxDet).
    ///
    /// Extension API. Everything diagnostic — TP/FP/FN listings, confusion
    /// matrices, mean IoU, calibration — should be built from this rather than
    /// re-deriving its own matching, so it cannot disagree with the AP numbers.
    ///
    /// Detections beyond `max_det` for an (image, category) are not returned
    /// at all, because the AP arithmetic never saw them either.
    pub fn per_instance(
        &self,
        t_idx: usize,
        a_idx: usize,
        max_det: usize,
    ) -> (Vec<DetRecord>, Vec<GtRecord>) {
        let p = &self.params;
        (0..self.n_groups)
            .into_par_iter()
            .map(|k| {
                let work = self.prepare_category(k);
                let cat_id = if p.use_cats { p.cat_ids[k] } else { -1 };
                let mut dets = Vec::new();
                let mut gts = Vec::new();
                for ci in &work {
                    let Some(mm) = self.evaluate_img(ci, a_idx) else {
                        continue;
                    };
                    let img_id = p.img_ids[ci.img_slot as usize];
                    let g_n = ci.gt_idx.len();
                    let d_full = ci.dt_idx.len();
                    let d_n = d_full.min(max_det);
                    let mut gt_matched = vec![false; g_n];
                    for d in 0..d_n {
                        let di = ci.dt_idx[d] as usize;
                        let slot = mm.dt_match[t_idx * d_full + d];
                        let (gt_id, iou) = if slot < 0 {
                            (-1, 0.0)
                        } else {
                            let gsrc = mm.gt_perm[slot as usize] as usize;
                            gt_matched[gsrc] = true;
                            (
                                self.gt.ids[ci.gt_idx[gsrc] as usize],
                                ci.ious[d * g_n + gsrc],
                            )
                        };
                        dets.push(DetRecord {
                            img_id,
                            cat_id,
                            dt_id: self.dt.ids[di],
                            score: self.dt.scores[di],
                            gt_id,
                            iou,
                            ignore: mm.outcome_at(d, t_idx) == IGNORED,
                        });
                    }
                    for (slot, &perm) in mm.gt_perm.iter().enumerate() {
                        let gsrc = perm as usize;
                        gts.push(GtRecord {
                            img_id,
                            cat_id,
                            gt_id: self.gt.ids[ci.gt_idx[gsrc] as usize],
                            ignore: mm.gt_ignore[slot],
                            matched: gt_matched[gsrc],
                        });
                    }
                }
                (dets, gts)
            })
            .reduce(
                || (Vec::new(), Vec::new()),
                |mut a, b| {
                    a.0.extend(b.0);
                    a.1.extend(b.1);
                    a
                },
            )
    }

    /// Outcomes at every IoU threshold for area range `a_idx`, keeping the
    /// first `max_det` detections of each (image, category).
    ///
    /// Extension API, like `per_instance`, but one matching serves all
    /// thresholds. `max_det` above `max_dets.last()` keeps nothing more: the
    /// engine truncates to that before matching.
    pub fn outcomes(&self, a_idx: usize, max_det: usize) -> Outcomes {
        let sequential = run_on_caller(self.gt.len() + self.dt.len());
        self.outcomes_on(a_idx, max_det, sequential)
    }

    /// [`Self::outcomes`], on the calling thread or on the pool.
    fn outcomes_on(&self, a_idx: usize, max_det: usize, sequential: bool) -> Outcomes {
        let p = &self.params;
        let t_n = p.iou_thrs.len();
        let max_det_all = p.max_dets.last().copied().unwrap_or(0);
        // A cell reports its first `min(detections, cap)` detections: the
        // engine cuts to `max_dets.last()` before matching, then to `max_det`.
        let cap = max_det_all.min(max_det);
        let a_rng = p.area_rng[a_idx];

        // Every cell in category, then image order, in units of at most
        // PAR_MIN_IMAGES cells of one category. Each unit's detections are a
        // known contiguous range of the output, so units fill it in parallel
        // without per-unit buffers, and the order does not depend on threads.
        let mut cells: Vec<(u32, Option<Run>, Option<Run>)> = Vec::new();
        let mut units: Vec<(usize, std::ops::Range<usize>, usize)> = Vec::new();
        let mut total = 0usize;
        let threads = rayon::current_num_threads();
        for k in 0..self.n_groups {
            let start = cells.len();
            cells.extend(RunJoin::new(
                self.gt_groups.group(k),
                self.dt_groups.group(k),
            ));
            let group_len = cells.len() - start;
            let step = if !sequential && self.n_groups < threads * 2 && group_len >= 32 {
                (group_len / (threads * 4)).clamp(16, PAR_MIN_IMAGES)
            } else {
                PAR_MIN_IMAGES
            };
            for c0 in (start..cells.len()).step_by(step) {
                let c1 = (c0 + step).min(cells.len());
                let len: usize = cells[c0..c1]
                    .iter()
                    .map(|&(_, _, dr)| dr.map_or(0, |r| (r.len as usize).min(cap)))
                    .sum();
                units.push((k, c0..c1, len));
                total += len;
            }
        }
        let mut out = Outcomes {
            cat_slot: vec![0; total],
            img_id: vec![0; total],
            score: vec![0.0; total],
            outcome: vec![IGNORED; total * t_n],
            npig: vec![0; self.n_groups],
        };
        let mut work = Vec::with_capacity(units.len());
        {
            let mut cat_slot = &mut out.cat_slot[..];
            let mut img_id = &mut out.img_id[..];
            let mut score = &mut out.score[..];
            let mut outcome = &mut out.outcome[..];
            for (k, range, len) in units {
                let (a, rest) = std::mem::take(&mut cat_slot).split_at_mut(len);
                cat_slot = rest;
                let (b, rest) = std::mem::take(&mut img_id).split_at_mut(len);
                img_id = rest;
                let (c, rest) = std::mem::take(&mut score).split_at_mut(len);
                score = rest;
                let (d, rest) = std::mem::take(&mut outcome).split_at_mut(len * t_n);
                outcome = rest;
                work.push((k, range, a, b, c, d));
            }
        }
        type Unit<'a> = (
            usize,
            std::ops::Range<usize>,
            &'a mut [u32],
            &'a mut [i64],
            &'a mut [f64],
            &'a mut [u8],
        );
        let unit = |(k, range, cat_slot, img_id, score, outcome): Unit<'_>| {
            let mut cell = CatImage::empty();
            let mut keys = Vec::new();
            let mut mm = ImgMatch::default();
            let mut scratch = MatchScratch::default();
            let (mut at, mut npig) = (0usize, 0u64);
            for &(img_slot, gr, dr) in &cells[range] {
                let id = p.img_ids[img_slot as usize];
                // One-sided cells, which are most cells, take the outcome
                // `evaluate_img_into` gives them without IoU or matching:
                // ground truth without detections contributes its count of
                // non-ignored ground truth, and detections without ground
                // truth are false positives unless ignored as unmatched.
                // `outcomes_agree_with_per_instance_at_every_threshold`
                // compares both with the general path.
                match (gr, dr) {
                    (Some(g), None) => {
                        npig += self
                            .gt_groups
                            .indices(&g)
                            .iter()
                            .filter(|&&g| {
                                let g = g as usize;
                                let a = self.gt.areas[g];
                                !(self.gt.ignore[g] || a < a_rng[0] || a > a_rng[1])
                            })
                            .count() as u64;
                    }
                    (None, Some(r)) => {
                        let order = sort_by_score(
                            &self.dt.scores,
                            self.dt_groups.indices(&r),
                            cap,
                            &mut keys,
                        );
                        let d_n = order.len();
                        let has_lvis = !self.dt.lvis_mark.is_empty();
                        for (j, &src) in order[..d_n].iter().enumerate() {
                            let src = src as usize;
                            let a = self.dt.areas[src];
                            let ignored = a < a_rng[0]
                                || a > a_rng[1]
                                || (has_lvis && self.dt.lvis_mark[src]);
                            cat_slot[at + j] = k as u32;
                            img_id[at + j] = id;
                            score[at + j] = self.dt.scores[src];
                            outcome[(at + j) * t_n..(at + j + 1) * t_n].fill(if ignored {
                                IGNORED
                            } else {
                                FALSE_POSITIVE
                            });
                        }
                        at += d_n;
                    }
                    _ => {
                        self.fill_cell(img_slot, gr, dr, max_det_all, &mut cell, &mut keys);
                        self.evaluate_img_into(&cell, a_idx, &mut mm, &mut scratch, false);
                        npig += mm.n_non_ignore as u64;
                        let d_n = cell.dt_idx.len().min(max_det);
                        cat_slot[at..at + d_n].fill(k as u32);
                        img_id[at..at + d_n].fill(id);
                        for (j, &d) in cell.dt_idx[..d_n].iter().enumerate() {
                            score[at + j] = self.dt.scores[d as usize];
                            let dst = &mut outcome[(at + j) * t_n..(at + j + 1) * t_n];
                            match mm.det_tag[j] {
                                DET_ALL_IGNORED => dst.fill(IGNORED),
                                DET_ALL_FP => dst.fill(FALSE_POSITIVE),
                                DET_ALL_TP => dst.fill(TRUE_POSITIVE),
                                off => dst.copy_from_slice(
                                    &mm.mixed_outcomes[off as usize..off as usize + t_n],
                                ),
                            }
                        }
                        at += d_n;
                    }
                }
            }
            debug_assert_eq!(at, score.len(), "a unit filled its whole range");
            (k, npig)
        };
        let npig: Vec<(usize, u64)> = if sequential || work.len() <= 1 {
            work.into_iter().map(unit).collect()
        } else {
            work.into_par_iter().map(unit).collect()
        };
        for (k, v) in npig {
            out.npig[k] += v;
        }
        out
    }
}

/// Working buffers for one image's match, reused across images.
#[derive(Default)]
struct MatchScratch {
    ignore: Vec<bool>,
    gt_perm: Vec<u32>,
    gt_crowd: Vec<bool>,
    gt_matched: Vec<bool>,
    /// Pre-filtered `(gind, iou)` pairs above `floor` for `t_n > 1`.
    scan_pairs: Vec<(u32, f64)>,
    /// Active `(dind, start, end)` slices into `scan_pairs`.
    active_dets: Vec<(u32, u32, u32)>,
}

/// Score-sorted category arrays for [`Evaluator::accumulate_area_score_order`].
struct ScoreOrder {
    order_m_start: Vec<u32>,
    order_dt_idx: Vec<u32>,
    order_areas: Vec<f64>,
    order_lvis: Vec<u8>,
    flat_to_order: Vec<u32>,
    match_cells: Vec<(u32, u32)>,
    first_pos: Vec<u32>,
}

#[derive(Default)]
struct AccumBuf {
    /// Per `(m, t)` list of `(false positives before it, position in order)` at each TP.
    hits: Vec<Vec<(u32, u32)>>,
    /// Uniform false-positive count per `maxDets` limit.
    fp_all: Vec<u32>,
    /// Additional false-positive count from mixed-verdict detections per `(m, t)`.
    fp_extra: Vec<u32>,
    /// First position in `order` kept by each `maxDets` limit (`u32::MAX` if empty).
    first_pos: Vec<u32>,
    /// `Evaluator::recall_sample_counts` for the current category and area.
    sample_tp: Vec<usize>,
}

/// Outcomes gathered by `Evaluator::gather_outcomes`.
pub const IGNORED: u8 = 0;
pub const TRUE_POSITIVE: u8 = 1;
pub const FALSE_POSITIVE: u8 = 2;

struct CatOut {
    precision: Vec<f64>,
    recall: Vec<f64>,
    scores: Vec<f64>,
    eval_imgs: Vec<Option<ImgEval>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenarios small enough that the expected numbers can be worked out by
    /// hand. The Python suite proves we agree with pycocotools on real data;
    /// these pin the individual rules, so a failure says *which* rule broke
    /// instead of "AP moved".
    fn boxes(
        ids: &[i64],
        scores: &[f64],
        rects: &[[f64; 4]],
        cat_slots: &[u32],
        iscrowd: &[bool],
    ) -> Instances {
        let n = ids.len();
        assert_eq!(scores.len(), n);
        assert_eq!(rects.len(), n);
        Instances {
            ids: ids.to_vec(),
            scores: scores.to_vec(),
            areas: rects.iter().map(|b| b[2] * b[3]).collect(),
            iscrowd: iscrowd.to_vec(),
            // pycocotools derives `ignore` from `iscrowd`; do the same here so
            // the fixtures cannot drift from the Python layer.
            ignore: iscrowd.to_vec(),
            lvis_mark: vec![false; n],
            bboxes: Vec::new(),
            img_slot: vec![0; n],
            cat_slot: cat_slots.to_vec(),
            geom: GeomStore::Bboxes(rects.to_vec()),
        }
    }

    fn no_boxes() -> Instances {
        boxes(&[], &[], &[], &[], &[])
    }

    #[test]
    fn geometry_cap_preserves_category_major_ties_nan_and_image_limits() {
        let mut dt = boxes(
            &[1, 2, 3, 4, 5, 6],
            &[0.5, 0.5, 0.9, f64::NAN, -0.0, 0.0],
            &[[0.0, 0.0, 1.0, 1.0]; 6],
            &[1, 0, 1, 0, 0, 0],
            &[false; 6],
        );
        dt.img_slot = vec![0, 0, 0, 0, 1, 1];
        assert_eq!(
            detection_geometry_keep(&dt, 2, false, 2),
            vec![false, true, true, false, true, true]
        );
        assert_eq!(
            detection_geometry_keep(&dt, 2, true, 1),
            vec![false, true, true, false, true, false]
        );
        assert_eq!(detection_geometry_keep(&dt, 2, false, 0), vec![false; 6]);
        dt.img_slot[4] = 100_000;
        assert_eq!(
            detection_geometry_keep(&dt, 2, false, 2),
            vec![false, true, true, false, true, true]
        );
    }

    /// One image, one category, one IoU threshold, three recall thresholds.
    /// Keeps every output array indexable as `precision[r]` / `recall[0]`.
    fn params() -> EvalParams {
        EvalParams {
            img_ids: vec![100],
            cat_ids: vec![7],
            iou_thrs: vec![0.5],
            rec_thrs: vec![0.0, 0.5, 1.0],
            max_dets: vec![10],
            area_rng: vec![[0.0, 1e10]],
            use_cats: true,
            iou_type: IouType::Bbox,
            kpt_sigmas: Vec::new(),
            use_area: true,
        }
    }

    const UNIT: [f64; 4] = [0.0, 0.0, 10.0, 10.0];

    #[test]
    fn precision_keeps_the_np_spacing_epsilon() {
        // The single most-copied divergence: `tp / (fp + tp)` instead of
        // `tp / (fp + tp + np.spacing(1))`. They differ only when fp + tp == 1
        // — the first point of every curve — so a test on a one-detection
        // scenario is exactly where it shows.
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let (res, _) = Evaluator::new(params(), gt, dt).run(false);

        assert_eq!(res.precision[0], 1.0 / (1.0 + EPS));
        assert_ne!(res.precision[0], 1.0, "the epsilon was dropped");
        assert_eq!(res.recall[0], 1.0);
        assert_eq!(res.scores[0], 0.9);
    }

    #[test]
    fn ground_truth_with_no_detections_scores_zero_not_absent() {
        // 0.0 and -1.0 mean different things: -1 is "this category has no
        // ground truth here" and summarize() filters it out of the mean, so
        // reporting -1 here would quietly delete a category from mAP.
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let (res, _) = Evaluator::new(params(), gt, no_boxes()).run(false);

        assert_eq!(res.recall[0], 0.0);
        assert!(
            res.precision.iter().all(|&v| v == 0.0),
            "{:?}",
            res.precision
        );
    }

    #[test]
    fn detections_with_no_ground_truth_are_absent_not_zero() {
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let (res, _) = Evaluator::new(params(), no_boxes(), dt).run(false);

        assert_eq!(res.recall[0], -1.0);
        assert!(
            res.precision.iter().all(|&v| v == -1.0),
            "{:?}",
            res.precision
        );
    }

    #[test]
    fn crowd_ground_truth_absorbs_extra_detections() {
        // A detection landing inside a crowd region is ignored, not counted
        // as a false positive. Without that the second detection below would
        // be an FP and precision would fall.
        let gt = boxes(
            &[1, 2],
            &[0.0, 0.0],
            &[UNIT, [50.0, 0.0, 50.0, 50.0]],
            &[0, 0],
            &[false, true],
        );
        let dt = boxes(
            &[11, 12],
            &[0.9, 0.8],
            &[UNIT, [60.0, 10.0, 10.0, 10.0]],
            &[0, 0],
            &[false, false],
        );
        let (res, imgs) = Evaluator::new(params(), gt, dt).run(true);

        let e = imgs.iter().flatten().next().expect("one image evaluated");
        assert_eq!(
            e.gt_ignore,
            vec![false, true],
            "crowd sorts last and is ignored"
        );
        assert_eq!(
            e.dt_matches,
            vec![1, 2],
            "second detection matched the crowd"
        );
        assert_eq!(
            e.dt_ignore,
            vec![false, true],
            "a crowd match is neither TP nor FP"
        );
        assert_eq!(res.recall[0], 1.0);
        assert_eq!(res.precision[0], 1.0 / (1.0 + EPS));
    }

    #[test]
    fn tied_scores_resolve_to_annotation_order() {
        // The greedy matcher takes detections in order, so with equal scores
        // the annotation order decides which ground truth gets claimed. An
        // unstable sort would make this arbitrary — and the totals can stay
        // the same while the *assignment* changes, which is why this asserts
        // ids rather than counts.
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let forward = boxes(
            &[11, 12],
            &[0.5, 0.5],
            &[UNIT, UNIT],
            &[0, 0],
            &[false, false],
        );
        let (_, imgs) = Evaluator::new(params(), gt, forward).run(true);
        let e = imgs.iter().flatten().next().unwrap();
        assert_eq!(e.dt_ids, [11, 12]);

        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let reversed = boxes(
            &[12, 11],
            &[0.5, 0.5],
            &[UNIT, UNIT],
            &[0, 0],
            &[false, false],
        );
        let (_, imgs) = Evaluator::new(params(), gt, reversed).run(true);
        let e = imgs.iter().flatten().next().unwrap();
        assert_eq!(
            e.dt_ids,
            vec![12, 11],
            "order follows the input, not the ids"
        );
    }

    #[test]
    fn max_dets_truncates_by_score() {
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let dt = boxes(
            &[11, 12, 13],
            &[0.7, 0.9, 0.8],
            &[UNIT, UNIT, UNIT],
            &[0, 0, 0],
            &[false, false, false],
        );
        let mut p = params();
        p.max_dets = vec![2];
        let (_, imgs) = Evaluator::new(p, gt, dt).run(true);

        let e = imgs.iter().flatten().next().unwrap();
        assert_eq!(
            e.dt_ids,
            vec![12, 13],
            "the two highest scores, in score order"
        );
    }

    #[test]
    fn area_range_excludes_ground_truth_from_the_denominator() {
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]); // area 100
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let mut p = params();
        p.area_rng = vec![[0.0, 50.0]];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        // The only ground truth is outside the range, so the category has
        // nothing to score against.
        assert_eq!(res.recall[0], -1.0);
    }

    #[test]
    fn area_range_bounds_are_inclusive() {
        // pycocotools ignores when `area < lo || area > hi`, so a ground truth
        // sitting exactly on a bound stays in. COCO's boundaries are 32^2 and
        // 96^2 and real annotations do land on them.
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]); // area exactly 100
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let mut p = params();
        p.area_rng = vec![[100.0, 100.0]];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);
        assert_eq!(res.recall[0], 1.0);
    }

    #[test]
    fn iou_below_threshold_does_not_match() {
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        // Overlap 5x5 = 25, union 100 + 100 - 25 = 175, IoU = 0.1428...
        let dt = boxes(&[11], &[0.9], &[[5.0, 5.0, 10.0, 10.0]], &[0], &[false]);
        let (res, _) = Evaluator::new(params(), gt, dt).run(false);

        assert_eq!(
            res.recall[0], 0.0,
            "0.14 IoU must not clear a 0.5 threshold"
        );
        assert!(res.precision.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn use_cats_off_merges_categories() {
        // Class-agnostic (proposal) scoring: a detection of the wrong class
        // may match. With categories on, these two never meet.
        let make = || {
            (
                boxes(&[1], &[0.0], &[UNIT], &[0], &[false]),
                boxes(&[11], &[0.9], &[UNIT], &[1], &[false]),
            )
        };
        let mut p = params();
        p.cat_ids = vec![7, 8];

        let (gt, dt) = make();
        let (with_cats, _) = Evaluator::new(p.clone(), gt, dt).run(false);
        // Category 7 has the ground truth and no detection of its own.
        assert_eq!(with_cats.recall[0], 0.0);

        let (gt, dt) = make();
        p.use_cats = false;
        let (without_cats, _) = Evaluator::new(p, gt, dt).run(false);
        assert_eq!(
            without_cats.counts[2], 1,
            "categories collapse to one group"
        );
        assert_eq!(without_cats.recall[0], 1.0);
    }

    /// Four well-separated ground truths and six detections that land, in
    /// score order, as TP FP TP TP FP FP.
    ///
    /// Everything else in this module uses one or two detections, which makes
    /// the precision/recall curve a single point — and a point cannot detect a
    /// broken envelope, a wrong recall readout, or an off-by-one in the
    /// threshold walk. This is the fixture that gives the curve a shape.
    fn curve_scenario() -> (Instances, Instances) {
        let gt = boxes(
            &[1, 2, 3, 4],
            &[0.0; 4],
            &[
                [0.0, 0.0, 10.0, 10.0],
                [100.0, 0.0, 10.0, 10.0],
                [200.0, 0.0, 10.0, 10.0],
                [300.0, 0.0, 10.0, 10.0], // never found
            ],
            &[0; 4],
            &[false; 4],
        );
        let dt = boxes(
            &[11, 12, 13, 14, 15, 16],
            &[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            &[
                [0.0, 0.0, 10.0, 10.0],     // TP, gt 1
                [0.0, 100.0, 10.0, 10.0],   // FP
                [100.0, 0.0, 10.0, 10.0],   // TP, gt 2
                [200.0, 0.0, 10.0, 10.0],   // TP, gt 3
                [100.0, 100.0, 10.0, 10.0], // FP
                [200.0, 100.0, 10.0, 10.0], // FP
            ],
            &[0; 6],
            &[false; 6],
        );
        (gt, dt)
    }

    #[test]
    fn precision_recall_curve_is_built_point_by_point() {
        // Hand-computed against pycocotools' arithmetic, with npig = 4:
        //
        //   n | verdict | tp fp |   rc  | raw pr
        //   0 |   TP    |  1  0 | 0.25  | 1/(1+eps)
        //   1 |   FP    |  1  1 | 0.25  | 0.5
        //   2 |   TP    |  2  1 | 0.50  | 2/3
        //   3 |   TP    |  3  1 | 0.75  | 0.75
        //   4 |   FP    |  3  2 | 0.75  | 0.6
        //   5 |   FP    |  3  3 | 0.75  | 0.5
        //
        // The backward max lifts pr[1] and pr[2] to 0.75. Sampling at
        // recall 0.0/0.25/0.50/0.75/1.00 with side='left' then reads indices
        // 0, 0, 2, 3, and past the end.
        let (gt, dt) = curve_scenario();
        let mut p = params();
        p.rec_thrs = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        let first = 1.0 / (1.0 + EPS);
        assert_eq!(
            res.precision,
            vec![first, first, 0.75, 0.75, 0.0],
            "the envelope, the sampling side, and the run-off-the-end fill"
        );
        assert_eq!(
            res.scores,
            vec![0.9, 0.9, 0.7, 0.6, 0.0],
            "scores are sampled at the same indices as precision"
        );
        assert_eq!(
            res.recall[0], 0.75,
            "recall is the *last* point, not the first"
        );
    }

    #[test]
    fn precision_envelope_is_monotone_and_not_the_raw_curve() {
        // Stated separately from the exact values because it is the property
        // people rely on: raw precision at index 2 is 2/3, and the reported
        // value must be the 0.75 that comes later in the curve.
        let (gt, dt) = curve_scenario();
        let mut p = params();
        p.rec_thrs = vec![0.5];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        assert_eq!(res.precision[0], 0.75);
        assert_ne!(res.precision[0], 2.0 / 3.0, "the envelope was not applied");
    }

    #[test]
    fn precision_envelope_propagates_leftward_not_rightward() {
        // The curve above only ever falls, so sweeping the envelope the wrong
        // way happens to give the same answer at every sampled index. This one
        // *rises*: two false positives first, then four true positives, so the
        // best precision is at the very end and has to travel left.
        //
        //   n | verdict | tp fp |  rc  | raw pr
        //   0 |   FP    |  0  1 | 0.00 | 0
        //   1 |   FP    |  0  2 | 0.00 | 0
        //   2 |   TP    |  1  2 | 0.25 | 1/3
        //   3 |   TP    |  2  2 | 0.50 | 0.5
        //   4 |   TP    |  3  2 | 0.75 | 0.6
        //   5 |   TP    |  4  2 | 1.00 | 2/3
        //
        // Sweeping right-to-left makes every entry 2/3. Sweeping left-to-right
        // would leave 0, 1/3, 0.5 and 0.6 in place — all of them sampled.
        let gt = boxes(
            &[1, 2, 3, 4],
            &[0.0; 4],
            &[
                [0.0, 0.0, 10.0, 10.0],
                [100.0, 0.0, 10.0, 10.0],
                [200.0, 0.0, 10.0, 10.0],
                [300.0, 0.0, 10.0, 10.0],
            ],
            &[0; 4],
            &[false; 4],
        );
        let dt = boxes(
            &[11, 12, 13, 14, 15, 16],
            &[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            &[
                [0.0, 500.0, 10.0, 10.0],   // FP
                [100.0, 500.0, 10.0, 10.0], // FP
                [0.0, 0.0, 10.0, 10.0],     // TP
                [100.0, 0.0, 10.0, 10.0],   // TP
                [200.0, 0.0, 10.0, 10.0],   // TP
                [300.0, 0.0, 10.0, 10.0],   // TP
            ],
            &[0; 6],
            &[false; 6],
        );
        let mut p = params();
        p.rec_thrs = vec![0.0, 0.25, 0.5, 0.75, 1.0];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        assert_eq!(res.precision, vec![2.0 / 3.0; 5]);
        assert_eq!(res.recall[0], 1.0);
    }

    #[test]
    fn an_iou_exactly_on_the_threshold_matches() {
        // The matcher's condition is `if v < best { continue }`, i.e. it
        // accepts `v >= best`. Flipping it to `<=` — which reads just as
        // naturally — rejects a detection sitting exactly on the threshold.
        // Box areas of 200 and 100 with a 100 overlap give exactly 0.5, no
        // rounding involved.
        let gt = boxes(&[1], &[0.0], &[[0.0, 0.0, 10.0, 10.0]], &[0], &[false]);
        let dt = boxes(&[11], &[0.9], &[[0.0, 0.0, 10.0, 20.0]], &[0], &[false]);
        let (res, _) = Evaluator::new(params(), gt, dt).run(false);

        assert_eq!(res.recall[0], 1.0, "IoU == threshold must match");
    }

    #[test]
    fn tied_ious_go_to_the_last_ground_truth_scanned() {
        // Two ground truths at exactly the same IoU. `v >= best` keeps
        // overwriting, so the highest index wins — observable through
        // `dtMatches`, and worth pinning because it is the kind of detail a
        // rewrite silently changes.
        let gt = boxes(
            &[1, 2],
            &[0.0, 0.0],
            &[[0.0, 0.0, 10.0, 10.0], [0.0, 10.0, 10.0, 10.0]],
            &[0, 0],
            &[false, false],
        );
        let dt = boxes(&[11], &[0.9], &[[0.0, 0.0, 10.0, 20.0]], &[0], &[false]);
        let (_, imgs) = Evaluator::new(params(), gt, dt).run(true);

        let e = imgs.iter().flatten().next().unwrap();
        assert_eq!(
            e.dt_matches,
            [2],
            "the later ground truth wins an exact tie"
        );
    }

    #[test]
    fn each_max_dets_setting_sees_its_own_slice() {
        // Detections are truncated to max_dets.last() once, then each maxDets
        // entry cuts the sorted list again. Using `first()` for the initial
        // truncation would starve every larger setting.
        let (gt, dt) = curve_scenario();
        let mut p = params();
        p.max_dets = vec![2, 10];
        p.rec_thrs = vec![0.0];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        assert_eq!(res.counts[4], 2);
        // maxDets = 2 sees TP, FP -> one of four ground truths found.
        assert_eq!(res.recall[0], 0.25);
        // maxDets = 10 sees all six -> three of four.
        assert_eq!(res.recall[1], 0.75);
    }

    #[test]
    fn a_crowd_region_absorbs_more_than_one_detection() {
        // The rule crowd regions exist for. A crowd ground truth stays
        // available after it has been claimed, so every detection landing in
        // it is ignored rather than counted as a false positive.
        let gt = boxes(
            &[1, 2],
            &[0.0, 0.0],
            &[UNIT, [50.0, 0.0, 50.0, 50.0]],
            &[0, 0],
            &[false, true],
        );
        let dt = boxes(
            &[11, 12, 13],
            &[0.9, 0.8, 0.7],
            &[
                UNIT,
                [60.0, 10.0, 10.0, 10.0], // inside the crowd
                [80.0, 30.0, 10.0, 10.0], // also inside the crowd
            ],
            &[0, 0, 0],
            &[false, false, false],
        );
        let (res, imgs) = Evaluator::new(params(), gt, dt).run(true);

        let e = imgs.iter().flatten().next().unwrap();
        assert_eq!(
            e.dt_matches,
            [1, 2, 2],
            "the crowd must still be matchable after the first claim"
        );
        assert_eq!(e.dt_ignore, [false, true, true]);
        assert_eq!(res.recall[0], 1.0);
    }

    #[test]
    fn a_real_match_is_not_given_up_for_a_better_ignored_one() {
        // Ground truths are ignore-sorted, so once a detection holds a real
        // match the scan stops at the first ignored entry. Without that break
        // the higher-IoU crowd below would steal the match and the detection
        // would be ignored instead of counted.
        let gt = boxes(
            &[1, 2],
            &[0.0, 0.0],
            &[
                [3.0, 0.0, 10.0, 10.0], // real, IoU 70/130 = 0.538
                UNIT,                   // crowd, IoU 1.0
            ],
            &[0, 0],
            &[false, true],
        );
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let (res, imgs) = Evaluator::new(params(), gt, dt).run(true);

        let e = imgs.iter().flatten().next().unwrap();
        assert_eq!(
            e.dt_matches,
            [1],
            "matched the real ground truth, not the crowd"
        );
        assert_eq!(e.dt_ignore, [false]);
        assert_eq!(res.recall[0], 1.0);
    }

    #[test]
    fn a_threshold_of_one_still_matches_a_near_perfect_overlap() {
        // pycocotools clamps the match floor to 1 - 1e-10 so that a threshold
        // of exactly 1.0 is reachable at all. Nothing else in the suite uses
        // a 1.0 threshold, which is the only place the clamp is observable.
        let gt = boxes(
            &[1],
            &[0.0],
            &[[0.0, 0.0, 1.0, 1.000_000_000_01]],
            &[0],
            &[false],
        );
        let dt = boxes(&[11], &[0.9], &[[0.0, 0.0, 1.0, 1.0]], &[0], &[false]);
        let mut p = params();
        p.iou_thrs = vec![1.0];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        assert_eq!(res.recall[0], 1.0, "the 1 - 1e-10 clamp was dropped");
    }

    /// Keypoint instances with `k` triplets each; `gt` needs boxes for the
    /// OKS fall-back and the CrowdPose area substitute.
    fn keypoints(ids: &[i64], scores: &[f64], kps: &[Vec<f64>], k: usize) -> Instances {
        let n = ids.len();
        Instances {
            ids: ids.to_vec(),
            scores: scores.to_vec(),
            areas: vec![100.0; n],
            iscrowd: vec![false; n],
            ignore: vec![false; n],
            lvis_mark: vec![false; n],
            bboxes: vec![[0.0, 0.0, 10.0, 10.0]; n],
            img_slot: vec![0; n],
            cat_slot: vec![0; n],
            geom: GeomStore::Keypoints {
                data: kps
                    .iter()
                    .flat_map(|p| p.chunks_exact(3).flat_map(|p| [p[0], p[1]]))
                    .collect(),
                visible: kps
                    .iter()
                    .flat_map(|p| p.chunks_exact(3).map(|p| p[2] > 0.0))
                    .collect(),
                offsets: Vec::new(),
                k,
            },
        }
    }

    #[test]
    fn oks_is_the_mean_of_the_per_keypoint_terms() {
        // Two visible keypoints, each one unit away, sigma 0.05, area 100:
        //   vars = (0.05 * 2)^2 = 0.01
        //   e    = 1 / 0.01 / 100 / 2 = 0.5
        //   OKS  = (exp(-0.5) + exp(-0.5)) / 2 = exp(-0.5)
        // Every step is exact in binary floating point, so this is an
        // equality, not an approximation. Two keypoints rather than one so
        // that dropping the division by the count is visible.
        let gt = keypoints(&[1], &[0.0], &[vec![0.0, 0.0, 2.0, 0.0, 0.0, 2.0]], 2);
        let dt = keypoints(&[11], &[0.9], &[vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0]], 2);
        let mut p = params();
        p.iou_type = IouType::Keypoints;
        p.kpt_sigmas = vec![0.05, 0.05];
        p.iou_thrs = vec![0.5];

        let ev = Evaluator::new(p, gt, dt);
        let (dets, _) = ev.per_instance(0, 0, 10);
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].iou, (-0.5f64).exp());
    }

    #[test]
    fn oks_of_identical_keypoints_is_exactly_one() {
        let kp = vec![3.0, 4.0, 2.0, 7.0, 1.0, 2.0];
        let gt = keypoints(&[1], &[0.0], std::slice::from_ref(&kp), 2);
        let dt = keypoints(&[11], &[0.9], &[kp], 2);
        let mut p = params();
        p.iou_type = IouType::Keypoints;
        p.kpt_sigmas = vec![0.05, 0.07];
        let ev = Evaluator::new(p, gt, dt);
        let (dets, _) = ev.per_instance(0, 0, 10);
        assert_eq!(dets[0].iou, 1.0);
    }

    #[test]
    fn result_is_independent_of_how_the_work_was_split() {
        // Runs are parallel over categories and over images inside them; the
        // output must not depend on how rayon happened to chunk it.
        let gt = boxes(
            &[1, 2, 3],
            &[0.0; 3],
            &[UNIT, [20.0, 20.0, 10.0, 10.0], [40.0, 40.0, 30.0, 30.0]],
            &[0, 0, 0],
            &[false; 3],
        );
        let dt = boxes(
            &[11, 12, 13, 14],
            &[0.9, 0.8, 0.8, 0.1],
            &[
                UNIT,
                [21.0, 21.0, 10.0, 10.0],
                [41.0, 41.0, 30.0, 30.0],
                [80.0, 80.0, 5.0, 5.0],
            ],
            &[0; 4],
            &[false; 4],
        );
        let ev = Evaluator::new(params(), gt, dt);
        let (a, _) = ev.run(false);
        let (b, _) = ev.run(false);
        assert_eq!(a.precision, b.precision);
        assert_eq!(a.recall, b.recall);
        assert_eq!(a.scores, b.scores);
    }

    #[test]
    fn output_arrays_have_the_documented_shape() {
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let mut p = params();
        p.iou_thrs = vec![0.5, 0.75];
        p.area_rng = vec![[0.0, 1e10], [0.0, 50.0]];
        p.max_dets = vec![1, 10];
        let (res, _) = Evaluator::new(p, gt, dt).run(false);

        let [t, r, k, a, m] = res.counts;
        assert_eq!([t, r, k, a, m], [2, 3, 1, 2, 2]);
        assert_eq!(res.precision.len(), t * r * k * a * m);
        assert_eq!(res.scores.len(), t * r * k * a * m);
        assert_eq!(res.recall.len(), t * k * a * m);
    }

    #[test]
    fn per_instance_reports_ignored_detections_separately() {
        // Everything diagnostic is built on this, and it is only trustworthy
        // if a crowd match is reported as ignored rather than as a hit.
        let gt = boxes(
            &[1, 2],
            &[0.0, 0.0],
            &[UNIT, [50.0, 0.0, 50.0, 50.0]],
            &[0, 0],
            &[false, true],
        );
        let dt = boxes(
            &[11, 12],
            &[0.9, 0.8],
            &[UNIT, [60.0, 10.0, 10.0, 10.0]],
            &[0, 0],
            &[false, false],
        );
        let ev = Evaluator::new(params(), gt, dt);
        let (dets, gts) = ev.per_instance(0, 0, 10);

        assert_eq!(dets.len(), 2);
        let tp: Vec<_> = dets.iter().filter(|d| d.gt_id >= 0 && !d.ignore).collect();
        assert_eq!(tp.len(), 1);
        assert_eq!(tp[0].dt_id, 11);
        assert_eq!(tp[0].gt_id, 1);
        assert_eq!(tp[0].iou, 1.0);

        let ignored: Vec<_> = dets.iter().filter(|d| d.ignore).collect();
        assert_eq!(ignored.len(), 1);
        assert_eq!(ignored[0].dt_id, 12);

        assert_eq!(gts.len(), 2);
        assert_eq!(gts.iter().filter(|g| g.ignore).count(), 1);
        assert_eq!(gts.iter().filter(|g| g.matched).count(), 2);
    }

    #[test]
    fn outcomes_agree_with_per_instance_at_every_threshold() {
        // Two categories, a crowd region, one detection outside the second
        // area range and a maxDets cut, so every outcome kind appears.
        // Category 2 has only ground truth (one crowd), category 3 only
        // detections (tied scores, one outside the second area range), so
        // the one-sided paths are compared with `per_instance` too.
        let mut gt = boxes(
            &[1, 2, 3, 4, 5],
            &[0.0; 5],
            &[
                UNIT,
                [50.0, 0.0, 50.0, 50.0],
                [0.0, 0.0, 4.0, 4.0],
                [0.0, 0.0, 9.0, 9.0],
                [5.0, 5.0, 3.0, 3.0],
            ],
            &[0, 0, 1, 2, 2],
            &[false, true, false, false, true],
        );
        gt.img_slot = vec![0, 0, 0, 0, 1];
        let mut dt = boxes(
            &[11, 12, 13, 14, 15, 16, 17, 18],
            &[0.9, 0.8, 0.7, 0.6, 0.6, 0.5, 0.5, 0.95],
            &[
                [0.0, 0.0, 10.0, 8.0],
                [60.0, 10.0, 10.0, 10.0],
                [200.0, 0.0, 9.0, 9.0],
                [0.0, 0.0, 4.0, 3.0],
                [0.0, 0.0, 4.0, 4.0],
                [0.0, 0.0, 20.0, 20.0],
                [0.0, 0.0, 2.0, 2.0],
                [1.0, 1.0, 5.0, 5.0],
            ],
            &[0, 0, 0, 1, 1, 3, 3, 3],
            &[false; 8],
        );
        dt.img_slot = vec![0, 0, 0, 0, 0, 0, 0, 1];
        let mut p = params();
        p.img_ids = vec![100, 101];
        p.cat_ids = vec![7, 8, 9, 10];
        p.iou_thrs = vec![0.5, 0.75, 0.95];
        p.area_rng = vec![[0.0, 1e10], [0.0, 90.0]];
        let ev = Evaluator::new(p, gt, dt);
        for a in 0..2 {
            for max_det in [1, 2, 10] {
                let out = ev.outcomes(a, max_det);
                assert_eq!(
                    out.npig,
                    if a == 0 {
                        vec![1, 1, 1, 0]
                    } else {
                        vec![0, 1, 1, 0]
                    }
                );
                for t in 0..3 {
                    let (dets, _) = ev.per_instance(t, a, max_det);
                    assert_eq!(dets.len(), out.score.len());
                    for (n, d) in dets.iter().enumerate() {
                        assert_eq!(d.cat_id, [7, 8, 9, 10][out.cat_slot[n] as usize]);
                        assert_eq!(d.img_id, out.img_id[n]);
                        assert_eq!(d.score.to_bits(), out.score[n].to_bits());
                        let expected = if d.ignore {
                            IGNORED
                        } else if d.gt_id >= 0 {
                            TRUE_POSITIVE
                        } else {
                            FALSE_POSITIVE
                        };
                        assert_eq!(
                            out.outcome[n * 3 + t],
                            expected,
                            "a={a} m={max_det} t={t} n={n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn timings_are_recorded() {
        let gt = boxes(&[1], &[0.0], &[UNIT], &[0], &[false]);
        let dt = boxes(&[11], &[0.9], &[UNIT], &[0], &[false]);
        let ev = Evaluator::new(params(), gt, dt);
        let _ = ev.run(false);
        let [_group, iou, matching, accumulate] = ev.timings().as_secs();
        assert!(iou >= 0.0 && matching >= 0.0 && accumulate >= 0.0);
    }

    #[test]
    fn outcomes_do_not_depend_on_the_thread_layout() {
        // Large enough for many units of one category and many categories.
        let mut seed = 5u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let (g_n, d_n, imgs) = (3000usize, 9000usize, 400u64);
        let rect = |next: &mut dyn FnMut(u64) -> u64| -> [f64; 4] {
            [
                next(60) as f64,
                next(60) as f64,
                2.0 + next(30) as f64,
                2.0 + next(30) as f64,
            ]
        };
        let g_rects: Vec<_> = (0..g_n).map(|_| rect(&mut next)).collect();
        let d_rects: Vec<_> = (0..d_n).map(|_| rect(&mut next)).collect();
        let g_cat: Vec<u32> = (0..g_n).map(|_| next(5) as u32).collect();
        let d_cat: Vec<u32> = (0..d_n).map(|_| next(5) as u32).collect();
        let crowd: Vec<bool> = (0..g_n).map(|_| next(9) == 0).collect();
        let scores: Vec<f64> = (0..d_n).map(|_| next(50) as f64 / 50.0).collect();
        let mut gt = boxes(
            &(1..=g_n as i64).collect::<Vec<_>>(),
            &vec![0.0; g_n],
            &g_rects,
            &g_cat,
            &crowd,
        );
        gt.img_slot = (0..g_n).map(|_| next(imgs) as u32).collect();
        let mut dt = boxes(
            &(1..=d_n as i64).collect::<Vec<_>>(),
            &scores,
            &d_rects,
            &d_cat,
            &vec![false; d_n],
        );
        dt.img_slot = (0..d_n).map(|_| next(imgs) as u32).collect();
        let mut p = params();
        p.img_ids = (0..imgs as i64).collect();
        p.cat_ids = vec![1, 2, 3, 4, 5];
        p.iou_thrs = vec![0.5, 0.75];
        p.area_rng = vec![[0.0, 1e10], [0.0, 400.0]];
        p.max_dets = vec![100];
        let ev = Evaluator::new(p, gt, dt);
        for a in 0..2 {
            let seq = ev.outcomes_on(a, 100, true);
            let par = ev.outcomes_on(a, 100, false);
            assert_eq!(seq.cat_slot, par.cat_slot);
            assert_eq!(seq.img_id, par.img_id);
            assert_eq!(seq.outcome, par.outcome);
            assert_eq!(seq.npig, par.npig);
            assert!(seq
                .score
                .iter()
                .zip(&par.score)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn several_thresholds_match_like_one_threshold_each() {
        // With several thresholds the matcher scans only candidate ground
        // truths; one threshold scans them all. Matching at each threshold is
        // independent, so the two must agree on every output bit. Crowds,
        // area-range ignores, tied scores, touching boxes and NaN boxes.
        struct Rng(u64);
        impl Rng {
            fn next(&mut self, m: u64) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (self.0 >> 33) % m
            }
            fn rect(&mut self, nan: bool) -> [f64; 4] {
                if nan && self.next(30) == 0 {
                    return [f64::NAN, 1.0, 5.0, 5.0];
                }
                [
                    self.next(40) as f64,
                    self.next(40) as f64,
                    1.0 + self.next(20) as f64,
                    1.0 + self.next(20) as f64,
                ]
            }
        }
        let mut rng = Rng(11);
        for round in 0..30 {
            let (g_n, d_n) = (3 + rng.next(12) as usize, 5 + rng.next(40) as usize);
            let g_rects: Vec<_> = (0..g_n).map(|_| rng.rect(round % 3 == 0)).collect();
            let d_rects: Vec<_> = (0..d_n).map(|_| rng.rect(round % 3 == 0)).collect();
            let crowd: Vec<bool> = (0..g_n).map(|_| rng.next(6) == 0).collect();
            let g_cat: Vec<u32> = (0..g_n).map(|_| rng.next(2) as u32).collect();
            let g_img: Vec<u32> = (0..g_n).map(|_| rng.next(2) as u32).collect();
            let scores: Vec<f64> = (0..d_n).map(|_| rng.next(8) as f64 / 8.0).collect();
            let d_cat: Vec<u32> = (0..d_n).map(|_| rng.next(2) as u32).collect();
            let d_img: Vec<u32> = (0..d_n).map(|_| rng.next(2) as u32).collect();
            let make = || {
                let g_ids: Vec<i64> = (1..=g_n as i64).collect();
                let d_ids: Vec<i64> = (1..=d_n as i64).collect();
                let mut gt = boxes(&g_ids, &vec![0.0; g_n], &g_rects, &g_cat, &crowd);
                gt.img_slot = g_img.clone();
                let mut dt = boxes(&d_ids, &scores, &d_rects, &d_cat, &vec![false; d_n]);
                dt.img_slot = d_img.clone();
                (gt, dt)
            };
            let mut p = params();
            p.img_ids = vec![100, 101];
            p.cat_ids = vec![7, 8];
            p.area_rng = vec![[0.0, 1e10], [0.0, 64.0]];
            p.max_dets = vec![3, 100];
            let thrs = [0.05, 0.3, 0.5, 0.75, 1.0];
            let several = {
                let mut q = p.clone();
                q.iou_thrs = thrs.to_vec();
                let (gt, dt) = make();
                Evaluator::new(q, gt, dt).run(false).0
            };
            let [t_n, r_n, k_n, a_n, m_n] = several.counts;
            for (t, &thr) in thrs.iter().enumerate() {
                let mut q = p.clone();
                q.iou_thrs = vec![thr];
                let (gt, dt) = make();
                let one = Evaluator::new(q, gt, dt).run(false).0;
                let rest = r_n * k_n * a_n * m_n;
                assert_eq!(t_n, thrs.len());
                let same =
                    |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(
                    same(&several.precision[t * rest..(t + 1) * rest], &one.precision),
                    "round {round} t {t}"
                );
                assert!(
                    same(&several.scores[t * rest..(t + 1) * rest], &one.scores),
                    "round {round} t {t}"
                );
                let rest = k_n * a_n * m_n;
                assert!(
                    same(&several.recall[t * rest..(t + 1) * rest], &one.recall),
                    "round {round} t {t}"
                );
            }
        }
    }

    #[test]
    fn sort_by_score_gives_the_comparison_sort_permutation() {
        let scores = [
            0.5,
            f64::NAN,
            0.9,
            0.5,
            -0.0,
            0.0,
            0.9,
            f64::NAN,
            f64::INFINITY,
            -1.0,
        ];
        let mut keys = Vec::new();
        for start in 0..scores.len() {
            // Rotations, and the already-sorted fast path.
            let idx: Vec<u32> = (0..scores.len() as u32)
                .map(|i| (i + start as u32) % 10)
                .collect();
            let mut expected = idx.clone();
            expected.sort_by(|&a, &b| cmp_desc_score(scores[a as usize], scores[b as usize]));
            for cap in 0..=scores.len() {
                assert_eq!(
                    &*sort_by_score(&scores, &idx, cap, &mut keys),
                    &expected[..cap]
                );
                assert_eq!(
                    &*sort_by_score(&scores, &expected, cap, &mut keys),
                    &expected[..cap]
                );
            }
        }
    }

    #[test]
    fn descending_score_order_puts_nan_last() {
        // numpy's argsort sends NaN to the end; a score column with a NaN in
        // it should not reorder the finite entries around it.
        let mut v = [0.5, f64::NAN, 0.9, 0.1];
        v.sort_by(|&a, &b| cmp_desc_score(a, b));
        assert_eq!(v[0], 0.9);
        assert_eq!(v[1], 0.5);
        assert_eq!(v[2], 0.1);
        assert!(v[3].is_nan());
    }

    #[test]
    fn negative_zero_ties_with_zero() {
        // pycocotools sorts the negated scores, where -0.0 and 0.0 compare
        // equal; a total order over bit patterns would separate them and
        // change tie-breaking.
        assert_eq!(cmp_desc_score(0.0, -0.0), Ordering::Equal);
        assert_eq!(cmp_desc_score(-0.0, 0.0), Ordering::Equal);
    }

    /// Build `EvalParams` and `Instances` for synthetic multi-image tests.
    fn synthetic_params(n_img: usize, n_cat: usize) -> EvalParams {
        EvalParams {
            img_ids: (1..=n_img as i64).collect(),
            cat_ids: (1..=n_cat as i64).collect(),
            iou_thrs: vec![0.5],
            rec_thrs: (0..=100).map(|i| i as f64 / 100.0).collect(),
            max_dets: vec![1, 10, 100],
            area_rng: vec![[0.0, 1e10]],
            use_cats: true,
            iou_type: IouType::Bbox,
            kpt_sigmas: Vec::new(),
            use_area: true,
        }
    }

    fn make_gt(rows: &[(u32, u32, [f64; 4], f64, bool)]) -> Instances {
        let n = rows.len();
        Instances {
            ids: (1..=n as i64).collect(),
            scores: vec![0.0; n],
            areas: rows.iter().map(|r| r.3).collect(),
            iscrowd: rows.iter().map(|r| r.4).collect(),
            ignore: rows.iter().map(|r| r.4).collect(),
            lvis_mark: Vec::new(),
            bboxes: Vec::new(),
            img_slot: rows.iter().map(|r| r.0).collect(),
            cat_slot: rows.iter().map(|r| r.1).collect(),
            geom: GeomStore::Bboxes(rows.iter().map(|r| r.2).collect()),
        }
    }

    fn make_dt(rows: &[(u32, u32, [f64; 4], f64)]) -> Instances {
        let n = rows.len();
        Instances {
            ids: (1..=n as i64).collect(),
            scores: rows.iter().map(|r| r.3).collect(),
            areas: rows.iter().map(|r| r.2[2] * r.2[3]).collect(),
            iscrowd: Vec::new(),
            ignore: Vec::new(),
            lvis_mark: Vec::new(),
            bboxes: Vec::new(),
            img_slot: rows.iter().map(|r| r.0).collect(),
            cat_slot: rows.iter().map(|r| r.1).collect(),
            geom: GeomStore::Bboxes(rows.iter().map(|r| r.2).collect()),
        }
    }

    /// Textbook pycocotools-style accumulation over an explicit per-(m, t)
    /// dense TP/FP stream, used as the reference for [`Evaluator::accumulate_area`].
    fn accumulate_reference(ev: &Evaluator) -> EvalResult {
        let p = &ev.params;
        let t_n = p.iou_thrs.len();
        let r_n = p.rec_thrs.len();
        let k_n = ev.n_groups;
        let a_n = p.area_rng.len();
        let m_n = p.max_dets.len();
        let mut precision = vec![-1.0; t_n * r_n * k_n * a_n * m_n];
        let mut recall = vec![-1.0; t_n * k_n * a_n * m_n];
        let mut scores = vec![-1.0; t_n * r_n * k_n * a_n * m_n];
        let max_det_all = p.max_dets.last().copied().unwrap_or(0);

        for k in 0..k_n {
            let mut work = Vec::new();
            let mut keys = Vec::new();
            for (img_slot, gr, dr) in RunJoin::new(ev.gt_groups.group(k), ev.dt_groups.group(k)) {
                let mut cell = CatImage::empty();
                ev.fill_cell(img_slot, gr, dr, max_det_all, &mut cell, &mut keys);
                work.push(cell);
            }
            for a in 0..a_n {
                let mut matches = Vec::with_capacity(work.len());
                let mut npig = 0usize;
                for ci in &work {
                    let mut mm = ImgMatch::default();
                    let mut scratch = MatchScratch::default();
                    ev.evaluate_img_into(ci, a, &mut mm, &mut scratch, false);
                    npig += mm.n_non_ignore as usize;
                    matches.push(mm);
                }
                if npig == 0 {
                    continue;
                }
                for (m, &max_det) in p.max_dets.iter().enumerate() {
                    let mut dets: Vec<(f64, usize, usize)> = Vec::new();
                    for (img_i, ci) in work.iter().enumerate() {
                        for (d, &src) in ci.dt_idx.iter().take(max_det).enumerate() {
                            dets.push((ev.dt.scores[src as usize], img_i, d));
                        }
                    }
                    dets.sort_by(|a, b| cmp_desc_score(a.0, b.0));
                    for t in 0..t_n {
                        let nd = dets.len();
                        let mut tp_cum = Vec::with_capacity(nd);
                        let mut fp_cum = Vec::with_capacity(nd);
                        let (mut tp, mut fp) = (0.0f64, 0.0f64);
                        for &(_, img_i, d) in &dets {
                            match matches[img_i].outcome_at(d, t) {
                                TRUE_POSITIVE => tp += 1.0,
                                FALSE_POSITIVE => fp += 1.0,
                                _ => {}
                            }
                            tp_cum.push(tp);
                            fp_cum.push(fp);
                        }
                        let rc: Vec<f64> = tp_cum.iter().map(|&v| v / npig as f64).collect();
                        let mut pr: Vec<f64> = tp_cum
                            .iter()
                            .zip(&fp_cum)
                            .map(|(&tv, &fv)| tv / (fv + tv + EPS))
                            .collect();
                        for i in (1..nd).rev() {
                            if pr[i] > pr[i - 1] {
                                pr[i - 1] = pr[i];
                            }
                        }
                        recall[((t * k_n + k) * a_n + a) * m_n + m] =
                            if nd > 0 { rc[nd - 1] } else { 0.0 };
                        for (ri, &rthr) in p.rec_thrs.iter().enumerate() {
                            let idx = rc.partition_point(|&r| r < rthr);
                            let slot = (((t * r_n + ri) * k_n + k) * a_n + a) * m_n + m;
                            if idx < nd {
                                precision[slot] = pr[idx];
                                scores[slot] = dets[idx].0;
                            } else {
                                precision[slot] = 0.0;
                                scores[slot] = 0.0;
                            }
                        }
                    }
                }
            }
        }
        EvalResult {
            counts: [t_n, r_n, k_n, a_n, m_n],
            precision,
            recall,
            scores,
            category_slots: None,
        }
    }

    #[test]
    fn accumulate_area_matches_reference_across_max_dets_and_thresholds() {
        let mut seed = 4242u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let mut gts = Vec::new();
        let mut dts = Vec::new();
        for img in 0..8u32 {
            for cat in 0..3u32 {
                let n_gt = 2 + next(5) as usize;
                for _ in 0..n_gt {
                    let x = next(80) as f64;
                    let y = next(80) as f64;
                    let w = 10.0 + next(20) as f64;
                    let h = 10.0 + next(20) as f64;
                    gts.push((img, cat, [x, y, w, h], w * h, next(6) == 0));
                }
                let n_dt = 10 + next(18) as usize;
                for _ in 0..n_dt {
                    let x = next(80) as f64;
                    let y = next(80) as f64;
                    let w = 10.0 + next(20) as f64;
                    let h = 10.0 + next(20) as f64;
                    let sc = (next(15) as f64) / 15.0;
                    dts.push((img, cat, [x, y, w, h], sc));
                }
            }
        }
        for max_dets in [vec![0, 1, 1, 100], vec![100, 10], vec![1, 10, 100]] {
            for iou_thrs in [
                vec![],
                vec![0.5],
                (0..10).map(|i| 0.5 + 0.05 * i as f64).collect::<Vec<_>>(),
            ] {
                let mut params = synthetic_params(8, 3);
                params.max_dets = max_dets.clone();
                params.iou_thrs = iou_thrs.clone();
                params.area_rng = vec![[0.0, 1e10], [0.0, 300.0], [300.0, 1e10]];
                let ev = Evaluator::new(params, make_gt(&gts), make_dt(&dts));
                let (actual, _) = ev.run(false);
                let expected = accumulate_reference(&ev);
                assert_eq!(actual.counts, expected.counts);
                let same = |a: &[f64], b: &[f64]| {
                    a.len() == b.len()
                        && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
                };
                assert!(
                    same(&actual.precision, &expected.precision),
                    "precision max_dets={max_dets:?} t_n={}",
                    iou_thrs.len()
                );
                assert!(
                    same(&actual.recall, &expected.recall),
                    "recall max_dets={max_dets:?} t_n={}",
                    iou_thrs.len()
                );
                assert!(
                    same(&actual.scores, &expected.scores),
                    "scores max_dets={max_dets:?} t_n={}",
                    iou_thrs.len()
                );
            }
        }
    }

    #[test]
    fn many_ground_truths_exercise_non_bitmask_matcher_paths() {
        // > 64 ground truths in a single image forces the Vec<bool> matcher
        // branches for both t_n == 1 and t_n > 1. Verify bit-identical
        // precision, recall, scores, dt_matches, and dt_ignore against
        // single-threshold runs.
        let mut seed = 9001u64;
        let mut next = |m: u64| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let mut gts = Vec::new();
        let mut dts = Vec::new();
        for g in 0..150usize {
            let x = (g % 15) as f64 * 12.0;
            let y = (g / 15) as f64 * 12.0;
            let crowd = g % 11 == 0;
            // Mix areas so some GTs are ignored by area range.
            let s = if g % 7 == 0 { 4.0 } else { 10.0 };
            gts.push((0u32, 0u32, [x, y, s, s], s * s, crowd));
        }
        for d in 0..180usize {
            let g = d % 150;
            let x = (g % 15) as f64 * 12.0 + (next(5) as f64) * 0.5;
            let y = (g / 15) as f64 * 12.0 + (next(5) as f64) * 0.5;
            let s = 9.0 + (next(3) as f64);
            let score = (180 - d / 2) as f64 / 180.0;
            dts.push((0u32, 0u32, [x, y, s, s], score));
        }
        let thrs: Vec<f64> = (0..10).map(|i| 0.5 + 0.05 * i as f64).collect();
        let mut p_all = synthetic_params(1, 1);
        p_all.iou_thrs = thrs.clone();
        p_all.max_dets = vec![200];
        p_all.area_rng = vec![[50.0, 1e6]];
        let (res_all, imgs_all) =
            Evaluator::new(p_all, make_gt(&gts), make_dt(&dts)).run(true);
        let ei_all = imgs_all[0].as_ref().unwrap().clone();
        let d_n = ei_all.dt_ids.len();

        for (t, &thr) in thrs.iter().enumerate() {
            let mut p_one = synthetic_params(1, 1);
            p_one.iou_thrs = vec![thr];
            p_one.max_dets = vec![200];
            p_one.area_rng = vec![[50.0, 1e6]];
            let (res_one, imgs_one) =
                Evaluator::new(p_one, make_gt(&gts), make_dt(&dts)).run(true);
            let ei_one = imgs_one[0].as_ref().unwrap().clone();
            assert_eq!(ei_all.dt_matches[t * d_n..(t + 1) * d_n], ei_one.dt_matches[..]);
            assert_eq!(ei_all.dt_ignore[t * d_n..(t + 1) * d_n], ei_one.dt_ignore[..]);
            let r_n = res_one.counts[1];
            assert_eq!(
                res_all.precision[t * r_n..(t + 1) * r_n],
                res_one.precision[..]
            );
            assert_eq!(res_all.scores[t * r_n..(t + 1) * r_n], res_one.scores[..]);
            assert_eq!(res_all.recall[t], res_one.recall[0]);
        }
    }

    #[test]
    fn lazy_boundaries_match_eager_boundaries_bit_for_bit() {
        let (h, w) = (64u32, 64u32);
        let dilation = 0.05;
        let gt_boxes = [
            [4.0, 4.0, 30.0, 30.0],
            [20.0, 20.0, 32.0, 28.0],
            [2.0, 40.0, 14.0, 14.0],
        ];
        let dt_boxes = [
            [5.0, 4.0, 29.0, 30.0],
            [21.0, 22.0, 30.0, 26.0],
            [40.0, 2.0, 12.0, 12.0],
            [3.0, 41.0, 12.0, 12.0],
        ];
        let gt_masks: Vec<Rle> = gt_boxes.iter().map(|b| rle::rle_fr_bbox(b, h, w)).collect();
        let dt_masks: Vec<Rle> = dt_boxes.iter().map(|b| rle::rle_fr_bbox(b, h, w)).collect();
        let gt_bounds: Vec<Rle> = gt_masks
            .iter()
            .map(|r| rle::rle_to_boundary(r, dilation))
            .collect();
        let dt_bounds: Vec<Rle> = dt_masks
            .iter()
            .map(|r| rle::rle_to_boundary(r, dilation))
            .collect();

        let make_inst = |ids: &[i64], scores: &[f64], masks: &[Rle], crowd: &[bool], geom: GeomStore| Instances {
            ids: ids.to_vec(),
            scores: scores.to_vec(),
            areas: masks.iter().map(|r| r.area() as f64).collect(),
            iscrowd: crowd.to_vec(),
            ignore: crowd.to_vec(),
            lvis_mark: Vec::new(),
            bboxes: Vec::new(),
            img_slot: vec![0; ids.len()],
            cat_slot: vec![0; ids.len()],
            geom,
        };
        let encode_store = |masks: &[Rle]| -> GeomStore {
            let mut raw = Vec::new();
            let mut refs = Vec::new();
            for r in masks {
                let start = raw.len();
                let s = r.to_string();
                raw.extend_from_slice(&s);
                refs.push(MaskRef::Encoded {
                    start,
                    len: s.len() as u32,
                    h: r.h,
                    w: r.w,
                    escaped: false,
                });
            }
            GeomStore::LazyBoundaries {
                masks: Box::new(GeomStore::EncodedMasks {
                    raw: Arc::new(raw),
                    masks: refs,
                }),
                dilation_ratio: dilation,
            }
        };

        for thrs in [vec![0.5, 0.75, 0.95], vec![0.0, 0.5], vec![-0.5, 0.5]] {
            let mut p = params();
            p.iou_type = IouType::Boundary;
            p.iou_thrs = thrs.clone();

            let eager = Evaluator::new(
                p.clone(),
                make_inst(
                    &[1, 2, 3],
                    &[0.0; 3],
                    &gt_masks,
                    &[false, true, false],
                    GeomStore::Boundaries {
                        masks: gt_masks.clone(),
                        boundaries: gt_bounds.clone(),
                    },
                ),
                make_inst(
                    &[11, 12, 13, 14],
                    &[0.95, 0.85, 0.75, 0.65],
                    &dt_masks,
                    &[false; 4],
                    GeomStore::Boundaries {
                        masks: dt_masks.clone(),
                        boundaries: dt_bounds.clone(),
                    },
                ),
            );
            let lazy_masks = Evaluator::new(
                p.clone(),
                make_inst(
                    &[1, 2, 3],
                    &[0.0; 3],
                    &gt_masks,
                    &[false, true, false],
                    GeomStore::LazyBoundaries {
                        masks: Box::new(GeomStore::Masks(gt_masks.clone())),
                        dilation_ratio: dilation,
                    },
                ),
                make_inst(
                    &[11, 12, 13, 14],
                    &[0.95, 0.85, 0.75, 0.65],
                    &dt_masks,
                    &[false; 4],
                    GeomStore::LazyBoundaries {
                        masks: Box::new(GeomStore::Masks(dt_masks.clone())),
                        dilation_ratio: dilation,
                    },
                ),
            );
            let lazy_encoded = Evaluator::new(
                p,
                make_inst(
                    &[1, 2, 3],
                    &[0.0; 3],
                    &gt_masks,
                    &[false, true, false],
                    encode_store(&gt_masks),
                ),
                make_inst(
                    &[11, 12, 13, 14],
                    &[0.95, 0.85, 0.75, 0.65],
                    &dt_masks,
                    &[false; 4],
                    encode_store(&dt_masks),
                ),
            );

            let (er, _) = eager.run(false);
            for (name, ev) in [("lazy_masks", &lazy_masks), ("lazy_encoded", &lazy_encoded)] {
                let (lr, _) = ev.run(false);
                assert_eq!(lr.precision, er.precision, "{name} thrs={thrs:?}");
                assert_eq!(lr.recall, er.recall, "{name} thrs={thrs:?}");
                assert_eq!(lr.scores, er.scores, "{name} thrs={thrs:?}");
                let (ed, eg) = eager.per_instance(0, 0, 10);
                let (ld, lg) = ev.per_instance(0, 0, 10);
                assert_eq!(ld.len(), ed.len());
                for (a, b) in ld.iter().zip(&ed) {
                    assert_eq!(a.gt_id, b.gt_id);
                    assert_eq!(a.iou.to_bits(), b.iou.to_bits());
                    assert_eq!(a.ignore, b.ignore);
                }
                assert_eq!(lg.len(), eg.len());
                for (a, b) in lg.iter().zip(&eg) {
                    assert_eq!(a.matched, b.matched);
                    assert_eq!(a.ignore, b.ignore);
                }
            }
        }
    }

    #[test]
    fn score_ordered_fast_path_matches_eval_imgs_path_across_modes() {
        // Exercises `m_n = 1, 3, 5` (Packed and Wide), sparse curves with
        // all-ignored categories, LVIS non-exhaustive marks, and NaN areas.
        let mut seed = 2026_0120u64;
        let mut next = |m: u64| -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        let mut gts = Vec::new();
        let mut dts = Vec::new();
        for img in 0..12u32 {
            // Category 0: normal + crowd; Category 1: all ignored (crowd);
            // Category 2: empty; Category 3: normal only in large area.
            gts.push((img, 0, [10.0, 10.0, 20.0, 20.0], 400.0, img % 4 == 0));
            gts.push((img, 1, [10.0, 10.0, 20.0, 20.0], 400.0, true));
            gts.push((img, 3, [0.0, 0.0, 120.0, 120.0], 14_400.0, false));
            for cat in 0..6u32 {
                for _ in 0..4 {
                    let x = next(30) as f64;
                    let y = next(30) as f64;
                    let s = if cat == 3 { 115.0 } else { 18.0 + next(8) as f64 };
                    let score = (next(100) as f64) / 100.0;
                    dts.push((img, cat, [x, y, s, s], score));
                }
            }
        }
        // Add a cell whose highest-scoring detection produces NaN IoU followed
        // by a finite zero-IoU detection, ensuring `max_iou` keeps NaN sticky.
        gts.push((12, 4, [10.0, 10.0, 20.0, 20.0], 400.0, false));
        dts.push((12, 4, [10.0, 10.0, f64::NAN, 20.0], 0.9));
        dts.push((12, 4, [100.0, 100.0, 10.0, 10.0], 0.8));

        for max_dets in [
            vec![10],
            vec![1, 10, 100],
            vec![100, 1, 10],
            vec![1, 2, 5, 10, 20],
        ] {
            let mut p = synthetic_params(13, 8);
            p.max_dets = max_dets.clone();
            p.iou_thrs = vec![0.5, 0.75, 0.95];
            p.area_rng = vec![[0.0, 1e10], [0.0, 1024.0], [1024.0, 1e10]];
            let mut ev = Evaluator::new(p, make_gt(&gts), make_dt(&dts));
            ev.configure_lvis(
                ev.gt.ignore.clone(),
                vec![(0, 0), (3, 3), (5, 0)],
                true,
            )
            .unwrap();
            let (with_imgs, _) = ev.run(true);
            let (fast_dense, _) = ev.run(false);
            let (fast_sparse, _) = ev.run_with_sparse_curves(false, true);
            assert_eq!(fast_dense.precision, with_imgs.precision, "dense max_dets={max_dets:?}");
            assert_eq!(fast_dense.recall, with_imgs.recall, "dense max_dets={max_dets:?}");
            assert_eq!(fast_dense.scores, with_imgs.scores, "dense max_dets={max_dets:?}");
            // Verify every active sparse slot matches the dense slice bit-for-bit.
            let slots = fast_sparse.category_slots.as_ref().expect("sparse slots");
            let [t_n, r_n, k_full, a_n, m_n] = with_imgs.counts;
            let k_packed = slots.len();
            let am = a_n * m_n;
            for (packed_idx, &orig_k) in slots.iter().enumerate() {
                for t in 0..t_n {
                    let s_rec = (t * k_packed + packed_idx) * am;
                    let d_rec = (t * k_full + orig_k) * am;
                    assert_eq!(
                        fast_sparse.recall[s_rec..s_rec + am],
                        with_imgs.recall[d_rec..d_rec + am],
                        "sparse recall slot={orig_k} max_dets={max_dets:?}"
                    );
                    for r in 0..r_n {
                        let s_p = ((t * r_n + r) * k_packed + packed_idx) * am;
                        let d_p = ((t * r_n + r) * k_full + orig_k) * am;
                        assert_eq!(
                            fast_sparse.precision[s_p..s_p + am],
                            with_imgs.precision[d_p..d_p + am]
                        );
                        assert_eq!(
                            fast_sparse.scores[s_p..s_p + am],
                            with_imgs.scores[d_p..d_p + am]
                        );
                    }
                }
            }
        }
    }
}
