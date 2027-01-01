//! PyO3 bindings for `ufcoco-core`.
//!
//! Two responsibilities live here and nowhere else:
//!
//! * translating Python annotation dicts into the crate's struct-of-arrays
//!   form, once, up front — after which no Python object is touched again and
//!   the GIL can be released for the whole evaluation;
//! * reproducing the `pycocotools.mask` surface exactly (see `mask.rs`).
//!
//! Segmentation conversion is chunked: raw polygons/RLE strings are read from
//! Python a chunk at a time and rasterised in Rust, so peak memory is
//! "one chunk of raw geometry + the finished RLEs" rather than "every polygon
//! in the dataset + every RLE".

mod alloc;
mod batch;
mod compact;
mod json;
mod mask;
mod pose_numbers;
mod summary;

use numpy::ndarray::{Array1, Array2, ArrayD, IxDyn};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyList, PyString};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use ufcoco_core::eval::{
    EvalParams, Evaluator as CoreEvaluator, GeomStore, ImgEval, Instances, IouType,
};
use ufcoco_core::rle::{self, Rle};

/// How many annotations are read out of Python before their geometry is
/// rasterised. Big enough to amortise the GIL round-trip, small enough that
/// the raw polygon buffer stays bounded on million-annotation datasets.
const CHUNK: usize = 4096;

/// Multiply-rotate hasher for integer annotation IDs and slot pairs.
///
/// Image/category slot maps and group sets are probed at least once per
/// annotation. SipHash's collision resistance buys nothing for keys taken from
/// the caller's own annotation files and showed up as the largest hashing cost
/// when building compact instances. These maps are only probed, never
/// iterated, so no output order depends on the hash function.
#[derive(Default, Clone, Copy)]
pub(crate) struct IdHasher(u64);

impl IdHasher {
    #[inline]
    fn add(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for IdHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.add(u64::from(byte));
        }
    }
    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }
    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }
    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.add(value as u64);
    }
    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type IdBuild = std::hash::BuildHasherDefault<IdHasher>;
/// Integer-ID keyed map; see [`IdHasher`].
pub(crate) type IdMap<V> = HashMap<i64, V, IdBuild>;
/// `(image slot, category slot)` pairs; see [`IdHasher`].
pub(crate) type GroupSet = HashSet<(u32, u32), IdBuild>;

/// Fast integer-ID to slot lookup: uses a flat lookup table when IDs occupy a
/// compact range (such as COCO categories `1..=90`), falling back to [`IdMap`].
pub(crate) enum SlotMap {
    Dense { lo: i64, table: Vec<u32> },
    Sparse(IdMap<u32>),
}

impl SlotMap {
    pub(crate) fn from_ids(ids: &[i64]) -> Self {
        let len = ids.len();
        if len == 0 {
            return SlotMap::Dense {
                lo: 0,
                table: Vec::new(),
            };
        }
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for &id in ids {
            lo = lo.min(id);
            hi = hi.max(id);
        }
        let limit = (4 * len as i64 + 4096).min(1_000_000);
        if let Some(span) = hi.checked_sub(lo).filter(|&s| s < limit) {
            let mut table = vec![u32::MAX; span as usize + 1];
            for (i, &id) in ids.iter().enumerate() {
                table[(id - lo) as usize] = i as u32;
            }
            return SlotMap::Dense { lo, table };
        }
        let map: IdMap<u32> = ids
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();
        SlotMap::Sparse(map)
    }

    #[inline]
    pub(crate) fn get(&self, id: i64) -> Option<u32> {
        match self {
            SlotMap::Dense { lo, table } => {
                let off = id.wrapping_sub(*lo) as u64;
                if off < table.len() as u64 {
                    let v = table[off as usize];
                    if v != u32::MAX {
                        return Some(v);
                    }
                }
                None
            }
            SlotMap::Sparse(map) => map.get(&id).copied(),
        }
    }
}

#[cfg(feature = "alloc-stats")]
#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

/// Rust-side allocation counters; see `alloc.rs`.
///
/// `enabled` is false unless the extension was built with the `alloc-stats`
/// feature, in which case every other field is zero and should be ignored
/// rather than reported as "no allocations".
#[pyfunction]
fn alloc_stats(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("enabled", cfg!(feature = "alloc-stats"))?;
    let (live, peak, total, allocs, frees) = alloc::snapshot();
    d.set_item("live_bytes", live)?;
    d.set_item("peak_bytes", peak)?;
    d.set_item("total_allocated_bytes", total)?;
    d.set_item("allocations", allocs)?;
    d.set_item("frees", frees)?;
    Ok(d)
}

/// Drop the allocation high-water mark to the current live figure, so the
/// next phase can be measured on its own.
#[pyfunction]
fn reset_alloc_peak() {
    alloc::reset_peak();
}

fn iou_type_from_str(s: &str) -> PyResult<IouType> {
    match s {
        "segm" => Ok(IouType::Segm),
        "bbox" => Ok(IouType::Bbox),
        "keypoints" | "keypoints_crowd" => Ok(IouType::Keypoints),
        "boundary" => Ok(IouType::Boundary),
        other => Err(PyValueError::new_err(format!(
            "iouType must be one of segm, bbox, keypoints, boundary; got {other:?}"
        ))),
    }
}

/// Raw, not-yet-rasterised segmentation as it appears in the JSON.
enum RawSegm {
    /// No opposing annotation, or a detection beyond the largest maxDets.
    /// Scalar fields remain intact; compute_iou never reads this placeholder.
    Unused,
    /// One or more polygon rings, unioned into a single mask. Stored flat
    /// (`ends[i]` is the exclusive end of ring `i`) so a multi-ring polygon
    /// costs one allocation instead of one per ring.
    Poly { coords: Vec<f64>, ends: Vec<u32> },
    /// `counts` as a run list.
    Uncompressed(Vec<u32>),
    /// `counts` in the LEB128-ish string form.
    Compressed(Vec<u8>),
    /// No `segmentation` field: rasterise the bounding box instead.
    ///
    /// This is exactly what `loadRes` stores for a box-only detection
    /// (`[[x1, y1, x1, y2, x2, y2, x2, y1]]`), so deriving it here rather than
    /// materialising it in Python is invisible to the result and saves 376
    /// bytes per detection — 440 MB on Objects365.
    FromBbox([f64; 4]),
}

#[inline]
fn get_f64(d: &Bound<'_, PyDict>, key: &Bound<'_, PyString>) -> PyResult<Option<f64>> {
    Ok(match d.get_item(key)? {
        Some(v) if !v.is_none() => Some(read_float(&v)?),
        _ => None,
    })
}

#[inline]
fn get_i64(d: &Bound<'_, PyDict>, key: &Bound<'_, PyString>) -> PyResult<Option<i64>> {
    Ok(match d.get_item(key)? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    })
}

/// Read a flat `[x0, y0, x1, y1, ...]` ring into `out`.
///
/// `Vec<f64>::extract` would do this too, but it allocates a fresh `Vec` per
/// ring and goes through the generic sequence path. COCO ground truth has
/// ~900k polygon vertices, so appending into one reused buffer and taking the
/// `PyFloat` fast path is worth the explicit loop.
fn read_ring(obj: &Bound<'_, PyAny>, out: &mut Vec<f64>) -> PyResult<()> {
    if let Ok(list) = obj.cast::<PyList>() {
        let n = list.len();
        out.reserve(n);
        for i in 0..n {
            // A previous item's __float__ may have resized this list.
            let item = list.get_item(i)?;
            out.push(read_float(&item)?);
        }
        return Ok(());
    }
    out.extend(obj.extract::<Vec<f64>>()?);
    Ok(())
}

/// Read one number, taking the `PyFloat` fast path.
///
/// COCO coordinates are floats, but ints appear (a polygon vertex on a whole
/// pixel serialises as `12`, not `12.0`), so the slow path has to stay.
#[inline]
fn read_float(item: &Bound<'_, PyAny>) -> PyResult<f64> {
    match item.cast::<PyFloat>() {
        Ok(f) => Ok(f.value()),
        Err(_) => item.extract::<f64>(),
    }
}

/// Read `[x, y, w, h]` without allocating.
///
/// `Vec<f64>::extract` would heap-allocate four doubles per annotation; on
/// Objects365 that is 2.4 million allocations for data that fits in a
/// register pair.
fn read_bbox(v: &Bound<'_, PyAny>) -> PyResult<[f64; 4]> {
    let mut out = [0.0f64; 4];
    if let Ok(list) = v.cast::<PyList>() {
        if list.len() == 4 {
            for (i, slot) in out.iter_mut().enumerate() {
                // Numeric conversion may re-enter Python and resize the list.
                let item = list.get_item(i)?;
                *slot = read_float(&item)?;
            }
            return Ok(out);
        }
    }
    let b: Vec<f64> = v.extract()?;
    if b.len() != 4 {
        return Err(PyValueError::new_err("'bbox' must have 4 entries"));
    }
    out.copy_from_slice(&b);
    Ok(out)
}

fn read_segm(
    d: &Bound<'_, PyDict>,
    keys: &Keys<'_>,
    bbox: Option<[f64; 4]>,
) -> PyResult<RawSegm> {
    let fallback = || -> PyResult<RawSegm> {
        let bb = match bbox {
            Some(b) => b,
            None => match d.get_item(keys.bbox)? {
                Some(v) if !v.is_none() => read_bbox(&v)?,
                _ => [0.0; 4],
            },
        };
        Ok(RawSegm::FromBbox(bb))
    };
    let Some(seg) = d.get_item(keys.segmentation)? else {
        return fallback();
    };
    if seg.is_none() {
        return fallback();
    }
    if let Ok(sd) = seg.cast::<PyDict>() {
        let counts = sd
            .get_item(keys.counts)?
            .ok_or_else(|| PyValueError::new_err("RLE segmentation is missing 'counts'"))?;
        if let Ok(b) = counts.cast::<PyBytes>() {
            return Ok(RawSegm::Compressed(b.as_bytes().to_vec()));
        }
        if let Ok(s) = counts.cast::<PyString>() {
            return Ok(RawSegm::Compressed(s.to_str()?.as_bytes().to_vec()));
        }
        return Ok(RawSegm::Uncompressed(counts.extract()?));
    }
    // A list of rings, each a flat [x0, y0, x1, y1, ...]. Stored flat with
    // offsets so a polygon with several rings costs one allocation, not one
    // per ring.
    let mut coords: Vec<f64> = Vec::new();
    let mut ends: Vec<u32> = Vec::new();
    for ring in seg.try_iter()? {
        read_ring(&ring?, &mut coords)?;
        ends.push(coords.len() as u32);
    }
    Ok(RawSegm::Poly { coords, ends })
}

/// Interned annotation keys.
///
/// `dict.get_item("image_id")` builds a fresh Python string for the lookup
/// every time. At six lookups per annotation that is 14 million string
/// objects on Objects365 — more work than the evaluation. `intern!` resolves
/// each to a cached `PyString` once per interpreter.
struct Keys<'py> {
    id: &'py Bound<'py, PyString>,
    image_id: &'py Bound<'py, PyString>,
    category_id: &'py Bound<'py, PyString>,
    score: &'py Bound<'py, PyString>,
    bbox: &'py Bound<'py, PyString>,
    area: &'py Bound<'py, PyString>,
    iscrowd: &'py Bound<'py, PyString>,
    num_keypoints: &'py Bound<'py, PyString>,
    keypoints: &'py Bound<'py, PyString>,
    segmentation: &'py Bound<'py, PyString>,
    counts: &'py Bound<'py, PyString>,
}

impl<'py> Keys<'py> {
    fn new(py: Python<'py>) -> Keys<'py> {
        Keys {
            id: intern!(py, "id"),
            image_id: intern!(py, "image_id"),
            category_id: intern!(py, "category_id"),
            score: intern!(py, "score"),
            bbox: intern!(py, "bbox"),
            area: intern!(py, "area"),
            iscrowd: intern!(py, "iscrowd"),
            num_keypoints: intern!(py, "num_keypoints"),
            keypoints: intern!(py, "keypoints"),
            segmentation: intern!(py, "segmentation"),
            counts: intern!(py, "counts"),
        }
    }
}

/// pycocotools' `annToRLE`: polygons are unioned, uncompressed RLE is taken
/// as-is, compressed RLE is decoded.
fn raw_to_rle(raw: &RawSegm, h: u32, w: u32, scratch: &mut rle::PolyScratch) -> Rle {
    match raw {
        RawSegm::Unused => Rle::default(),
        RawSegm::Poly { coords, ends } => rle::rle_fr_polys_flat_into(coords, ends, h, w, scratch),
        RawSegm::Uncompressed(c) => rle::rle_fr_uncompressed(c, h, w),
        RawSegm::Compressed(s) => Rle::from_str(s, h, w),
        RawSegm::FromBbox(b) => rle::rle_fr_bbox(b, h, w),
    }
}

#[allow(clippy::too_many_arguments)]
/// A rasterised mask, plus its boundary when `iouType` is `boundary`.
type BuiltMask = (Rle, Option<Rle>);

/// Keep final mask columns directly. A segmentation-only run does not need
/// one unused Option<Rle> per annotation, or a second vector when attaching.
struct BuiltMasks {
    masks: Vec<Rle>,
    boundaries: Vec<Rle>,
}

impl BuiltMasks {
    fn split_off(&mut self, at: usize) -> Self {
        let masks = self.masks.split_off(at);
        let boundaries = if self.boundaries.is_empty() {
            Vec::new()
        } else {
            self.boundaries.split_off(at)
        };
        self.masks.shrink_to_fit();
        self.boundaries.shrink_to_fit();
        Self { masks, boundaries }
    }
}

/// An empty `Instances` sized for `n` annotations of `iou_type`.
fn new_instances(n: usize, iou_type: IouType, boundary_dilation: f64) -> Instances {
    new_instances_with_geom(n, new_geometry(n, iou_type, boundary_dilation))
}

fn new_geometry(n: usize, iou_type: IouType, boundary_dilation: f64) -> GeomStore {
    match iou_type {
        IouType::Bbox => GeomStore::Bboxes(Vec::with_capacity(n)),
        IouType::Segm => GeomStore::Masks(Vec::new()),
        IouType::Boundary => GeomStore::LazyBoundaries {
            masks: Box::new(GeomStore::Masks(Vec::new())),
            dilation_ratio: boundary_dilation,
        },
        IouType::Keypoints => GeomStore::Keypoints {
            offsets: Vec::new(),
            data: Vec::new(),
            visible: Vec::new(),
            k: 0,
        },
    }
}

fn new_instances_with_geom(n: usize, geom: GeomStore) -> Instances {
    Instances {
        ids: Vec::with_capacity(n),
        scores: Vec::with_capacity(n),
        areas: Vec::with_capacity(n),
        iscrowd: Vec::with_capacity(n),
        ignore: Vec::with_capacity(n),
        lvis_mark: Vec::new(),
        bboxes: Vec::new(),
        img_slot: Vec::with_capacity(n),
        cat_slot: Vec::with_capacity(n),
        geom,
    }
}

fn instance_groups(instances: &Instances, use_cats: bool) -> GroupSet {
    instances
        .img_slot
        .iter()
        .zip(&instances.cat_slot)
        .filter(|(image, category)| **image != u32::MAX && **category != u32::MAX)
        .map(|(&image, &category)| (image, if use_cats { category } else { 0 }))
        .collect()
}

fn attach_masks(geom: &mut GeomStore, built: BuiltMasks) {
    match geom {
        GeomStore::Masks(v) => *v = built.masks,
        GeomStore::LazyBoundaries { masks, .. } => {
            *masks = Box::new(GeomStore::Masks(built.masks));
        }
        GeomStore::Boundaries {
            masks: ms,
            boundaries,
        } => {
            debug_assert_eq!(built.masks.len(), built.boundaries.len());
            *ms = built.masks;
            *boundaries = built.boundaries;
        }
        _ => debug_assert!(built.masks.is_empty()),
    }
}

fn rasterise_chunks(
    chunks: impl IntoIterator<Item = Vec<(RawSegm, u32, u32)>>,
    want_boundary: bool,
    boundary_dilation: f64,
    timings: &ExtractTimings,
    capacity: usize,
) -> BuiltMasks {
    let mut out = BuiltMasks {
        masks: Vec::with_capacity(capacity),
        boundaries: Vec::with_capacity(if want_boundary { capacity } else { 0 }),
    };
    for chunk in chunks {
        let t = Instant::now();
        if !want_boundary {
            if chunk.len() <= 4 {
                // Small per-image calls can reuse a single polygon scratch
                // without a round trip through the Rayon worker pool.
                let mut scratch = rle::PolyScratch::default();
                for (raw, h, w) in &chunk {
                    out.masks.push(raw_to_rle(raw, *h, *w, &mut scratch));
                }
                timings
                    .rasterise_ns
                    .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                continue;
            }
            // Indexed parallel extension writes directly into the reserved
            // final column; no per-chunk pair vector or header copy is needed.
            out.masks.par_extend(
                chunk
                    .par_iter()
                    .map_init(rle::PolyScratch::default, |scratch, (raw, h, w)| {
                        raw_to_rle(raw, *h, *w, scratch)
                    }),
            );
            timings
                .rasterise_ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            continue;
        }
        let built: Vec<BuiltMask> = chunk
            .par_iter()
            .map_init(rle::PolyScratch::default, |scratch, (r, h, w)| {
                if matches!(r, RawSegm::Unused) {
                    return (Rle::default(), want_boundary.then(Rle::default));
                }
                let m = raw_to_rle(r, *h, *w, scratch);
                let b = want_boundary.then(|| rle::rle_to_boundary(&m, boundary_dilation));
                (m, b)
            })
            .collect();
        timings
            .rasterise_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        for (mask, boundary) in built {
            out.masks.push(mask);
            if let Some(boundary) = boundary {
                out.boundaries.push(boundary);
            }
        }
    }
    out
}

/// Read both annotation sets, rasterising behind a single worker.
///
/// Reading annotations requires an attached Python thread. Rasterising them does not.
/// So one worker thread takes finished chunks and rasterises them across the
/// rayon pool while this thread keeps reading, and total time becomes
/// max(read, rasterise) instead of their sum.
///
/// The two sides share that worker rather than getting one each. With separate
/// pipelines the detection read could not start until the ground-truth
/// rasteriser had drained, and on COCO segmentation that barrier cost 0.02s of
/// a 0.13s extraction — the reader sat idle while the worker finished, then
/// the worker sat idle while the reader restarted. Ground truth is sent first
/// and the channel preserves order, so the finished masks split back apart at
/// a known offset.
#[allow(clippy::too_many_arguments)]
fn extract_both(
    py: Python<'_>,
    gt_anns: &Bound<'_, PyList>,
    dt_anns: &Bound<'_, PyList>,
    iou_type: IouType,
    img_sizes: &IdMap<(u32, u32)>,
    img_slot: &SlotMap,
    cat_slot: &SlotMap,
    boundary_dilation: f64,
) -> PyResult<(Instances, Instances, ExtractTimings)> {
    let keys = Keys::new(py);
    let timings = ExtractTimings::default();
    let needs_mask = matches!(iou_type, IouType::Segm | IouType::Boundary);
    let mut gt = new_instances(gt_anns.len(), iou_type, boundary_dilation);
    let mut dt = new_instances(dt_anns.len(), iou_type, boundary_dilation);
    // Every annotation contributes exactly one raw segmentation when masks are
    // in play, so this is where the worker's output splits.
    let gt_mask_count = if needs_mask { gt_anns.len() } else { 0 };
    let mask_count = if needs_mask {
        gt_anns.len() + dt_anns.len()
    } else {
        0
    };

    let mut read = |chunk: &mut Vec<_>, sender: Option<&ChunkSender>| -> PyResult<()> {
        for (anns, is_gt, inst) in [(gt_anns, true, &mut gt), (dt_anns, false, &mut dt)] {
            read_annotations(
                anns, is_gt, iou_type, img_sizes, img_slot, cat_slot, &keys, inst, chunk, sender,
                &timings,
            )?;
        }
        Ok(())
    };

    // Without a second chunk there is no overlap to exploit. Boxes and
    // keypoints never produce masks, and compact inputs supply empty lists.
    // Preserve GT before DT, the same split point, and detached Rayon work.
    let mut raw_chunk = Vec::with_capacity(mask_count.min(CHUNK));
    let mut built = if mask_count <= CHUNK {
        read(&mut raw_chunk, None)?;
        if raw_chunk.is_empty() {
            return Ok((gt, dt, timings));
        }
        py.detach(|| rasterise_chunks([raw_chunk], false, boundary_dilation, &timings, mask_count))
    } else {
        std::thread::scope(|scope| -> PyResult<BuiltMasks> {
            let (tx, rx) = std::sync::mpsc::sync_channel(2);
            let worker = scope
                .spawn(|| rasterise_chunks(rx, false, boundary_dilation, &timings, mask_count));
            let outcome = read(&mut raw_chunk, Some(&tx));
            // Close the channel even on conversion errors. Do not block
            // interpreter synchronization while the worker drains the queue.
            let flush = outcome.is_ok() && !raw_chunk.is_empty();
            let built = py.detach(move || {
                if flush {
                    let _ = tx.send(raw_chunk);
                }
                drop(tx);
                worker.join().expect("mask worker panicked")
            });
            outcome?;
            Ok(built)
        })?
    };
    let dt_masks = built.split_off(gt_mask_count.min(built.masks.len()));
    attach_masks(&mut gt.geom, built);
    attach_masks(&mut dt.geom, dt_masks);
    Ok((gt, dt, timings))
}

/// Wall-clock breakdown of building an `Evaluator`.
///
/// `read` and `rasterise` overlap by design, so they do not sum to the total.
/// `read_blocked` is the part of `read` spent waiting for the rasteriser to
/// catch up: if it is large the rasteriser is the bottleneck, if it is ~0 the
/// annotation reader is.
#[derive(Default)]
struct ExtractTimings {
    gt_read_ns: AtomicU64,
    dt_read_ns: AtomicU64,
    read_blocked_ns: AtomicU64,
    rasterise_ns: AtomicU64,
}

type ChunkSender = std::sync::mpsc::SyncSender<Vec<(RawSegm, u32, u32)>>;

/// The Python half of extraction: scalar fields straight into `inst`, raw
/// geometry batched out to the rasteriser.
#[allow(clippy::too_many_arguments)]
fn read_annotations(
    anns: &Bound<'_, PyList>,
    is_gt: bool,
    iou_type: IouType,
    img_sizes: &IdMap<(u32, u32)>,
    img_slot: &SlotMap,
    cat_slot: &SlotMap,
    keys: &Keys<'_>,
    inst: &mut Instances,
    raw_chunk: &mut Vec<(RawSegm, u32, u32)>,
    tx_raw: Option<&ChunkSender>,
    timings: &ExtractTimings,
) -> PyResult<()> {
    let t_read = Instant::now();
    for (i, item) in anns.iter().enumerate() {
        let d = item
            .cast::<PyDict>()
            .map_err(|_| PyValueError::new_err("annotations must be dicts"))?;
        let image_id = get_i64(d, keys.image_id)?
            .ok_or_else(|| PyKeyError::new_err("annotation is missing 'image_id'"))?;
        let category_id = get_i64(d, keys.category_id)?.unwrap_or(-1);
        inst.ids.push(get_i64(d, keys.id)?.unwrap_or(i as i64 + 1));
        inst.img_slot
            .push(img_slot.get(image_id).unwrap_or(u32::MAX));
        inst.cat_slot
            .push(cat_slot.get(category_id).unwrap_or(u32::MAX));
        inst.scores.push(if is_gt {
            0.0
        } else {
            get_f64(d, keys.score)?.unwrap_or(0.0)
        });

        // For mask evaluation, avoid looking up and unpacking `bbox` unless
        // `area` or `segmentation` actually falls back to it.
        let need_bbox_upfront = matches!(
            inst.geom,
            GeomStore::Bboxes(_) | GeomStore::Keypoints { .. }
        );
        let mut bbox_opt: Option<[f64; 4]> = if need_bbox_upfront {
            Some(match d.get_item(keys.bbox)? {
                Some(v) if !v.is_none() => read_bbox(&v)?,
                _ => [0.0; 4],
            })
        } else {
            None
        };
        let area = match get_f64(d, keys.area)? {
            Some(a) => a,
            None => {
                let bb = match bbox_opt {
                    Some(b) => b,
                    None => {
                        let b = match d.get_item(keys.bbox)? {
                            Some(v) if !v.is_none() => read_bbox(&v)?,
                            _ => [0.0; 4],
                        };
                        bbox_opt = Some(b);
                        b
                    }
                };
                bb[2] * bb[3]
            }
        };
        inst.areas.push(area);

        if is_gt {
            let iscrowd = get_i64(d, keys.iscrowd)?.unwrap_or(0) != 0;
            inst.iscrowd.push(iscrowd);
            // pycocotools' `_prepare` writes
            //     gt['ignore'] = gt['ignore'] if 'ignore' in gt else 0
            //     gt['ignore'] = 'iscrowd' in gt and gt['iscrowd']
            // The second line unconditionally overwrites the first, so the
            // annotation's own `ignore` field has no effect upstream — a
            // surprise for CrowdHuman-style data that sets `ignore: 1`.
            // Reproducing the bug is the whole point of this crate, so we do,
            // and the README says so out loud rather than quietly fixing it.
            let mut ig = iscrowd;
            if iou_type == IouType::Keypoints {
                ig = get_i64(d, keys.num_keypoints)?.unwrap_or(0) == 0 || ig;
            }
            inst.ignore.push(ig);
        }
        // Federated ignore flags are populated only by configure_lvis.

        match &mut inst.geom {
            GeomStore::Bboxes(v) => v.push(bbox_opt.unwrap()),
            GeomStore::Keypoints {
                data, visible, k, ..
            } => {
                if is_gt {
                    inst.bboxes.push(bbox_opt.unwrap());
                }
                if let Some(points) = d.get_item(keys.keypoints)?.filter(|v| !v.is_none()) {
                    let n = points.len()?;
                    if n % 3 != 0 || (*k != 0 && n != *k * 3) {
                        return Err(PyValueError::new_err(
                            "keypoints must contain the same number of x/y/visibility triplets",
                        ));
                    }
                    if *k == 0 && n != 0 {
                        *k = n / 3;
                        data.reserve_exact(anns.len() * *k * 2);
                        if is_gt {
                            visible.reserve_exact(anns.len() * *k);
                        }
                    }
                    // Convert every input component (including DT visibility)
                    // to preserve numeric validation, but retain only used data.
                    // Iteration remains checked if conversion re-enters Python.
                    let list = points.cast::<PyList>().ok();
                    for component in 0..n {
                        let value = if let Some(list) = list {
                            list.get_item(component)?
                        } else {
                            points.get_item(component)?
                        };
                        let value = read_float(&value)?;
                        if component % 3 != 2 {
                            data.push(value);
                        } else if is_gt {
                            // NaN visibility is excluded, exactly as `vg > 0`.
                            visible.push(value > 0.0);
                        }
                    }
                }
            }
            _ => {
                let (h, w) = *img_sizes.get(&image_id).ok_or_else(|| {
                    PyKeyError::new_err(format!("no image entry for image_id {image_id}"))
                })?;
                raw_chunk.push((read_segm(d, keys, bbox_opt)?, h, w));
            }
        }

        if let Some(tx_raw) = tx_raw.filter(|_| raw_chunk.len() >= CHUNK) {
            // Blocks once the worker is two chunks behind, which is the
            // backpressure that bounds raw-geometry memory.
            let chunk = std::mem::replace(raw_chunk, Vec::with_capacity(CHUNK));
            let t_block = Instant::now();
            let sent = anns.py().detach(|| tx_raw.send(chunk));
            timings
                .read_blocked_ns
                .fetch_add(t_block.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if sent.is_err() {
                return Err(PyValueError::new_err("mask rasteriser stopped"));
            }
        }
    }
    let counter = if is_gt {
        &timings.gt_read_ns
    } else {
        &timings.dt_read_ns
    };
    counter.fetch_add(t_read.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(())
}

/// The evaluation engine, constructed once from prepared annotations.
#[pyclass(module = "ultrafast_pycocotools._ufcoco")]
pub struct Evaluator {
    inner: CoreEvaluator,
    extract: ExtractTimings,
}

#[pymethods]
impl Evaluator {
    #[new]
    #[pyo3(signature = (
        gt_anns, dt_anns, img_sizes, img_ids, cat_ids, iou_thrs, rec_thrs,
        max_dets, area_rng, use_cats, iou_type, kpt_sigmas, use_area=true,
        boundary_dilation=0.02,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        gt_anns: &Bound<'_, PyAny>,
        dt_anns: &Bound<'_, PyAny>,
        img_sizes: IdMap<(u32, u32)>,
        img_ids: Vec<i64>,
        cat_ids: Vec<i64>,
        iou_thrs: Vec<f64>,
        rec_thrs: Vec<f64>,
        max_dets: Vec<usize>,
        area_rng: Vec<[f64; 2]>,
        use_cats: bool,
        iou_type: &str,
        kpt_sigmas: Vec<f64>,
        use_area: bool,
        boundary_dilation: f64,
    ) -> PyResult<Self> {
        let it = iou_type_from_str(iou_type)?;
        let img_map = SlotMap::from_ids(&img_ids);
        let cat_map = SlotMap::from_ids(&cat_ids);

        let empty = PyList::empty(py);
        let compact_gt = gt_anns.extract::<PyRef<compact::CompactBbox>>().ok();
        let compact_dt = dt_anns.extract::<PyRef<compact::CompactBbox>>().ok();
        let gt_list = if compact_gt.is_some() {
            &empty
        } else {
            gt_anns.cast::<PyList>()?
        };
        let dt_list = if compact_dt.is_some() {
            &empty
        } else {
            dt_anns.cast::<PyList>()?
        };
        let (mut gt, mut dt, extract) = extract_both(
            py,
            gt_list,
            dt_list,
            it,
            &img_sizes,
            &img_map,
            &cat_map,
            boundary_dilation,
        )?;
        let mask_geometry = matches!(it, IouType::Segm | IouType::Boundary);
        let opposing_dt_groups = mask_geometry || it == IouType::Keypoints;
        // Geometry extraction reads each row's slots again; bbox needs them once.
        let slot_column = |source: &compact::CompactBbox| {
            (it != IouType::Bbox).then(|| source.slots(&img_map, &cat_map))
        };
        let gt_slots = compact_gt.as_deref().and_then(slot_column);
        let dt_slots = compact_dt.as_deref().and_then(slot_column);
        let dt_groups = (mask_geometry && compact_gt.is_some()).then(|| {
            dt_slots.as_deref().map_or_else(
                || instance_groups(&dt, use_cats),
                |slots| compact::CompactBbox::groups(slots, use_cats),
            )
        });
        if let Some(source) = compact_gt {
            let source = &*source;
            gt = if it == IouType::Bbox {
                py.detach(|| source.instances_from_maps(true, &img_map, &cat_map))
            } else {
                let slots = gt_slots.as_deref().expect("slots for geometry extraction");
                py.detach(|| {
                    source.geometry_instances(
                        true,
                        it,
                        &img_sizes,
                        &img_ids,
                        slots,
                        cat_ids.len(),
                        boundary_dilation,
                        &extract,
                        dt_groups.as_ref(),
                        use_cats,
                        max_dets.last().copied().unwrap_or(0),
                    )
                })?
            };
        }
        let gt_groups =
            (opposing_dt_groups && compact_dt.is_some()).then(|| instance_groups(&gt, use_cats));
        drop(gt_slots);
        if let Some(source) = compact_dt {
            let source = &*source;
            dt = if it == IouType::Bbox {
                py.detach(|| source.instances_from_maps(false, &img_map, &cat_map))
            } else {
                let slots = dt_slots.as_deref().expect("slots for geometry extraction");
                py.detach(|| {
                    source.geometry_instances(
                        false,
                        it,
                        &img_sizes,
                        &img_ids,
                        slots,
                        cat_ids.len(),
                        boundary_dilation,
                        &extract,
                        gt_groups.as_ref(),
                        use_cats,
                        max_dets.last().copied().unwrap_or(0),
                    )
                })?
            };
        }

        let params = EvalParams {
            img_ids,
            cat_ids,
            iou_thrs,
            rec_thrs,
            max_dets,
            area_rng,
            use_cats,
            iou_type: it,
            kpt_sigmas,
            use_area,
        };
        let inner = py.detach(|| CoreEvaluator::new(params, gt, dt));
        Ok(Evaluator { inner, extract })
    }

    #[pyo3(signature = (gt_ignore, non_exhaustive, preserve_crowds=false))]
    fn configure_lvis(
        &mut self,
        gt_ignore: Vec<bool>,
        non_exhaustive: Vec<(i64, i64)>,
        preserve_crowds: bool,
    ) -> PyResult<()> {
        self.inner
            .configure_lvis(gt_ignore, non_exhaustive, preserve_crowds)
            .map_err(PyValueError::new_err)
    }

    /// Run evaluation and accumulation, returning the arrays pycocotools
    /// stores in `COCOeval.eval`.
    #[pyo3(signature = (collect_eval_imgs=false, sparse_curves=false))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        collect_eval_imgs: bool,
        sparse_curves: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (res, eval_imgs) = py.detach(|| {
            self.inner
                .run_with_sparse_curves(collect_eval_imgs, sparse_curves)
        });
        let [t, r, k, a, m] = res.counts;

        let out = PyDict::new(py);
        if let Some(slots) = res.category_slots {
            out.set_item("category_slots", slots)?;
        }
        out.set_item("counts", vec![t, r, k, a, m])?;
        let prec = ArrayD::from_shape_vec(IxDyn(&[t, r, k, a, m]), res.precision)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let rec = ArrayD::from_shape_vec(IxDyn(&[t, k, a, m]), res.recall)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let sc = ArrayD::from_shape_vec(IxDyn(&[t, r, k, a, m]), res.scores)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        out.set_item("precision", prec.into_pyarray(py))?;
        out.set_item("recall", rec.into_pyarray(py))?;
        out.set_item("scores", sc.into_pyarray(py))?;
        if collect_eval_imgs {
            out.set_item("evalImgs", eval_imgs_to_py(py, &eval_imgs, t)?)?;
        }
        Ok(out)
    }

    /// Per-phase timings, in seconds.
    ///
    /// Extraction and evaluation are measured differently on purpose.
    /// `gt_read` / `gt_rasterise` are wall-clock on two threads that overlap,
    /// so they do not sum; `gt_read_blocked` is how much of the reading was
    /// spent waiting on the rasteriser, which is what says who the bottleneck
    /// is. The evaluation phases are summed across rayon workers, so compare
    /// them to the caller's wall-clock to see whether they parallelised.
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let ns = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / 1e9;
        d.set_item("gt_read", ns(&self.extract.gt_read_ns))?;
        d.set_item("dt_read", ns(&self.extract.dt_read_ns))?;
        d.set_item("read_blocked", ns(&self.extract.read_blocked_ns))?;
        d.set_item("rasterise", ns(&self.extract.rasterise_ns))?;
        let [group, iou, matching, accumulate] = self.inner.timings().as_secs();
        d.set_item("group_index", group)?;
        d.set_item("iou_cpu", iou)?;
        d.set_item("match_cpu", matching)?;
        d.set_item("accumulate_cpu", accumulate)?;
        Ok(d)
    }

    /// Per-instance verdicts at one setting, column-wise.
    ///
    /// Returns `(detections, ground_truths)`, each a dict of numpy arrays. The
    /// column form is not a stylistic choice: a COCO-scale run has hundreds of
    /// thousands of instances and building dicts for them costs more than the
    /// evaluation did.
    #[pyo3(signature = (t_idx=0, a_idx=0, max_det=100))]
    fn per_instance<'py>(
        &self,
        py: Python<'py>,
        t_idx: usize,
        a_idx: usize,
        max_det: usize,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let (dets, gts) = py.detach(|| self.inner.per_instance(t_idx, a_idx, max_det));

        let d = PyDict::new(py);
        let col = |f: fn(&ufcoco_core::DetRecord) -> i64| -> Array1<i64> {
            Array1::from_iter(dets.iter().map(f))
        };
        d.set_item("image_id", col(|r| r.img_id).into_pyarray(py))?;
        d.set_item("category_id", col(|r| r.cat_id).into_pyarray(py))?;
        d.set_item("dt_id", col(|r| r.dt_id).into_pyarray(py))?;
        d.set_item("gt_id", col(|r| r.gt_id).into_pyarray(py))?;
        d.set_item(
            "score",
            Array1::from_iter(dets.iter().map(|r| r.score)).into_pyarray(py),
        )?;
        d.set_item(
            "iou",
            Array1::from_iter(dets.iter().map(|r| r.iou)).into_pyarray(py),
        )?;
        d.set_item(
            "ignore",
            Array1::from_iter(dets.iter().map(|r| r.ignore)).into_pyarray(py),
        )?;

        let g = PyDict::new(py);
        let gcol = |f: fn(&ufcoco_core::GtRecord) -> i64| -> Array1<i64> {
            Array1::from_iter(gts.iter().map(f))
        };
        g.set_item("image_id", gcol(|r| r.img_id).into_pyarray(py))?;
        g.set_item("category_id", gcol(|r| r.cat_id).into_pyarray(py))?;
        g.set_item("gt_id", gcol(|r| r.gt_id).into_pyarray(py))?;
        g.set_item(
            "ignore",
            Array1::from_iter(gts.iter().map(|r| r.ignore)).into_pyarray(py),
        )?;
        g.set_item(
            "matched",
            Array1::from_iter(gts.iter().map(|r| r.matched)).into_pyarray(py),
        )?;
        Ok((d, g))
    }

    /// Every detection's outcome at every IoU threshold for one area range.
    ///
    /// Returns a dict of numpy arrays: `cat_slot`, `image_id`, `score` (one
    /// entry per detection), `outcome` (`(D, T)` uint8, compare with the
    /// module's `OUTCOME_*` constants) and `npig` (non-ignored ground truth per
    /// category slot). One matching serves every threshold.
    #[pyo3(signature = (a_idx=0, max_det=100))]
    fn outcomes<'py>(
        &self,
        py: Python<'py>,
        a_idx: usize,
        max_det: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = py.detach(|| self.inner.outcomes(a_idx, max_det));
        outcomes_to_py(py, out, self.inner.params.iou_thrs.len())
    }
}

fn outcomes_to_py(
    py: Python<'_>,
    out: ufcoco_core::Outcomes,
    t_n: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let d_n = out.score.len();
    let d = PyDict::new(py);
    d.set_item("cat_slot", Array1::from_vec(out.cat_slot).into_pyarray(py))?;
    d.set_item("image_id", Array1::from_vec(out.img_id).into_pyarray(py))?;
    d.set_item("score", Array1::from_vec(out.score).into_pyarray(py))?;
    d.set_item(
        "outcome",
        Array2::from_shape_vec((d_n, t_n), out.outcome)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py),
    )?;
    d.set_item("npig", Array1::from_vec(out.npig).into_pyarray(py))?;
    Ok(d)
}

/// `ufcoco_core::metrics::summarize`: precision, recall and F1 from outcomes.
///
/// `cut` is `"all"`, `"at_least"` (with `threshold`) or `"best_f1"` (with
/// `micro`). Returns a dict of numpy arrays: `category_ids`, `score_thr`, the
/// `(T, R)` `tp` / `fp` / `fn` / `precision` / `recall` / `f1`, and `micro_*` /
/// `macro_*` of length `T`.
#[pyfunction]
#[pyo3(signature = (det_cat, score, outcome, gt_cat, npig, cut, threshold=0.0, micro=false, exhaustive=false))]
#[allow(clippy::too_many_arguments)]
fn summarize_outcomes<'py>(
    py: Python<'py>,
    det_cat: numpy::PyReadonlyArray1<'py, i64>,
    score: numpy::PyReadonlyArray1<'py, f64>,
    outcome: numpy::PyReadonlyArray2<'py, u8>,
    gt_cat: numpy::PyReadonlyArray1<'py, i64>,
    npig: numpy::PyReadonlyArray1<'py, i64>,
    cut: &str,
    threshold: f64,
    micro: bool,
    exhaustive: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use ufcoco_core::metrics::{summarize, Cut};
    let cut = match cut {
        "all" => Cut::All,
        "at_least" => Cut::AtLeast(threshold),
        "best_f1" => Cut::BestF1 { micro },
        other => return Err(PyValueError::new_err(format!("unknown cut {other:?}"))),
    };
    let det_cat = det_cat.as_array();
    let score = score.as_array();
    let outcome = outcome.as_array();
    let gt_cat = gt_cat.as_array();
    let npig = npig.as_array();
    let t_n = outcome.ncols();
    if det_cat.len() != score.len() || outcome.nrows() != score.len() || gt_cat.len() != npig.len()
    {
        return Err(PyValueError::new_err(
            "summarize_outcomes: column lengths differ",
        ));
    }
    let (det_cat, score, outcome) = (
        det_cat.as_standard_layout(),
        score.as_standard_layout(),
        outcome.as_standard_layout(),
    );
    let (gt_cat, npig) = (gt_cat.as_standard_layout(), npig.as_standard_layout());
    let args = (
        det_cat.as_slice().expect("standard layout"),
        score.as_slice().expect("standard layout"),
        outcome.as_slice().expect("standard layout"),
        gt_cat.as_slice().expect("standard layout"),
        npig.as_slice().expect("standard layout"),
    );
    let s = py.detach(|| summarize(args.0, args.1, args.2, t_n, args.3, args.4, cut, exhaustive));
    let r_n = s.category_ids.len();
    let grid = |v: Vec<f64>| -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        Ok(Array2::from_shape_vec((t_n, r_n), v)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py))
    };
    let counts = |v: Vec<i64>| -> PyResult<Bound<'py, numpy::PyArray2<i64>>> {
        Ok(Array2::from_shape_vec((t_n, r_n), v)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py))
    };
    let d = PyDict::new(py);
    d.set_item(
        "category_ids",
        Array1::from_vec(s.category_ids).into_pyarray(py),
    )?;
    d.set_item("score_thr", Array1::from_vec(s.score_thr).into_pyarray(py))?;
    d.set_item("tp", counts(s.tp)?)?;
    d.set_item("fp", counts(s.fp)?)?;
    d.set_item("fn", counts(s.fn_)?)?;
    d.set_item("precision", grid(s.precision)?)?;
    d.set_item("recall", grid(s.recall)?)?;
    d.set_item("f1", grid(s.f1)?)?;
    for (key, value) in [
        ("micro_tp", s.micro_tp),
        ("micro_fp", s.micro_fp),
        ("micro_fn", s.micro_fn),
    ] {
        d.set_item(key, Array1::from_vec(value).into_pyarray(py))?;
    }
    for (key, value) in [
        ("micro_precision", s.micro_precision),
        ("micro_recall", s.micro_recall),
        ("micro_f1", s.micro_f1),
        ("macro_precision", s.macro_precision),
        ("macro_recall", s.macro_recall),
        ("macro_f1", s.macro_f1),
    ] {
        d.set_item(key, Array1::from_vec(value).into_pyarray(py))?;
    }
    Ok(d)
}

fn eval_imgs_to_py<'py>(
    py: Python<'py>,
    imgs: &[Option<ImgEval>],
    t_n: usize,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for e in imgs {
        match e {
            None => out.append(py.None())?,
            Some(e) => {
                let d = PyDict::new(py);
                d.set_item("image_id", e.img_id)?;
                d.set_item("category_id", e.cat_id)?;
                d.set_item("aRng", e.area_idx)?;
                d.set_item("maxDet", e.max_det)?;
                d.set_item("dtIds", e.dt_ids.clone())?;
                d.set_item("gtIds", e.gt_ids.clone())?;
                d.set_item("dtScores", e.dt_scores.clone())?;
                let d_n = e.dt_scores.len();
                let g_n = e.gt_ids.len();
                // pycocotools stores these as float64 matrices of ids.
                let f = |v: &[i64]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
                d.set_item(
                    "dtMatches",
                    Array2::from_shape_vec((t_n, d_n), f(&e.dt_matches))
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .into_pyarray(py),
                )?;
                d.set_item(
                    "gtMatches",
                    Array2::from_shape_vec((t_n, g_n), f(&e.gt_matches))
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .into_pyarray(py),
                )?;
                d.set_item(
                    "gtIgnore",
                    Array1::from_iter(e.gt_ignore.iter().map(|&b| b as u8 as f64)).into_pyarray(py),
                )?;
                d.set_item(
                    "dtIgnore",
                    Array2::from_shape_vec(
                        (t_n, d_n),
                        e.dt_ignore.iter().map(|&b| b as u8 as f64).collect(),
                    )
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
                    .into_pyarray(py),
                )?;
                out.append(d)?;
            }
        }
    }
    Ok(out)
}

/// Fill bbox-result metadata with Python arithmetic and object semantics intact.
#[pyfunction]
fn prepare_bbox_results(py: Python<'_>, annotations: &Bound<'_, PyList>) -> PyResult<()> {
    let bbox_key = intern!(py, "bbox");
    let area_key = intern!(py, "area");
    let id_key = intern!(py, "id");
    let crowd_key = intern!(py, "iscrowd");
    let zero = 0i64.into_pyobject(py)?;
    for (i, ann) in annotations.iter().enumerate() {
        if let Ok(d) = ann.cast_exact::<PyDict>() {
            let bbox = d
                .get_item(bbox_key)?
                .ok_or_else(|| PyKeyError::new_err("bbox"))?;
            if let Ok(list) = bbox.cast_exact::<PyList>() {
                if list.len() >= 4 {
                    let w = list.get_item(2)?;
                    let h = list.get_item(3)?;
                    if let (Ok(wf), Ok(hf)) = (w.cast_exact::<PyFloat>(), h.cast_exact::<PyFloat>())
                    {
                        d.set_item(area_key, wf.value() * hf.value())?;
                    } else {
                        d.set_item(area_key, w.mul(h)?)?;
                    }
                    d.set_item(id_key, i + 1)?;
                    d.set_item(crowd_key, &zero)?;
                    continue;
                }
            }
            let area = bbox.get_item(2)?.mul(bbox.get_item(3)?)?;
            d.set_item(area_key, area)?;
            d.set_item(id_key, i + 1)?;
            d.set_item(crowd_key, &zero)?;
            continue;
        }
        let bbox = ann.get_item(bbox_key)?;
        // PyNumber multiplication preserves ints, floats, NumPy scalars and overrides.
        let area = bbox.get_item(2)?.mul(bbox.get_item(3)?)?;
        ann.set_item(area_key, area)?;
        ann.set_item(id_key, i + 1)?;
        ann.set_item(crowd_key, &zero)?;
    }
    Ok(())
}

/// Build public annotation indexes without Python bytecode loops or copied annotations.
#[pyfunction]
fn index_annotations<'py>(
    py: Python<'py>,
    annotations: &Bound<'py, PyList>,
    with_categories: bool,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let anns = PyDict::new(py);
    let images = PyDict::new(py);
    let categories = PyDict::new(py);
    let id_key = intern!(py, "id");
    let image_key = intern!(py, "image_id");
    let category_key = intern!(py, "category_id");
    // Fast Rust-side caches for exact `int` keys (disabled immediately if any
    // non-`int` key appears, preserving Python's `1 == 1.0 == True` hashing).
    let mut img_cache_ok = true;
    let mut img_cache: IdMap<Bound<'py, PyList>> = IdMap::default();
    let mut last_img: Option<(i64, Bound<'py, PyList>)> = None;
    let mut cat_cache_ok = true;
    let mut cat_cache: IdMap<Bound<'py, PyList>> = IdMap::default();

    for ann in annotations.iter() {
        let (image, id, cat_opt) = if let Ok(d) = ann.cast_exact::<PyDict>() {
            let image = d
                .get_item(image_key)?
                .ok_or_else(|| PyKeyError::new_err("image_id"))?;
            let id = d
                .get_item(id_key)?
                .ok_or_else(|| PyKeyError::new_err("id"))?;
            let cat = if with_categories {
                Some(
                    d.get_item(category_key)?
                        .ok_or_else(|| PyKeyError::new_err("category_id"))?,
                )
            } else {
                None
            };
            (image, id, cat)
        } else {
            // Generic item access preserves dictionary-subclass overrides.
            let image = ann.get_item(image_key)?;
            let id = ann.get_item(id_key)?;
            let cat = if with_categories {
                Some(ann.get_item(category_key)?)
            } else {
                None
            };
            (image, id, cat)
        };

        if img_cache_ok {
            if let Some(img_id) = image
                .cast_exact::<PyInt>()
                .ok()
                .and_then(|v| v.extract::<i64>().ok())
            {
                if let Some((last_id, ref list)) = last_img {
                    if last_id == img_id {
                        list.append(&ann)?;
                    } else if let Some(list) = img_cache.get(&img_id) {
                        list.append(&ann)?;
                        last_img = Some((img_id, list.clone()));
                    } else {
                        let list = PyList::empty(py);
                        list.append(&ann)?;
                        images.set_item(&image, &list)?;
                        img_cache.insert(img_id, list.clone());
                        last_img = Some((img_id, list));
                    }
                } else {
                    let list = PyList::empty(py);
                    list.append(&ann)?;
                    images.set_item(&image, &list)?;
                    img_cache.insert(img_id, list.clone());
                    last_img = Some((img_id, list));
                }
            } else {
                img_cache_ok = false;
                img_cache.clear();
                last_img = None;
                append_index(py, &images, &image, &ann)?;
            }
        } else {
            append_index(py, &images, &image, &ann)?;
        }

        anns.set_item(id, &ann)?;

        if let Some(cat) = cat_opt {
            if cat_cache_ok {
                if let Some(cat_id) = cat
                    .cast_exact::<PyInt>()
                    .ok()
                    .and_then(|v| v.extract::<i64>().ok())
                {
                    if let Some(list) = cat_cache.get(&cat_id) {
                        list.append(&image)?;
                    } else {
                        let list = PyList::empty(py);
                        list.append(&image)?;
                        categories.set_item(&cat, &list)?;
                        cat_cache.insert(cat_id, list);
                    }
                } else {
                    cat_cache_ok = false;
                    cat_cache.clear();
                    append_index(py, &categories, &cat, &image)?;
                }
            } else {
                append_index(py, &categories, &cat, &image)?;
            }
        }
    }
    Ok((anns, images, categories))
}

fn append_index(
    py: Python<'_>,
    index: &Bound<'_, PyDict>,
    key: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    if let Some(items) = index.get_item(key)? {
        items.cast::<PyList>()?.append(value)?;
    } else {
        let items = PyList::empty(py);
        items.append(value)?;
        index.set_item(key, items)?;
    }
    Ok(())
}

// Each evaluator owns its state. Python objects stay on the calling thread,
// and rasteriser workers receive only owned Rust geometry. Callers must not
// mutate shared inputs or use the same mutable evaluator concurrently.
#[pymodule(gil_used = false)]
fn _ufcoco(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Evaluator>()?;
    m.add("OUTCOME_IGNORED", ufcoco_core::IGNORED)?;
    m.add("OUTCOME_TRUE_POSITIVE", ufcoco_core::TRUE_POSITIVE)?;
    m.add("OUTCOME_FALSE_POSITIVE", ufcoco_core::FALSE_POSITIVE)?;
    m.add_class::<compact::CompactBbox>()?;
    m.add_function(wrap_pyfunction!(compact::load_compact_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(compact::load_compact_array, m)?)?;
    m.add_function(wrap_pyfunction!(index_annotations, m)?)?;
    m.add_function(wrap_pyfunction!(batch::box_batch, m)?)?;
    m.add_function(wrap_pyfunction!(summarize_outcomes, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_bbox_results, m)?)?;
    m.add_function(wrap_pyfunction!(summary::summary_values, m)?)?;
    m.add_function(wrap_pyfunction!(summary::expand_categories, m)?)?;
    m.add_function(wrap_pyfunction!(mask::encode, m)?)?;
    m.add_function(wrap_pyfunction!(mask::decode, m)?)?;
    m.add_function(wrap_pyfunction!(mask::merge, m)?)?;
    m.add_function(wrap_pyfunction!(mask::area, m)?)?;
    m.add_function(wrap_pyfunction!(mask::to_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(mask::iou, m)?)?;
    m.add_function(wrap_pyfunction!(mask::fr_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(mask::fr_poly, m)?)?;
    m.add_function(wrap_pyfunction!(mask::fr_uncompressed, m)?)?;
    m.add_function(wrap_pyfunction!(mask::fr_py_objects, m)?)?;
    m.add_function(wrap_pyfunction!(mask::to_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(json::load_json, m)?)?;
    m.add_function(wrap_pyfunction!(json::parse_json_only, m)?)?;
    m.add_function(wrap_pyfunction!(json::read_file_only, m)?)?;
    m.add_function(wrap_pyfunction!(alloc_stats, m)?)?;
    m.add_function(wrap_pyfunction!(reset_alloc_peak, m)?)?;
    Ok(())
}
