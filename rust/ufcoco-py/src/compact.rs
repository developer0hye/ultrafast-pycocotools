//! Immutable file snapshots with native bbox columns and lazy Python annotations.
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use ufcoco_core::eval::{GeomStore, Instances, IouType, MaskRef};
use ufcoco_core::rle;

mod packed_pose;

use super::{ExtractTimings, GroupSet, IdMap, RawSegm, SlotMap, CHUNK};

#[derive(Deserialize)]
#[serde(untagged)]
enum Crowd {
    Bool(bool),
    Int(i64),
}

/// Python `bool(value)` semantics for JSON `ignore` fields.
struct Truthy(bool);
impl<'de> Deserialize<'de> for Truthy {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct TruthyVisitor;
        impl<'de> Visitor<'de> for TruthyVisitor {
            type Value = Truthy;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON ignore flag")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(Truthy(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(Truthy(v != 0))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(Truthy(v != 0))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Ok(Truthy(v != 0.0))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                Ok(Truthy(false))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Truthy(!v.is_empty()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut non_empty = false;
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    non_empty = true;
                }
                Ok(Truthy(non_empty))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut non_empty = false;
                while map
                    .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
                    .is_some()
                {
                    non_empty = true;
                }
                Ok(Truthy(non_empty))
            }
        }
        d.deserialize_any(TruthyVisitor)
    }
}

// Decode directly to f64 without retaining a tagged Number for every coordinate.
// Integer bounds preserve Python's exact multiplication before conversion to f64.
struct BboxNumber(f64);
impl<'de> Deserialize<'de> for BboxNumber {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct NumberVisitor;
        impl<'de> Visitor<'de> for NumberVisitor {
            type Value = BboxNumber;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a bbox coordinate with an exactly representable integer part")
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<BboxNumber, E> {
                if v.unsigned_abs() > (1u64 << 53) {
                    return Err(E::custom("bbox integer exceeds exact float64 range"));
                }
                Ok(BboxNumber(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<BboxNumber, E> {
                if v > (1u64 << 53) {
                    return Err(E::custom("bbox integer exceeds exact float64 range"));
                }
                Ok(BboxNumber(v as f64))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<BboxNumber, E> {
                Ok(BboxNumber(v))
            }
        }
        d.deserialize_any(NumberVisitor)
    }
}

// Keep `parse_record_fast` in sync whenever a field or type here changes.
#[derive(Deserialize)]
struct Record<'a> {
    #[serde(default, deserialize_with = "field_present")]
    caption: bool,
    #[serde(default)]
    id: Option<i64>,
    image_id: i64,
    category_id: i64,
    bbox: [BboxNumber; 4],
    #[serde(default)]
    area: Option<f64>,
    #[serde(default)]
    score: Option<f64>,
    #[serde(default)]
    iscrowd: Option<Crowd>,
    #[serde(default)]
    ignore: Option<Truthy>,
    // Presence tracking makes duplicate geometry fields take the ordinary JSON
    // loader's last-value path, just like duplicate scalar fields already do.
    #[serde(default, borrow)]
    segmentation: Option<&'a serde_json::value::RawValue>,
    #[serde(default, borrow, rename = "keypoints")]
    keypoints: Option<&'a serde_json::value::RawValue>,
    #[serde(default, borrow)]
    num_keypoints: Option<&'a serde_json::value::RawValue>,
}

fn field_present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(d)?;
    Ok(true)
}

// Detection IDs and areas are derived by loadRes; retain only independent values.
// Image and category IDs are 32-bit; once any row's ID does not fit, every
// row's IDs are also kept in a 64-bit side column (see `WideIds`).
#[derive(Clone, Copy)]
struct Row {
    image: i32,
    category: i32,
    score: f64,
}

/// `[image_id, category_id]` for every row, present only when some ID does
/// not fit in 32 bits.
type WideIds = Option<Vec<[i64; 2]>>;

fn row_ids(rows: &[Row], wide: &WideIds, index: usize) -> (i64, i64) {
    match wide {
        Some(ids) => (ids[index][0], ids[index][1]),
        None => (
            i64::from(rows[index].image),
            i64::from(rows[index].category),
        ),
    }
}

struct GroundTruth {
    id: i64,
    area: f64,
    crowd: bool,
    ignore: bool,
}

// Byte ranges refer to the immutable owned snapshot, never borrowed Python data.
// Allocate this column only for files containing pose fields. `(offset, length)`
// pairs, [`NO_SPAN`] when absent; snapshots of 4 GiB or more use the ordinary
// loader for pose files.
#[derive(Clone, Copy)]
struct PoseRanges {
    points: (u32, u32),
    count: (u32, u32),
    /// Non-zero when `parse_record_fast` already verified `points` as a flat
    /// array of this many finite plain-decimal numbers (each `<= 255` bytes,
    /// no exponent), so discarded pose detections need not rescan the span.
    verified_plain_count: u16,
    /// Packed snapshot block, unused for ordinary JSON spans.
    block: u16,
}

const NO_SPAN: (u32, u32) = (u32::MAX, 0);

impl Default for PoseRanges {
    fn default() -> Self {
        PoseRanges {
            points: NO_SPAN,
            count: NO_SPAN,
            verified_plain_count: 0,
            block: 0,
        }
    }
}

impl PoseRanges {
    fn points(&self) -> Option<std::ops::Range<usize>> {
        span_range(self.points)
    }
    fn count(&self) -> Option<std::ops::Range<usize>> {
        span_range(self.count)
    }
}

fn span_range((offset, length): (u32, u32)) -> Option<std::ops::Range<usize>> {
    ((offset, length) != NO_SPAN).then(|| offset as usize..offset as usize + length as usize)
}

/// `(offset, length_and_kind)` of a row's `segmentation` value in the snapshot,
/// or [`NO_SEGMENTATION`] when the field is absent or null.
///
/// The top two bits of the second word encode whether the loader already
/// validated a plain compressed RLE object and recorded its inner `counts`
/// slice directly:
/// - `SEGM_KIND_GENERIC`: full JSON `segmentation` span, parsed in `span_masks`.
/// - `SEGM_KIND_RLE_PLAIN`: inner `counts` string, no escapes.
/// - `SEGM_KIND_RLE_ESCAPED`: inner `counts` string, `\\` escapes only.
type SegmSpan = (u32, u32);
const NO_SEGMENTATION: SegmSpan = (u32::MAX, 0);
const SEGM_LEN_MASK: u32 = (1 << 30) - 1;
const SEGM_KIND_GENERIC: u32 = 0 << 30;
const SEGM_KIND_RLE_PLAIN: u32 = 1 << 30;
const SEGM_KIND_RLE_ESCAPED: u32 = 2 << 30;

type Columns = (
    Vec<Row>,
    WideIds,
    Option<Vec<GroundTruth>>,
    Vec<[f64; 4]>,
    Vec<PoseRanges>,
    Vec<SegmSpan>,
);

/// `(results file, snapshot base address, snapshot below 4 GiB)`. Spans use
/// 32-bit offsets: segmentation spans are skipped for larger snapshots, and
/// pose files take the ordinary loader.
struct Rows(bool, usize, bool);
impl<'de> DeserializeSeed<'de> for Rows {
    type Value = Columns;
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for Rows {
    type Value = Columns;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("bbox annotations")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut columns = ColumnBuilder::new(self.0, self.1, self.2);
        while let Some(record) = seq.next_element::<Record>()? {
            columns.push(record).map_err(serde::de::Error::custom)?;
        }
        Ok(columns.finish())
    }
}

/// Column storage for one annotation array, or one chunk of a result array.
struct ColumnBuilder {
    results: bool,
    /// Snapshot base address for pose and segmentation spans.
    base: usize,
    segm_spans: bool,
    rows: Vec<Row>,
    wide: WideIds,
    ground_truth: Option<Vec<GroundTruth>>,
    boxes: Vec<[f64; 4]>,
    pose: Vec<PoseRanges>,
    segm: Vec<SegmSpan>,
    /// Tracks GT ID uniqueness: stays empty while IDs arrive strictly
    /// increasing (the common COCO case) and populates lazily otherwise.
    ids: HashSet<i64, std::hash::BuildHasherDefault<super::IdHasher>>,
    min_id: i64,
    max_id: i64,
    has_id: bool,
    id_set_active: bool,
}

impl ColumnBuilder {
    fn new(results: bool, base: usize, segm_spans: bool) -> Self {
        ColumnBuilder {
            results,
            base,
            segm_spans,
            rows: Vec::new(),
            wide: None,
            ground_truth: (!results).then(Vec::new),
            boxes: Vec::new(),
            pose: Vec::new(),
            segm: Vec::new(),
            ids: HashSet::default(),
            min_id: i64::MAX,
            max_id: i64::MIN,
            has_id: false,
            id_set_active: false,
        }
    }

    #[inline]
    fn record_gt_id(&mut self, id: i64) -> Result<(), &'static str> {
        if !self.id_set_active {
            if !self.has_id {
                self.min_id = id;
                self.max_id = id;
                self.has_id = true;
                return Ok(());
            }
            if id > self.max_id {
                self.max_id = id;
                return Ok(());
            }
            // Non-increasing ID: populate the hash set from prior GT rows once.
            if let Some(gts) = &self.ground_truth {
                self.ids.reserve(gts.len() + 16);
                for gt in gts {
                    self.ids.insert(gt.id);
                }
            }
            self.id_set_active = true;
        }
        if id < self.min_id {
            self.min_id = id;
        }
        if id > self.max_id {
            self.max_id = id;
        }
        if !self.ids.insert(id) {
            return Err("duplicate GT ids require dictionary indexing");
        }
        Ok(())
    }

    fn push(&mut self, record: Record<'_>) -> Result<(), &'static str> {
        if self.results && record.caption {
            return Err("caption results require caption loading");
        }
        let id = if self.results {
            self.rows.len() as i64 + 1
        } else {
            let id = record.id.ok_or("missing GT id")?;
            self.record_gt_id(id)?;
            id
        };
        if record.keypoints.is_some() || record.num_keypoints.is_some() {
            if !self.segm_spans {
                return Err("pose files of 4 GiB or more require dictionary loading");
            }
            self.pose.resize_with(self.rows.len(), PoseRanges::default);
            let base = self.base;
            let span = |value: Option<&serde_json::value::RawValue>| {
                value.map_or(NO_SPAN, |value| {
                    let text = value.get();
                    ((text.as_ptr() as usize - base) as u32, text.len() as u32)
                })
            };
            self.pose.push(PoseRanges {
                points: span(record.keypoints),
                count: span(record.num_keypoints),
                verified_plain_count: 0,
                block: 0,
            });
        } else if !self.pose.is_empty() {
            self.pose.push(PoseRanges::default());
        }
        if let (true, Some(value)) = (self.segm_spans, record.segmentation) {
            let text = value.get();
            if text.len() > SEGM_LEN_MASK as usize {
                return Err("segmentation span exceeds 1 GiB");
            }
            self.segm.resize(self.rows.len(), NO_SEGMENTATION);
            self.segm.push((
                (text.as_ptr() as usize - self.base) as u32,
                text.len() as u32 | SEGM_KIND_GENERIC,
            ));
        } else if !self.segm.is_empty() {
            self.segm.push(NO_SEGMENTATION);
        }
        let bbox = record.bbox.map(|x| x.0);
        let area = if self.results {
            bbox[2] * bbox[3]
        } else {
            record.area.unwrap_or(bbox[2] * bbox[3])
        };
        let crowd = !self.results
            && match record.iscrowd {
                Some(Crowd::Bool(x)) => x,
                Some(Crowd::Int(x)) => x != 0,
                None => false,
            };
        let ignore = !self.results && record.ignore.is_some_and(|v| v.0);
        self.boxes.push(bbox);
        self.push_row(
            record.image_id,
            record.category_id,
            record.score.unwrap_or(0.0),
        );
        if let Some(fields) = &mut self.ground_truth {
            fields.push(GroundTruth {
                id,
                area,
                crowd,
                ignore,
            });
        }
        Ok(())
    }

    fn push_fast(&mut self, record: FastRecord) -> Result<(), &'static str> {
        let id = if self.results {
            self.rows.len() as i64 + 1
        } else {
            let id = record.id.ok_or("missing GT id")?;
            self.record_gt_id(id)?;
            id
        };
        if record.pose_points != NO_SPAN || record.pose_count != NO_SPAN {
            if !self.segm_spans {
                return Err("pose files of 4 GiB or more require dictionary loading");
            }
            self.pose.resize_with(self.rows.len(), PoseRanges::default);
            self.pose.push(PoseRanges {
                points: record.pose_points,
                count: record.pose_count,
                verified_plain_count: record.pose_verified_count,
                block: 0,
            });
        } else if !self.pose.is_empty() {
            self.pose.push(PoseRanges::default());
        }
        if self.segm_spans && record.segm != NO_SEGMENTATION {
            self.segm.resize(self.rows.len(), NO_SEGMENTATION);
            self.segm.push(record.segm);
        } else if !self.segm.is_empty() {
            self.segm.push(NO_SEGMENTATION);
        }
        let bbox = record.bbox;
        let area = if self.results {
            bbox[2] * bbox[3]
        } else {
            record.area.unwrap_or(bbox[2] * bbox[3])
        };
        let crowd = !self.results && record.crowd;
        let ignore = !self.results && record.ignore;
        self.boxes.push(bbox);
        self.push_row(record.image_id, record.category_id, record.score);
        if let Some(fields) = &mut self.ground_truth {
            fields.push(GroundTruth {
                id,
                area,
                crowd,
                ignore,
            });
        }
        Ok(())
    }

    /// The scalar row shared by file records and array rows.
    fn push_row(&mut self, image_id: i64, category_id: i64, score: f64) {
        let narrow = (i32::try_from(image_id), i32::try_from(category_id));
        if let (None, (Ok(image), Ok(category))) = (&self.wide, narrow) {
            self.rows.push(Row {
                image,
                category,
                score,
            });
        } else {
            if self.wide.is_none() {
                let widened = (0..self.rows.len())
                    .map(|i| {
                        let (image, category) = row_ids(&self.rows, &None, i);
                        [image, category]
                    })
                    .collect();
                self.wide = Some(widened);
            }
            self.wide.as_mut().unwrap().push([image_id, category_id]);
            self.rows.push(Row {
                image: 0,
                category: 0,
                score,
            });
        }
    }

    fn reserve(&mut self, records: usize) {
        self.rows.reserve(records);
        self.boxes.reserve(records);
        if let Some(ids) = &mut self.wide {
            ids.reserve(records);
        }
        if let Some(gt) = &mut self.ground_truth {
            gt.reserve(records);
        }
        if !self.pose.is_empty() {
            self.pose.reserve(records);
        }
        if !self.segm.is_empty() {
            self.segm.reserve(records);
        }
    }

    fn finish(mut self) -> Columns {
        self.rows.shrink_to_fit();
        if let Some(ids) = &mut self.wide {
            ids.shrink_to_fit();
        }
        self.boxes.shrink_to_fit();
        if let Some(fields) = &mut self.ground_truth {
            fields.shrink_to_fit();
        }
        self.pose.shrink_to_fit();
        self.segm.shrink_to_fit();
        (
            self.rows,
            self.wide,
            self.ground_truth,
            self.boxes,
            self.pose,
            self.segm,
        )
    }
}

/// Record parsed by [`parse_record_fast`] without allocating.
struct FastRecord {
    id: Option<i64>,
    image_id: i64,
    category_id: i64,
    bbox: [f64; 4],
    area: Option<f64>,
    score: f64,
    crowd: bool,
    ignore: bool,
    segm: SegmSpan,
    pose_points: (u32, u32),
    pose_count: (u32, u32),
    pose_verified_count: u16,
}

#[inline(always)]
fn is_json_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\n' | b'\r' | b'\t')
}

#[inline(always)]
fn skip_whitespace(raw: &[u8], mut position: usize) -> usize {
    let len = raw.len();
    while position < len && is_json_whitespace(raw[position]) {
        position += 1;
    }
    position
}

/// Strict JSON `i64` parser (rejects floats, leading zeros, `-0`, and overflow).
#[inline]
fn parse_i64_fast(raw: &[u8], mut p: usize) -> Option<(i64, usize)> {
    let len = raw.len();
    if p >= len {
        return None;
    }
    let neg = raw[p] == b'-';
    if neg {
        p += 1;
        if p >= len {
            return None;
        }
    }
    let b0 = raw[p];
    if !b0.is_ascii_digit() {
        return None;
    }
    if b0 == b'0' {
        p += 1;
        if neg {
            return None;
        }
        if p < len && matches!(raw[p], b'0'..=b'9' | b'.' | b'e' | b'E') {
            return None;
        }
        return Some((0, p));
    }
    let mut val: u64 = u64::from(b0 - b'0');
    let mut digits = 1usize;
    p += 1;
    while p < len {
        let d = raw[p].wrapping_sub(b'0');
        if d < 10 {
            digits += 1;
            if digits > 19 {
                return None;
            }
            val = val.checked_mul(10)?.checked_add(u64::from(d))?;
            p += 1;
        } else if matches!(raw[p], b'.' | b'e' | b'E') {
            return None;
        } else {
            break;
        }
    }
    let signed = if neg {
        if val > (i64::MAX as u64) + 1 {
            return None;
        }
        (0u64.wrapping_sub(val)) as i64
    } else {
        i64::try_from(val).ok()?
    };
    Some((signed, p))
}

/// Scan an RLE JSON string starting at its opening `"` using an 8-byte SWAR
/// loop. Accepts printable ASCII bytes and `\\` escape pairs only; returns
/// `(inner_start, inner_len, escaped, next_pos_after_quote)` or `None`.
#[inline]
fn scan_rle_string_swar(raw: &[u8], quote_pos: usize) -> Option<(usize, usize, bool, usize)> {
    let len = raw.len();
    if raw.get(quote_pos) != Some(&b'"') {
        return None;
    }
    let start = quote_pos + 1;
    let mut i = start;
    let mut escaped = false;
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    const SPACE_SPLAT: u64 = 0x20 * LO;
    const QUOTE_SPLAT: u64 = (b'"' as u64) * LO;
    const BS_SPLAT: u64 = (b'\\' as u64) * LO;
    while i < len {
        #[cfg(target_arch = "x86_64")]
        while i + 16 <= len {
            // SAFETY: x86-64 includes SSE2 and the 16-byte load is in bounds.
            // The signed comparison also catches every non-ASCII byte.
            let special = unsafe {
                use std::arch::x86_64::*;
                let v = _mm_loadu_si128(raw.as_ptr().add(i).cast());
                let invalid = _mm_cmplt_epi8(v, _mm_set1_epi8(32));
                let quote = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'"' as i8));
                let slash = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8));
                _mm_movemask_epi8(_mm_or_si128(invalid, _mm_or_si128(quote, slash)))
            };
            if special != 0 {
                i += special.trailing_zeros() as usize;
                break;
            }
            i += 16;
        }
        while i + 8 <= len {
            let w = u64::from_ne_bytes(raw[i..i + 8].try_into().unwrap());
            let ctrl_or_non_ascii = (w | w.wrapping_sub(SPACE_SPLAT)) & HI;
            let q = w ^ QUOTE_SPLAT;
            let has_quote = q.wrapping_sub(LO) & !q & HI;
            let bs = w ^ BS_SPLAT;
            let has_bs = bs.wrapping_sub(LO) & !bs & HI;
            if (ctrl_or_non_ascii | has_quote | has_bs) == 0 {
                i += 8;
                continue;
            }
            break;
        }
        if i >= len {
            return None;
        }
        let b = raw[i];
        if b == b'"' {
            return Some((start, i - start, escaped, i + 1));
        }
        if b == b'\\' {
            if raw.get(i + 1) != Some(&b'\\') {
                return None;
            }
            escaped = true;
            i += 2;
            continue;
        }
        if b < 0x20 || b >= 0x80 {
            return None;
        }
        i += 1;
    }
    None
}

/// Validate one RFC 8259 JSON number at `raw[start..]`, returning
/// `(end, is_plain_short)` where `is_plain_short` is true iff the token has no
/// exponent and is at most 255 bytes (so it is guaranteed to parse as a finite
/// `f64`).
#[inline]
fn scan_json_number_rfc8259_checked(raw: &[u8], start: usize) -> Option<(usize, bool)> {
    let len = raw.len();
    let mut p = start;
    if p >= len {
        return None;
    }
    if raw[p] == b'-' {
        p += 1;
        if p >= len {
            return None;
        }
    }
    match raw[p] {
        b'0' => {
            p += 1;
            if p < len && raw[p].is_ascii_digit() {
                return None;
            }
        }
        b'1'..=b'9' => {
            p += 1;
            while p < len && raw[p].is_ascii_digit() {
                p += 1;
            }
        }
        _ => return None,
    }
    if p < len && raw[p] == b'.' {
        p += 1;
        let frac_start = p;
        while len - p >= 8 {
            let w = u64::from_le_bytes(raw[p..p + 8].try_into().unwrap());
            if super::pose_numbers::all_8_ascii_digits(w) {
                p += 8;
            } else {
                break;
            }
        }
        while p < len && raw[p].is_ascii_digit() {
            p += 1;
        }
        if p == frac_start {
            return None;
        }
    }
    let mut has_exp = false;
    if p < len && (raw[p] == b'e' || raw[p] == b'E') {
        has_exp = true;
        p += 1;
        if p < len && (raw[p] == b'+' || raw[p] == b'-') {
            p += 1;
        }
        let exp_start = p;
        while p < len && raw[p].is_ascii_digit() {
            p += 1;
        }
        if p == exp_start {
            return None;
        }
    }
    Some((p, !has_exp && p - start <= 255))
}

#[inline]
fn scan_json_number_rfc8259(raw: &[u8], start: usize) -> Option<usize> {
    scan_json_number_rfc8259_checked(raw, start).map(|(end, _)| end)
}

/// Validate a flat JSON array of RFC 8259 numbers `[n0, n1, ...]`, returning
/// `(pos_after_closing_bracket, verified_plain_count)` where the count is
/// non-zero iff every element is a plain decimal of `<= 255` bytes (guaranteed
/// finite `f64`) and the count fits in `1..=u16::MAX`.
fn scan_number_array_checked(raw: &[u8], start: usize) -> Option<(usize, u16)> {
    if raw.get(start) != Some(&b'[') {
        return None;
    }
    if let Some(res) = super::pose_numbers::scan_plain_number_array_simd(raw, start) {
        return Some(res);
    }
    let len = raw.len();
    let mut p = skip_whitespace(raw, start + 1);
    if raw.get(p) == Some(&b']') {
        return Some((p + 1, 0));
    }
    let mut count = 0usize;
    let mut all_plain_short = true;
    loop {
        let (next, plain_short) = scan_json_number_rfc8259_checked(raw, p)?;
        all_plain_short &= plain_short;
        count += 1;
        p = next;
        if p < len {
            let b = raw[p];
            if b == b',' {
                p += 1;
                if p < len && raw[p] == b' ' {
                    p += 1;
                    if p < len && matches!(raw[p], b'0'..=b'9' | b'-') {
                        continue;
                    }
                }
                p = skip_whitespace(raw, p);
                continue;
            }
            if b == b']' {
                let verified = if all_plain_short && count <= u16::MAX as usize {
                    count as u16
                } else {
                    0
                };
                return Some((p + 1, verified));
            }
        }
        p = skip_whitespace(raw, p);
        match raw.get(p) {
            Some(b',') => p = skip_whitespace(raw, p + 1),
            Some(b']') => {
                let verified = if all_plain_short && count <= u16::MAX as usize {
                    count as u16
                } else {
                    0
                };
                return Some((p + 1, verified));
            }
            _ => return None,
        }
    }
}

fn scan_number_array(raw: &[u8], start: usize) -> Option<usize> {
    scan_number_array_checked(raw, start).map(|(end, _)| end)
}

/// Validate a JSON polygon array `[[n, ...], ...]`, returning the position
/// immediately after the outer `]`.
fn scan_polygon_array(raw: &[u8], start: usize) -> Option<usize> {
    if raw.get(start) != Some(&b'[') {
        return None;
    }
    let mut p = skip_whitespace(raw, start + 1);
    if raw.get(p) == Some(&b']') {
        return Some(p + 1);
    }
    loop {
        p = scan_number_array(raw, p)?;
        p = skip_whitespace(raw, p);
        match raw.get(p) {
            Some(b',') => p = skip_whitespace(raw, p + 1),
            Some(b']') => return Some(p + 1),
            _ => return None,
        }
    }
}

/// Scan an unescaped ASCII object key starting at its opening `"`, returning
/// `(key_bytes, pos_after_closing_quote)` or `None`.
#[inline]
fn scan_ascii_key(raw: &[u8], quote_pos: usize) -> Option<(&[u8], usize)> {
    if raw.get(quote_pos) != Some(&b'"') {
        return None;
    }
    let k_start = quote_pos + 1;
    let mut k_end = k_start;
    while k_end < raw.len() {
        let b = raw[k_end];
        if b == b'"' {
            return Some((&raw[k_start..k_end], k_end + 1));
        }
        if b == b'\\' || b < 0x20 || b >= 0x80 {
            return None;
        }
        k_end += 1;
    }
    None
}

/// Scan a plain `{"size": [h, w], "counts": "..."}` segmentation value at
/// `raw[start..]`. Returns `(SegmSpan, next_pos_after_brace)` on success or
/// `None` for uncompressed RLEs, other escapes, duplicate keys, or unknown
/// fields.
fn scan_rle_object_at(
    raw: &[u8],
    start: usize,
    base: usize,
    segm_spans: bool,
) -> Option<(SegmSpan, usize)> {
    if raw.get(start) != Some(&b'{') {
        return None;
    }
    let mut p = skip_whitespace(raw, start + 1);
    let mut counts: Option<SegmSpan> = None;
    let mut seen_size = false;
    loop {
        if raw.get(p) == Some(&b'}') {
            return Some((counts?, p + 1));
        }
        let (key, next_p) = scan_ascii_key(raw, p)?;
        p = skip_whitespace(raw, next_p);
        if raw.get(p) != Some(&b':') {
            return None;
        }
        p = skip_whitespace(raw, p + 1);
        match key {
            b"counts" => {
                if counts.is_some() {
                    return None;
                }
                let (inner_start, inner_len, escaped, next) = scan_rle_string_swar(raw, p)?;
                if segm_spans {
                    if inner_len > SEGM_LEN_MASK as usize {
                        return None;
                    }
                    let off = (raw[inner_start..].as_ptr() as usize - base) as u32;
                    let kind = if escaped {
                        SEGM_KIND_RLE_ESCAPED
                    } else {
                        SEGM_KIND_RLE_PLAIN
                    };
                    counts = Some((off, inner_len as u32 | kind));
                } else {
                    counts = Some(NO_SEGMENTATION);
                }
                p = next;
            }
            b"size" => {
                if seen_size || raw.get(p) != Some(&b'[') {
                    return None;
                }
                seen_size = true;
                p = skip_whitespace(raw, p + 1);
                let d0 = p;
                while raw.get(p).is_some_and(u8::is_ascii_digit) {
                    p += 1;
                }
                if p == d0 || (p - d0 > 1 && raw[d0] == b'0') {
                    return None;
                }
                p = skip_whitespace(raw, p);
                if raw.get(p) != Some(&b',') {
                    return None;
                }
                p = skip_whitespace(raw, p + 1);
                let d1 = p;
                while raw.get(p).is_some_and(u8::is_ascii_digit) {
                    p += 1;
                }
                if p == d1 || (p - d1 > 1 && raw[d1] == b'0') {
                    return None;
                }
                p = skip_whitespace(raw, p);
                if raw.get(p) != Some(&b']') {
                    return None;
                }
                p += 1;
            }
            _ => return None,
        }
        p = skip_whitespace(raw, p);
        match raw.get(p) {
            Some(b',') => {
                p = skip_whitespace(raw, p + 1);
                if raw.get(p) == Some(&b'}') {
                    return None;
                }
            }
            Some(b'}') => {}
            _ => return None,
        }
    }
}

/// Parse a finite JSON `f64` at `raw[p..]`, using Clinger's exact fast path
/// and falling back to RFC 8259 validation + `str::parse::<f64>()` for
/// 17-digit decimals (common in COCO `area` and detector `score`) and
/// scientific notation. When `bbox_int_bound` is true, pure integers above
/// `2^53` return `None` so `serde_json` (`BboxNumber`) rejects them identically.
#[inline]
fn parse_record_f64(raw: &[u8], p: usize, bbox_int_bound: bool) -> Option<(f64, usize)> {
    if let Some(v) = super::pose_numbers::scan_clinger_at(raw, p) {
        return Some(v);
    }
    let end = scan_json_number_rfc8259(raw, p)?;
    let tok = &raw[p..end];
    if bbox_int_bound && !tok.iter().any(|&b| matches!(b, b'.' | b'e' | b'E')) {
        return None;
    }
    let text = std::str::from_utf8(tok).ok()?;
    let val = text.parse::<f64>().ok().filter(|v| v.is_finite())?;
    Some((val, end))
}

/// Skip a strictly validated simple scalar value for a harmless unknown key
/// (such as `"file_name": "000000397133.jpg"` written by detector exporters).
/// Anything complex (escaped/non-ASCII strings, arrays, objects, exponents)
/// returns `None` so `serde_json` parses the record.
#[inline]
fn skip_simple_unknown_value(raw: &[u8], p: usize) -> Option<usize> {
    match raw.get(p)? {
        b'"' => {
            let mut i = p + 1;
            let len = raw.len();
            const HI: u64 = 0x8080_8080_8080_8080;
            const LO: u64 = 0x0101_0101_0101_0101;
            while len - i >= 8 {
                let w = u64::from_le_bytes(raw[i..i + 8].try_into().unwrap());
                let ctrl_or_non_ascii = (w | w.wrapping_sub(0x2020_2020_2020_2020)) & HI;
                let q = w ^ 0x2222_2222_2222_2222;
                let has_q = q.wrapping_sub(LO) & !q & HI;
                let bs = w ^ 0x5c5c_5c5c_5c5c_5c5c;
                let has_bs = bs.wrapping_sub(LO) & !bs & HI;
                if (ctrl_or_non_ascii | has_q | has_bs) == 0 {
                    i += 8;
                } else {
                    break;
                }
            }
            while i < len {
                let b = raw[i];
                if b == b'"' {
                    return Some(i + 1);
                }
                if b == b'\\' || b < 0x20 || b >= 0x80 {
                    return None;
                }
                i += 1;
            }
            None
        }
        b't' if raw[p..].starts_with(b"true") => Some(p + 4),
        b'f' if raw[p..].starts_with(b"false") => Some(p + 5),
        b'n' if raw[p..].starts_with(b"null") => Some(p + 4),
        b'-' | b'0'..=b'9' => super::pose_numbers::scan_clinger_at(raw, p).map(|(_, next)| next),
        _ => None,
    }
}

/// Common output of json.dump on detector records. Compare complete byte
/// strings so no key, colon, separator, or closing bracket goes unchecked.
/// Any other order, whitespace or value falls back to the full parser.
#[inline]
fn prediction_prefix(raw: &[u8], start: usize) -> Option<([f64; 4], i64, i64, f64, usize)> {
    #[inline(always)]
    fn literal(raw: &[u8], pos: usize, expected: &[u8]) -> Option<usize> {
        raw.get(pos..)?
            .starts_with(expected)
            .then_some(pos + expected.len())
    }
    let p = literal(raw, start, b"{\"image_id\": ")?;
    let (image, mut p) = parse_i64_fast(raw, p)?;
    if let Some(next) = literal(raw, p, b", \"file_name\": ") {
        p = skip_simple_unknown_value(raw, next)?;
    }
    let p = literal(raw, p, b", \"category_id\": ")?;
    let (category, p) = parse_i64_fast(raw, p)?;
    let mut p = literal(raw, p, b", \"bbox\": [")?;
    let mut bbox = [0.; 4];
    for (i, slot) in bbox.iter_mut().enumerate() {
        if i != 0 {
            p = literal(raw, p, b", ")?;
        }
        (*slot, p) = super::pose_numbers::short_decimal(raw, p)
            .or_else(|| parse_record_f64(raw, p, true))?;
    }
    let p = literal(raw, p, b"], \"score\": ")?;
    let (score, p) =
        super::pose_numbers::short_decimal(raw, p).or_else(|| parse_record_f64(raw, p, false))?;
    Some((bbox, image, category, score, p))
}

/// Fast, strict, allocation-free parser for one standard COCO annotation or
/// result object at `raw[start..]`.
///
/// Enforces the exact field set, integer bounds, float_roundtrip exactness,
/// and RFC 8259 JSON syntax of [`Record`]. Anything outside the standard shape
/// (duplicate known keys, `caption`, nulls on known fields, complex unknown
/// fields, uncompressed RLEs, malformed syntax) returns `None` so the caller
/// parses that single record with `serde_json` and preserves its exact
/// behavior and error.
fn parse_record_fast(
    raw: &[u8],
    start: usize,
    base: usize,
    results: bool,
    segm_spans: bool,
) -> Option<(FastRecord, usize)> {
    const F_ID: u16 = 1 << 0;
    const F_IMAGE: u16 = 1 << 1;
    const F_CAT: u16 = 1 << 2;
    const F_BBOX: u16 = 1 << 3;
    const F_AREA: u16 = 1 << 4;
    const F_SCORE: u16 = 1 << 5;
    const F_CROWD: u16 = 1 << 6;
    const F_SEGM: u16 = 1 << 7;
    const F_KPTS: u16 = 1 << 8;
    const F_NKPT: u16 = 1 << 9;
    const F_IGNORE: u16 = 1 << 10;

    if raw.get(start) != Some(&b'{') {
        return None;
    }
    let mut p = skip_whitespace(raw, start + 1);
    let mut seen = 0u16;
    let mut rec = FastRecord {
        id: None,
        image_id: 0,
        category_id: 0,
        bbox: [0.0; 4],
        area: None,
        score: 0.0,
        crowd: false,
        ignore: false,
        segm: NO_SEGMENTATION,
        pose_points: NO_SPAN,
        pose_count: NO_SPAN,
        pose_verified_count: 0,
    };

    if results {
        if let Some((bbox, image, category, score, end)) = prediction_prefix(raw, start) {
            rec.image_id = image;
            rec.category_id = category;
            rec.score = score;
            rec.bbox = bbox;
            seen = F_IMAGE | F_CAT | F_BBOX | F_SCORE;
            match raw.get(end)? {
                b'}' => return Some((rec, end + 1)),
                b',' => {
                    p = skip_whitespace(raw, end + 1);
                    if raw.get(p) == Some(&b'}') {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }

    loop {
        if raw.get(p) == Some(&b'}') {
            let required = if results {
                F_IMAGE | F_CAT | F_BBOX
            } else {
                F_ID | F_IMAGE | F_CAT | F_BBOX
            };
            return ((seen & required) == required).then_some((rec, p + 1));
        }
        let (key, next_p) = scan_ascii_key(raw, p)?;
        p = skip_whitespace(raw, next_p);
        if raw.get(p) != Some(&b':') {
            return None;
        }
        p = skip_whitespace(raw, p + 1);

        match key {
            b"image_id" => {
                if seen & F_IMAGE != 0 {
                    return None;
                }
                let (v, next) = parse_i64_fast(raw, p)?;
                rec.image_id = v;
                seen |= F_IMAGE;
                p = next;
            }
            b"category_id" => {
                if seen & F_CAT != 0 {
                    return None;
                }
                let (v, next) = parse_i64_fast(raw, p)?;
                rec.category_id = v;
                seen |= F_CAT;
                p = next;
            }
            b"bbox" => {
                if seen & F_BBOX != 0 || raw.get(p) != Some(&b'[') {
                    return None;
                }
                p = skip_whitespace(raw, p + 1);
                for slot in 0..4 {
                    let (v, next) = parse_record_f64(raw, p, true)?;
                    rec.bbox[slot] = v;
                    p = skip_whitespace(raw, next);
                    if slot < 3 {
                        if raw.get(p) != Some(&b',') {
                            return None;
                        }
                        p = skip_whitespace(raw, p + 1);
                    } else {
                        if raw.get(p) != Some(&b']') {
                            return None;
                        }
                        p += 1;
                    }
                }
                seen |= F_BBOX;
            }
            b"score" => {
                if seen & F_SCORE != 0 {
                    return None;
                }
                let (v, next) = parse_record_f64(raw, p, false)?;
                rec.score = v;
                seen |= F_SCORE;
                p = next;
            }
            b"segmentation" => {
                if seen & F_SEGM != 0 {
                    return None;
                }
                match raw.get(p) {
                    Some(b'{') => {
                        let (span, next) = scan_rle_object_at(raw, p, base, segm_spans)?;
                        rec.segm = span;
                        p = next;
                    }
                    Some(b'[') => {
                        let next = scan_polygon_array(raw, p)?;
                        if segm_spans {
                            let slen = next - p;
                            if slen > SEGM_LEN_MASK as usize {
                                return None;
                            }
                            let off = (raw[p..].as_ptr() as usize - base) as u32;
                            rec.segm = (off, slen as u32 | SEGM_KIND_GENERIC);
                        }
                        p = next;
                    }
                    _ => return None,
                }
                seen |= F_SEGM;
            }
            b"keypoints" => {
                if seen & F_KPTS != 0 || !segm_spans {
                    return None;
                }
                let (next, verified) = scan_number_array_checked(raw, p)?;
                let off = (raw[p..].as_ptr() as usize - base) as u32;
                rec.pose_points = (off, (next - p) as u32);
                rec.pose_verified_count = verified;
                seen |= F_KPTS;
                p = next;
            }
            b"num_keypoints" => {
                if seen & F_NKPT != 0 || !segm_spans {
                    return None;
                }
                let v_start = p;
                let next = if raw[p..].starts_with(b"true") {
                    p + 4
                } else if raw[p..].starts_with(b"false") {
                    p + 5
                } else {
                    parse_i64_fast(raw, p)?.1
                };
                let off = (raw[v_start..].as_ptr() as usize - base) as u32;
                rec.pose_count = (off, (next - v_start) as u32);
                seen |= F_NKPT;
                p = next;
            }
            b"id" => {
                if seen & F_ID != 0 {
                    return None;
                }
                let (v, next) = parse_i64_fast(raw, p)?;
                rec.id = Some(v);
                seen |= F_ID;
                p = next;
            }
            b"area" => {
                if seen & F_AREA != 0 {
                    return None;
                }
                let (v, next) = parse_record_f64(raw, p, false)?;
                rec.area = Some(v);
                seen |= F_AREA;
                p = next;
            }
            b"iscrowd" => {
                if seen & F_CROWD != 0 {
                    return None;
                }
                if raw[p..].starts_with(b"true") {
                    rec.crowd = true;
                    p += 4;
                } else if raw[p..].starts_with(b"false") {
                    rec.crowd = false;
                    p += 5;
                } else {
                    let (v, next) = parse_i64_fast(raw, p)?;
                    rec.crowd = v != 0;
                    p = next;
                }
                seen |= F_CROWD;
            }
            b"ignore" => {
                if seen & F_IGNORE != 0 {
                    return None;
                }
                if raw[p..].starts_with(b"true") {
                    rec.ignore = true;
                    p += 4;
                } else if raw[p..].starts_with(b"false") {
                    rec.ignore = false;
                    p += 5;
                } else {
                    let (v, next) = parse_i64_fast(raw, p)?;
                    rec.ignore = v != 0;
                    p = next;
                }
                seen |= F_IGNORE;
            }
            b"caption" => return None,
            _ => {
                p = skip_simple_unknown_value(raw, p)?;
            }
        }

        p = skip_whitespace(raw, p);
        match raw.get(p) {
            Some(b',') => {
                p = skip_whitespace(raw, p + 1);
                if raw.get(p) == Some(&b'}') {
                    return None;
                }
            }
            Some(b'}') => {}
            _ => return None,
        }
    }
}

/// Result or GT annotation arrays at least this large are parsed in parallel chunks.
const PARALLEL_RESULTS_BYTES: usize = 1 << 22;

/// Parse a top-level result array using [`parse_record_fast`] (in parallel when
/// large enough and multi-threaded, or sequentially on one thread / small files),
/// returning `None` to fall back to the ordinary `serde_json` parser.
fn fast_results(raw: &[u8], segm_spans: bool) -> Option<Columns> {
    let mut first = skip_whitespace(raw, 0);
    if raw.get(first) != Some(&b'[') {
        return None;
    }
    first = skip_whitespace(raw, first + 1);
    if raw.get(first) == Some(&b']') {
        return (skip_whitespace(raw, first + 1) == raw.len())
            .then(|| ColumnBuilder::new(true, raw.as_ptr() as usize, segm_spans).finish());
    }
    if raw.get(first) != Some(&b'{') {
        return None;
    }
    let (columns, end_pos) = parse_array_slice(raw, first, raw.len(), true, segm_spans)?;
    (skip_whitespace(raw, end_pos) == raw.len()).then_some(columns)
}

/// Parse an annotation array whose first `{` sits at `first` and whose closing
/// `]` lies before `limit`. Returns `(Columns, pos_after_closing_bracket)`.
fn parse_array_slice(
    raw: &[u8],
    first: usize,
    limit: usize,
    results: bool,
    segm_spans: bool,
) -> Option<(Columns, usize)> {
    let base = raw.as_ptr() as usize;
    let threads = rayon::current_num_threads();
    let span_len = limit.saturating_sub(first);
    if span_len >= PARALLEL_RESULTS_BYTES && threads >= 2 {
        let chunks = threads * 4;
        let mut starts = vec![first];
        for chunk in 1..chunks {
            let target = first + span_len / chunks * chunk;
            if let Some(start) = candidate_record_start(&raw[..limit], target.max(first + 1)) {
                if start > *starts.last().unwrap() {
                    starts.push(start);
                }
            }
        }
        if starts.len() > 1 {
            let parts: Vec<Option<(ColumnBuilder, usize)>> = (0..starts.len())
                .into_par_iter()
                .map(|i| {
                    parse_record_chunk(
                        raw,
                        starts[i],
                        starts.get(i + 1).copied(),
                        limit,
                        base,
                        results,
                        segm_spans,
                    )
                })
                .collect();
            if let Some(parts) = parts.into_iter().collect::<Option<Vec<_>>>() {
                let end_pos = parts.last()?.1;
                let builders: Vec<ColumnBuilder> = parts.into_iter().map(|(b, _)| b).collect();
                if !results && !gt_chunks_have_unique_ids(&builders) {
                    return None;
                }
                return Some((concatenate(builders, results, base, segm_spans), end_pos));
            }
            // A candidate split may have landed inside a string or a duplicate
            // GT ID aborted a chunk; retry sequentially with the fast parser
            // before falling back to full serde deserialization.
        }
    }
    let (builder, end_pos) = parse_record_chunk(raw, first, None, limit, base, results, segm_spans)?;
    Some((builder.finish(), end_pos))
}

/// Verify that no GT annotation ID repeats across parallel chunks.
fn gt_chunks_have_unique_ids(parts: &[ColumnBuilder]) -> bool {
    // Fast path: strictly increasing GT IDs across chunks (standard COCO).
    let mut monotonic = true;
    let mut prev_max = i64::MIN;
    let mut have_prev = false;
    for part in parts {
        if !part.has_id {
            continue;
        }
        if part.id_set_active || (have_prev && part.min_id <= prev_max) {
            monotonic = false;
            break;
        }
        prev_max = part.max_id;
        have_prev = true;
    }
    if monotonic {
        return true;
    }
    let total: usize = parts.iter().map(|p| p.rows.len()).sum();
    let mut seen: HashSet<i64, std::hash::BuildHasherDefault<super::IdHasher>> =
        HashSet::with_capacity_and_hasher(total, Default::default());
    for part in parts {
        if let Some(gts) = &part.ground_truth {
            for gt in gts {
                if !seen.insert(gt.id) {
                    return false;
                }
            }
        }
    }
    true
}

/// The first `{` at or after `from` that follows `}`, `,` and JSON whitespace.
fn candidate_record_start(raw: &[u8], from: usize) -> Option<usize> {
    let mut position = from;
    loop {
        position += raw.get(position..)?.iter().position(|&b| b == b'}')? + 1;
        let comma = skip_whitespace(raw, position);
        if raw.get(comma) == Some(&b',') {
            let next = skip_whitespace(raw, comma + 1);
            if raw.get(next) == Some(&b'{') {
                return Some(next);
            }
        }
    }
}

/// Records from `start` up to exactly `end` (the next chunk's start), or to
/// the closing `]` (before `limit`) for the last chunk.
fn parse_record_chunk(
    raw: &[u8],
    start: usize,
    end: Option<usize>,
    limit: usize,
    base: usize,
    results: bool,
    segm_spans: bool,
) -> Option<(ColumnBuilder, usize)> {
    let mut columns = ColumnBuilder::new(results, base, segm_spans);
    let mut position = start;
    let bound = end.unwrap_or(limit);
    let slice = raw.get(..limit)?;
    let mut use_fast = true;
    let mut fast_misses = 0u8;
    loop {
        if use_fast {
            if let Some((fast_rec, next_pos)) =
                parse_record_fast(slice, position, base, results, segm_spans)
            {
                columns.push_fast(fast_rec).ok()?;
                position = next_pos;
                fast_misses = 0;
            } else {
                fast_misses += 1;
                if fast_misses >= 4 {
                    // Input uses an unsupported schema on every row; stay on
                    // serde for the rest of this chunk instead of double-parsing.
                    use_fast = false;
                }
                let tail = slice.get(position..)?;
                let mut stream = serde_json::Deserializer::from_slice(tail).into_iter::<Record>();
                let record = stream.next()?.ok()?;
                position += stream.byte_offset();
                columns.push(record).ok()?;
            }
        } else {
            let tail = slice.get(position..)?;
            let mut stream = serde_json::Deserializer::from_slice(tail).into_iter::<Record>();
            let record = stream.next()?.ok()?;
            position += stream.byte_offset();
            columns.push(record).ok()?;
        }
        if columns.rows.len() == 1 {
            // Reserve for the chunk's estimated record count, so the columns
            // do not reallocate (and briefly double) while growing.
            let chunk = bound.saturating_sub(start);
            let first = (position - start).max(1);
            columns.reserve(chunk / first + chunk / first / 8 + 16);
        }
        position = skip_whitespace(slice, position);
        match slice.get(position) {
            Some(b',') => {
                position = skip_whitespace(slice, position + 1);
                if let Some(end) = end {
                    if position >= end {
                        return (position == end).then_some((columns, position));
                    }
                }
            }
            Some(b']') if end.is_none() => {
                return Some((columns, position + 1));
            }
            _ => return None,
        }
    }
}

/// Join chunk columns in order, as one sequential parse would have built them.
fn concatenate(
    parts: Vec<ColumnBuilder>,
    results: bool,
    base: usize,
    segm_spans: bool,
) -> Columns {
    let total: usize = parts.iter().map(|part| part.rows.len()).sum();
    let any_pose = parts.iter().any(|part| !part.pose.is_empty());
    let any_wide = parts.iter().any(|part| part.wide.is_some());
    let any_segm = parts.iter().any(|part| !part.segm.is_empty());
    let mut out = ColumnBuilder::new(results, base, segm_spans);
    out.rows.reserve_exact(total);
    out.boxes.reserve_exact(total);
    if let Some(gt) = &mut out.ground_truth {
        gt.reserve_exact(total);
    }
    if any_wide {
        out.wide = Some(Vec::with_capacity(total));
    }
    if any_pose {
        out.pose.reserve_exact(total);
    }
    if any_segm {
        out.segm.reserve_exact(total);
    }
    for part in parts {
        let n = part.rows.len();
        if let Some(ids) = &mut out.wide {
            ids.extend((0..n).map(|i| {
                let (image, category) = row_ids(&part.rows, &part.wide, i);
                [image, category]
            }));
        }
        out.rows.extend(part.rows);
        out.boxes.extend(part.boxes);
        if let (Some(dst), Some(src)) = (&mut out.ground_truth, part.ground_truth) {
            dst.extend(src);
        }
        if any_pose {
            if part.pose.is_empty() {
                out.pose
                    .resize_with(out.pose.len() + n, PoseRanges::default);
            } else {
                out.pose.extend(part.pose);
            }
        }
        if any_segm {
            if part.segm.is_empty() {
                out.segm.resize(out.segm.len() + n, NO_SEGMENTATION);
            } else {
                out.segm.extend(part.segm);
            }
        }
    }
    out.finish()
}

/// Find the exclusive end offset of one JSON value starting at `raw[start..]`.
/// Used to locate top-level fields (both `"annotations"` and metadata fields
/// passed to `serde_json` + `json::Builder`). Rejects nesting deeper than
/// `MAX_VALUE_DEPTH` so the fast path never accepts deeper nesting than
/// `serde_json`'s whole-document recursion limit (128).
fn scan_json_value_end(raw: &[u8], start: usize) -> Option<usize> {
    const MAX_VALUE_DEPTH: usize = 120;
    let len = raw.len();
    let b0 = *raw.get(start)?;
    match b0 {
        b'{' | b'[' => {
            let mut p = start + 1;
            let mut depth = 1usize;
            while p < len {
                match raw[p] {
                    b'"' => {
                        p += 1;
                        while p < len {
                            let b = raw[p];
                            if b == b'\\' {
                                p += 2;
                            } else if b == b'"' {
                                p += 1;
                                break;
                            } else {
                                p += 1;
                            }
                        }
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        if depth > MAX_VALUE_DEPTH {
                            return None;
                        }
                        p += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        p += 1;
                        if depth == 0 {
                            return Some(p);
                        }
                    }
                    _ => p += 1,
                }
            }
            None
        }
        b'"' => {
            let mut p = start + 1;
            while p < len {
                let b = raw[p];
                if b == b'\\' {
                    p += 2;
                } else if b == b'"' {
                    return Some(p + 1);
                } else {
                    p += 1;
                }
            }
            None
        }
        _ => {
            let mut p = start + 1;
            while p < len && !matches!(raw[p], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                p += 1;
            }
            Some(p)
        }
    }
}

/// Fast top-level GT COCO file parser: scans top-level key/value ranges first,
/// parses `"annotations"` via [`parse_array_slice`] while the GIL is released,
/// and only constructs Python metadata dicts (preserving top-level key order)
/// once annotations succeed. Falls back to [`Dataset`] on anything unusual.
fn fast_gt_dataset(
    py: Python<'_>,
    raw: &[u8],
    segm_spans: bool,
) -> Option<(Py<PyDict>, Columns)> {
    let mut p = skip_whitespace(raw, 0);
    if raw.get(p) != Some(&b'{') {
        return None;
    }
    p = skip_whitespace(raw, p + 1);
    let mut fields: Vec<(&str, usize, usize, bool)> = Vec::new();
    let mut columns: Option<Columns> = None;
    loop {
        if raw.get(p) == Some(&b'}') {
            if skip_whitespace(raw, p + 1) != raw.len() {
                return None;
            }
            break;
        }
        let (key_bytes, next_p) = scan_ascii_key(raw, p)?;
        let key = std::str::from_utf8(key_bytes).ok()?;
        p = skip_whitespace(raw, next_p);
        if raw.get(p) != Some(&b':') {
            return None;
        }
        p = skip_whitespace(raw, p + 1);
        let is_ann = key_bytes == b"annotations";
        let val_end = if is_ann {
            if columns.is_some() || raw.get(p) != Some(&b'[') {
                return None;
            }
            // Parse `"annotations"` directly (in parallel when large and
            // multi-threaded, otherwise single-pass) without pre-scanning the
            // whole array to find `]`: `parse_array_slice` returns the exact
            // closing bracket offset, and any split that lands past `]` falls
            // back to the sequential fast pass cleanly.
            let first = skip_whitespace(raw, p + 1);
            let (cols, end) = py.detach(|| -> Option<(Columns, usize)> {
                if raw.get(first) == Some(&b']') {
                    return Some((
                        ColumnBuilder::new(false, raw.as_ptr() as usize, segm_spans).finish(),
                        first + 1,
                    ));
                }
                if raw.get(first) != Some(&b'{') {
                    return None;
                }
                parse_array_slice(raw, first, raw.len(), false, segm_spans)
            })?;
            columns = Some(cols);
            end
        } else {
            scan_json_value_end(raw, p)?
        };
        fields.push((key, p, val_end, is_ann));
        p = skip_whitespace(raw, val_end);
        match raw.get(p) {
            Some(b',') => {
                p = skip_whitespace(raw, p + 1);
                if raw.get(p) == Some(&b'}') {
                    return None;
                }
            }
            Some(b'}') => {}
            _ => return None,
        }
    }
    let columns = columns?;

    let metadata = PyDict::new(py);
    let mut memo = HashMap::with_capacity(64);
    for (key, val_start, val_end, is_ann) in fields {
        if is_ann {
            metadata.set_item("annotations", py.None()).ok()?;
        } else {
            let mut de = serde_json::Deserializer::from_slice(&raw[val_start..val_end]);
            let value = super::json::Builder {
                py,
                memo: &mut memo,
            }
            .deserialize(&mut de)
            .ok()?;
            de.end().ok()?;
            metadata.set_item(key, value).ok()?;
        }
    }
    Some((metadata.unbind(), columns))
}

struct Dataset<'py> {
    py: Python<'py>,
    raw_base: usize,
    segm_spans: bool,
}
impl<'de, 'py> DeserializeSeed<'de> for Dataset<'py> {
    type Value = (Py<PyDict>, Columns);
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}
impl<'de, 'py> Visitor<'de> for Dataset<'py> {
    type Value = (Py<PyDict>, Columns);
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("COCO dataset")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let metadata = PyDict::new(self.py);
        let mut memo = HashMap::new();
        let mut rows = None;
        while let Some(key) = map.next_key::<String>()? {
            if key == "annotations" {
                if rows.is_some() {
                    return Err(serde::de::Error::custom(
                        "duplicate annotation arrays require ordinary JSON loading",
                    ));
                }
                rows = Some(map.next_value_seed(Rows(false, self.raw_base, self.segm_spans))?);
                metadata
                    .set_item("annotations", self.py.None())
                    .map_err(serde::de::Error::custom)?;
            } else {
                let value = map.next_value_seed(super::json::Builder {
                    py: self.py,
                    memo: &mut memo,
                })?;
                metadata
                    .set_item(key, value)
                    .map_err(serde::de::Error::custom)?;
            }
        }
        Ok((
            metadata.unbind(),
            rows.ok_or_else(|| serde::de::Error::custom("missing annotations"))?,
        ))
    }
}

#[pyclass(module = "ultrafast_pycocotools._ufcoco")]
pub struct CompactBbox {
    // Keep an owned snapshot: changing or deleting the input file cannot change later API reads.
    // Shared with evaluators that decode masks from it lazily.
    raw: Arc<Vec<u8>>,
    // Large pose-only results use this owned snapshot in place of `raw`.
    packed: Option<packed_pose::Points>,
    rows: Vec<Row>,
    wide: WideIds,
    ground_truth: Option<Vec<GroundTruth>>,
    boxes: Arc<Vec<[f64; 4]>>,
    results: bool,
    pose: Vec<PoseRanges>,
    /// Segmentation value spans by row (shorter when trailing rows have none),
    /// or `None` when the snapshot is too large for 32-bit offsets.
    segm: Option<Vec<SegmSpan>>,
    /// Built from an `Nx7` result array rather than a file; `raw` is empty.
    /// Public views and LVIS selection are then materialized in Python.
    from_array: bool,
    /// The array was float32: derived areas and box polygons use float32
    /// arithmetic, as pycocotools does on NumPy float32 scalars.
    float32: bool,
    /// Optional 1-based original detection IDs preserved across federated LVIS
    /// filtering (`CompactBbox::lvis_filter`) so `evalImgs` / `per_instance`
    /// keep exact pre-filter `loadRes` IDs.
    orig_ids: Option<Vec<i64>>,
}

/// `(image slot, category slot)` for one file row, or [`UNSELECTED`] when
/// either ID is outside the evaluation.
type Slot = (u32, u32);
const UNSELECTED: Slot = (u32::MAX, u32::MAX);

impl CompactBbox {
    /// Resolve every row's image and category slot once. Each later pass reads
    /// this column instead of repeating two map lookups per row.
    pub(super) fn slots(&self, images: &SlotMap, categories: &SlotMap) -> Vec<Slot> {
        let total = self.rows.len();
        let fill_chunk = |start: usize, dst: &mut [Slot]| {
            let mut prev_img = 0i64;
            let mut prev_img_slot: Option<u32> = None;
            let mut have_prev = false;
            for (j, out) in dst.iter_mut().enumerate() {
                let (image, category) = self.ids(start + j);
                if !have_prev || image != prev_img {
                    prev_img = image;
                    prev_img_slot = images.get(image);
                    have_prev = true;
                }
                *out = match (prev_img_slot, categories.get(category)) {
                    (Some(im), Some(ca)) => (im, ca),
                    _ => UNSELECTED,
                };
            }
        };
        let mut out = vec![UNSELECTED; total];
        if total >= 65_536 && rayon::current_num_threads() > 1 {
            const CHUNK: usize = 16_384;
            out.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, dst)| fill_chunk(chunk_idx * CHUNK, dst));
        } else {
            fill_chunk(0, &mut out);
        }
        out
    }

    /// Resolve scalar instances directly from image/category slot maps, caching
    /// consecutive `image_id` lookups (typical COCO files group rows by image)
    /// and parallelizing large detection tables when multi-threaded.
    pub(super) fn instances_from_maps(
        &self,
        is_gt: bool,
        images: &SlotMap,
        categories: &SlotMap,
    ) -> Instances {
        let total = self.rows.len();
        if !is_gt
            && self.ground_truth.is_none()
            && total >= 65_536
            && rayon::current_num_threads() > 1
        {
            const CHUNK: usize = 16_384;
            let mut ids = vec![0i64; total];
            let mut scores = vec![0.0f64; total];
            let mut areas = vec![0.0f64; total];
            let mut img_slot = vec![u32::MAX; total];
            let mut cat_slot = vec![u32::MAX; total];
            let mut chunks: Vec<(
                usize,
                &mut [i64],
                &mut [f64],
                &mut [f64],
                &mut [u32],
                &mut [u32],
            )> = Vec::with_capacity(total.div_ceil(CHUNK));
            let mut rem_ids = &mut ids[..];
            let mut rem_scores = &mut scores[..];
            let mut rem_areas = &mut areas[..];
            let mut rem_img = &mut img_slot[..];
            let mut rem_cat = &mut cat_slot[..];
            let mut start = 0usize;
            while start < total {
                let len = CHUNK.min(total - start);
                let (c_ids, r) = rem_ids.split_at_mut(len);
                rem_ids = r;
                let (c_scores, r) = rem_scores.split_at_mut(len);
                rem_scores = r;
                let (c_areas, r) = rem_areas.split_at_mut(len);
                rem_areas = r;
                let (c_img, r) = rem_img.split_at_mut(len);
                rem_img = r;
                let (c_cat, r) = rem_cat.split_at_mut(len);
                rem_cat = r;
                chunks.push((start, c_ids, c_scores, c_areas, c_img, c_cat));
                start += len;
            }
            let any_unselected = std::sync::atomic::AtomicBool::new(false);
            chunks
                .into_par_iter()
                .for_each(|(start, c_ids, c_scores, c_areas, c_img, c_cat)| {
                    let mut prev_img = 0i64;
                    let mut prev_img_slot: Option<u32> = None;
                    let mut have_prev = false;
                    let mut local_unselected = false;
                    for j in 0..c_ids.len() {
                        let index = start + j;
                        let (image, category) = self.ids(index);
                        if !have_prev || image != prev_img {
                            prev_img = image;
                            prev_img_slot = images.get(image);
                            have_prev = true;
                        }
                        if let (Some(im), Some(ca)) = (prev_img_slot, categories.get(category)) {
                            c_img[j] = im;
                            c_cat[j] = ca;
                        } else {
                            local_unselected = true;
                        }
                        c_ids[j] = match &self.orig_ids {
                            Some(ids) => ids[index],
                            None => index as i64 + 1,
                        };
                        c_scores[j] = self.rows[index].score;
                        c_areas[j] = self.result_area(index);
                    }
                    if local_unselected {
                        any_unselected.store(true, Ordering::Relaxed);
                    }
                });
            if !any_unselected.load(Ordering::Relaxed) {
                return Instances {
                    ids,
                    scores,
                    areas,
                    iscrowd: Vec::new(),
                    ignore: Vec::new(),
                    lvis_mark: Vec::new(),
                    bboxes: Vec::new(),
                    img_slot,
                    cat_slot,
                    geom: GeomStore::SharedBboxes(Arc::clone(&self.boxes)),
                };
            }
            let mut write = 0usize;
            let mut boxes = Vec::with_capacity(total);
            for i in 0..total {
                if img_slot[i] != u32::MAX {
                    ids[write] = ids[i];
                    scores[write] = scores[i];
                    areas[write] = areas[i];
                    img_slot[write] = img_slot[i];
                    cat_slot[write] = cat_slot[i];
                    boxes.push(self.boxes[i]);
                    write += 1;
                }
            }
            ids.truncate(write);
            scores.truncate(write);
            areas.truncate(write);
            img_slot.truncate(write);
            cat_slot.truncate(write);
            if write * 2 < total {
                ids.shrink_to_fit();
                scores.shrink_to_fit();
                areas.shrink_to_fit();
                img_slot.shrink_to_fit();
                cat_slot.shrink_to_fit();
                boxes.shrink_to_fit();
            }
            return Instances {
                ids,
                scores,
                areas,
                iscrowd: Vec::new(),
                ignore: Vec::new(),
                lvis_mark: Vec::new(),
                bboxes: Vec::new(),
                img_slot,
                cat_slot,
                geom: GeomStore::Bboxes(boxes),
            };
        }
        let mut prev_img = 0i64;
        let mut prev_img_slot: Option<u32> = None;
        let mut have_prev = false;
        self.instances(is_gt, |index| {
            let (image, category) = self.ids(index);
            if !have_prev || image != prev_img {
                prev_img = image;
                prev_img_slot = images.get(image);
                have_prev = true;
            }
            match (prev_img_slot, categories.get(category)) {
                (Some(im), Some(ca)) => (im, ca),
                _ => UNSELECTED,
            }
        })
    }

    /// `(image_id, category_id)` of row `index`.
    fn ids(&self, index: usize) -> (i64, i64) {
        row_ids(&self.rows, &self.wide, index)
    }

    /// loadRes' derived `area = w * h` for result row `index`.
    fn result_area(&self, index: usize) -> f64 {
        let [_, _, w, h] = self.boxes[index];
        if self.float32 {
            f64::from(w as f32 * h as f32)
        } else {
            w * h
        }
    }

    /// The four-corner polygon loadRes derives for a box-only result.
    fn box_geometry(&self, index: usize) -> RawSegm {
        if !self.float32 {
            return RawSegm::FromBbox(self.boxes[index]);
        }
        let [x, y, w, h] = self.boxes[index].map(|v| v as f32);
        let (x2, y2) = (f64::from(x + w), f64::from(y + h));
        let (x, y) = (f64::from(x), f64::from(y));
        RawSegm::Poly {
            coords: vec![x, y, x, y2, x2, y2, x2, y],
            ends: vec![8],
        }
    }

    pub(super) fn groups(slots: &[Slot], use_cats: bool) -> GroupSet {
        slots
            .iter()
            .filter(|&&slot| slot != UNSELECTED)
            .map(|&(image, category)| (image, if use_cats { category } else { 0 }))
            .collect()
    }

    /// Scalar instances of the selected rows; `slot` gives each row's slots.
    /// Scans `self.rows` once, sharing `self.boxes` when every row is selected
    /// and materialising a filtered box vector only once a row is skipped.
    pub fn instances(&self, is_gt: bool, mut slot: impl FnMut(usize) -> Slot) -> Instances {
        let total = self.rows.len();
        let mut out = Instances {
            ids: Vec::with_capacity(total),
            scores: Vec::with_capacity(total),
            areas: Vec::with_capacity(total),
            iscrowd: if is_gt {
                Vec::with_capacity(total)
            } else {
                Vec::new()
            },
            ignore: if is_gt {
                Vec::with_capacity(total)
            } else {
                Vec::new()
            },
            lvis_mark: Vec::new(),
            bboxes: Vec::new(),
            img_slot: Vec::with_capacity(total),
            cat_slot: Vec::with_capacity(total),
            geom: GeomStore::SharedBboxes(Arc::clone(&self.boxes)),
        };
        let mut filtered_boxes: Option<Vec<[f64; 4]>> = None;
        for (index, row) in self.rows.iter().enumerate() {
            let (image, category) = slot(index);
            if (image, category) == UNSELECTED {
                if filtered_boxes.is_none() {
                    let mut v = Vec::with_capacity(total - 1);
                    v.extend_from_slice(&self.boxes[..index]);
                    filtered_boxes = Some(v);
                }
                continue;
            }
            let (id, area, crowd) = match &self.ground_truth {
                Some(fields) => {
                    let gt = &fields[index];
                    (gt.id, gt.area, gt.crowd)
                }
                None => (
                    self.orig_ids
                        .as_ref()
                        .map_or(index as i64 + 1, |ids| ids[index]),
                    self.result_area(index),
                    false,
                ),
            };
            out.ids.push(id);
            out.img_slot.push(image);
            out.cat_slot.push(category);
            out.scores.push(row.score);
            out.areas.push(area);
            if is_gt {
                out.iscrowd.push(crowd);
                out.ignore.push(crowd);
            }
            if let Some(boxes) = &mut filtered_boxes {
                boxes.push(self.boxes[index]);
            }
        }
        if let Some(mut boxes) = filtered_boxes {
            if out.ids.len() * 2 < total {
                out.ids.shrink_to_fit();
                out.scores.shrink_to_fit();
                out.areas.shrink_to_fit();
                out.iscrowd.shrink_to_fit();
                out.ignore.shrink_to_fit();
                out.img_slot.shrink_to_fit();
                out.cat_slot.shrink_to_fit();
                boxes.shrink_to_fit();
            }
            out.geom = GeomStore::Bboxes(boxes);
        }
        out
    }

    fn pose_json<'a>(&'a self, ranges: &PoseRanges, scratch: &'a mut Vec<u8>) -> &'a [u8] {
        match &self.packed {
            Some(points) => points.unpack(ranges, scratch),
            None => &self.raw[ranges.points().unwrap()],
        }
    }

    fn annotation_bytes(&self) -> std::borrow::Cow<'_, [u8]> {
        match &self.packed {
            Some(points) => points.headers(&self.pose).into(),
            None => self.raw.as_slice().into(),
        }
    }

    /// Decode independent DT coordinate spans straight into disjoint final slices.
    /// The scalar rows and stable cap selection remain unchanged.
    fn parallel_pose_detections(
        &self,
        out: &mut Instances,
        slots: &[Slot],
        keep: &[bool],
    ) -> PyResult<bool> {
        let rows: Vec<_> = slots
            .iter()
            .enumerate()
            .filter_map(|(index, &slot)| (slot != UNSELECTED).then_some(index))
            .collect();
        // Preserve the existing handling of absent/null geometry and empty inputs.
        if rows.is_empty()
            || rows
                .iter()
                .any(|&i| self.pose.get(i).and_then(|r| r.points()).is_none())
        {
            return Ok(false);
        }
        let mut joints = 0;
        let mut scratch = Vec::new();
        let mut visible = Vec::new();
        let mut bytes = Vec::new();
        let mut de =
            serde_json::Deserializer::from_slice(self.pose_json(&self.pose[rows[0]], &mut bytes));
        KeypointCoordinates::<false> {
            data: &mut scratch,
            visible: &mut visible,
            k: &mut joints,
            is_gt: false,
            instances: 0,
        }
        .deserialize(&mut de)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if joints == 0 {
            return Ok(false);
        }
        let GeomStore::Keypoints {
            data, offsets, k, ..
        } = &mut out.geom
        else {
            unreachable!()
        };
        *k = joints;
        let mut retained = Vec::new();
        let mut discarded = Vec::new();
        let sparse = keep.iter().any(|&flag| !flag);
        if sparse {
            offsets.reserve_exact(rows.len());
        }
        for (&index, &retain) in rows.iter().zip(keep) {
            if sparse {
                offsets.push(if retain {
                    retained.len() * joints * 2
                } else {
                    usize::MAX
                });
            }
            if retain {
                retained.push(index);
            } else {
                discarded.push(index);
            }
        }
        data.resize(retained.len() * joints * 2, 0.0);
        let parse = |bytes: &mut Vec<u8>,
                     index: usize,
                     destination: &mut [f64]|
         -> Result<(), serde_json::Error> {
            let ranges = &self.pose[index];
            let verified = ranges.verified_plain_count as usize == joints * 3;
            if !(destination.is_empty() && verified) {
                let raw = self.pose_json(ranges, bytes);
                let ok = if verified && !destination.is_empty() {
                    super::pose_numbers::decode_verified_plain(raw, destination, joints)
                } else {
                    super::pose_numbers::decode(raw, destination, joints)
                };
                if !ok {
                    let mut de = serde_json::Deserializer::from_slice(raw);
                    CoordinateSlice {
                        destination,
                        joints,
                    }
                    .deserialize(&mut de)?;
                    de.end()?;
                }
            }
            if let Some(range) = ranges.count() {
                serde_json::from_slice::<Crowd>(&self.raw[range.clone()])?;
            }
            Ok(())
        };
        let (written, checked) = rayon::join(
            || {
                data.par_chunks_mut(joints * 2)
                    .zip(retained.par_iter())
                    .try_for_each_init(Vec::new, |bytes, (destination, &index)| {
                        parse(bytes, index, destination)
                    })
            },
            || {
                discarded
                    .par_iter()
                    .try_for_each_init(Vec::new, |bytes, &index| parse(bytes, index, &mut []))
            },
        );
        written
            .and(checked)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(true)
    }

    /// Decode GT keypoint spans straight into disjoint final slices using
    /// `pose_numbers::decode_gt`, falling back per-row to serde_json on
    /// unusual syntax. Matches the sequential GT path's `num_keypoints`
    /// `ignore` semantics.
    fn parallel_pose_gt(&self, out: &mut Instances, slots: &[Slot]) -> PyResult<bool> {
        let rows: Vec<usize> = slots
            .iter()
            .enumerate()
            .filter_map(|(index, &slot)| (slot != UNSELECTED).then_some(index))
            .collect();
        if rows.is_empty()
            || rows
                .iter()
                .any(|&i| self.pose.get(i).and_then(|r| r.points()).is_none())
        {
            return Ok(false);
        }
        let mut joints = 0;
        let mut scratch = Vec::new();
        let mut vis_scratch = Vec::new();
        let mut bytes = Vec::new();
        let mut de =
            serde_json::Deserializer::from_slice(self.pose_json(&self.pose[rows[0]], &mut bytes));
        KeypointCoordinates::<false> {
            data: &mut scratch,
            visible: &mut vis_scratch,
            k: &mut joints,
            is_gt: false,
            instances: 0,
        }
        .deserialize(&mut de)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if joints == 0 {
            return Ok(false);
        }
        let GeomStore::Keypoints {
            data, visible, k, ..
        } = &mut out.geom
        else {
            unreachable!()
        };
        *k = joints;
        out.bboxes.reserve_exact(rows.len());
        for &index in &rows {
            out.bboxes.push(self.boxes[index]);
        }
        data.resize(rows.len() * joints * 2, 0.0);
        visible.resize(rows.len() * joints, false);

        let parse_row = |index: usize,
                         xy_dst: &mut [f64],
                         vis_dst: &mut [bool],
                         ig: &mut bool|
         -> Result<(), serde_json::Error> {
            let ranges = &self.pose[index];
            let mut bytes = Vec::new();
            let raw = self.pose_json(ranges, &mut bytes);
            if !super::pose_numbers::decode_gt(raw, xy_dst, vis_dst, joints) {
                let mut row_xy = Vec::with_capacity(joints * 2);
                let mut row_vis = Vec::with_capacity(joints);
                let mut row_k = joints;
                let mut de = serde_json::Deserializer::from_slice(raw);
                KeypointCoordinates::<true> {
                    data: &mut row_xy,
                    visible: &mut row_vis,
                    k: &mut row_k,
                    is_gt: true,
                    instances: 1,
                }
                .deserialize(&mut de)?;
                de.end()?;
                xy_dst.copy_from_slice(&row_xy);
                vis_dst.copy_from_slice(&row_vis);
            }
            let has_keypoints = match ranges.count() {
                Some(range) => {
                    let bytes = &self.raw[range.clone()];
                    if bytes == b"true" {
                        true
                    } else if bytes == b"false" {
                        false
                    } else if let Some((v, end)) = parse_i64_fast(bytes, 0) {
                        if end == bytes.len() {
                            v != 0
                        } else {
                            match serde_json::from_slice::<Crowd>(bytes)? {
                                Crowd::Bool(b) => b,
                                Crowd::Int(n) => n != 0,
                            }
                        }
                    } else {
                        match serde_json::from_slice::<Crowd>(bytes)? {
                            Crowd::Bool(b) => b,
                            Crowd::Int(n) => n != 0,
                        }
                    }
                }
                None => false,
            };
            *ig |= !has_keypoints;
            Ok(())
        };

        let result = if rows.len() >= 1024 && rayon::current_num_threads() > 1 {
            data.par_chunks_mut(joints * 2)
                .zip(visible.par_chunks_mut(joints))
                .zip(out.ignore.par_iter_mut())
                .zip(rows.par_iter())
                .try_for_each(|(((xy_dst, vis_dst), ig), &index)| {
                    parse_row(index, xy_dst, vis_dst, ig)
                })
        } else {
            data.chunks_exact_mut(joints * 2)
                .zip(visible.chunks_exact_mut(joints))
                .zip(out.ignore.iter_mut())
                .zip(rows.iter())
                .try_for_each(|(((xy_dst, vis_dst), ig), &index)| {
                    parse_row(index, xy_dst, vis_dst, ig)
                })
        };
        result.map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(true)
    }

    fn pose_instances(
        &self,
        out: &mut Instances,
        is_gt: bool,
        slots: &[Slot],
        keep: Option<&[bool]>,
    ) -> PyResult<()> {
        if is_gt && self.parallel_pose_gt(out, slots)? {
            return Ok(());
        }
        if !is_gt && self.parallel_pose_detections(out, slots, keep.unwrap())? {
            return Ok(());
        }
        let GeomStore::Keypoints {
            data,
            visible,
            offsets,
            k,
        } = &mut out.geom
        else {
            unreachable!()
        };
        let sparse = keep.is_some_and(|flags| flags.iter().any(|&flag| !flag));
        let retained = keep.map_or(out.ids.len(), |flags| {
            flags.iter().filter(|&&flag| flag).count()
        });
        if sparse {
            offsets.reserve_exact(out.ids.len());
        }
        let mut selected = 0;
        for (index, &slot) in slots.iter().enumerate() {
            if slot == UNSELECTED {
                continue;
            }
            if is_gt {
                out.bboxes.push(self.boxes[index]);
            }
            let retain = keep.map_or(true, |flags| flags[selected]);
            if sparse {
                offsets.push(if retain { data.len() } else { usize::MAX });
            }
            let ranges = self.pose.get(index);
            if let Some(points) = ranges.filter(|r| r.points().is_some()) {
                let mut bytes = Vec::new();
                let mut de =
                    serde_json::Deserializer::from_slice(self.pose_json(points, &mut bytes));
                let parsed = if retain {
                    KeypointCoordinates::<true> {
                        data,
                        visible,
                        k,
                        is_gt,
                        instances: retained,
                    }
                    .deserialize(&mut de)
                } else {
                    KeypointCoordinates::<false> {
                        data,
                        visible,
                        k,
                        is_gt,
                        instances: retained,
                    }
                    .deserialize(&mut de)
                };
                parsed
                    .and_then(|()| de.end())
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            }
            // Preserve validation of this field on detection inputs too.
            let count = ranges
                .and_then(|r| r.count())
                .map(|range| serde_json::from_slice::<Crowd>(&self.raw[range.clone()]))
                .transpose()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            if is_gt {
                let has_keypoints = match count {
                    Some(Crowd::Bool(b)) => b,
                    Some(Crowd::Int(n)) => n != 0,
                    None => false,
                };
                out.ignore[selected] |= !has_keypoints;
            }
            selected += 1;
        }
        Ok(())
    }

    /// Segmentation masks from the spans recorded at load time.
    ///
    /// Each selected row's `segmentation` value is parsed on its own, in
    /// parallel, instead of re-parsing the whole file. Unused rows are still
    /// parsed so malformed geometry is rejected exactly as before. A plain
    /// compressed `counts` string is kept as a reference into the snapshot and
    /// decoded by the engine when an IoU needs it; every other form is
    /// rasterised here with the same routine as the pipelined path.
    fn span_masks(
        &self,
        spans: &[SegmSpan],
        sizes: &[Option<(u32, u32)>],
        slots: &[Slot],
        opposing_groups: Option<&GroupSet>,
        use_cats: bool,
        detection_keep: Option<&[bool]>,
    ) -> PyResult<Vec<MaskRef>> {
        let rows: Vec<u32> = (0..slots.len() as u32)
            .filter(|&i| slots[i as usize] != UNSELECTED)
            .collect();
        let base = self.raw.as_ptr() as usize;
        #[derive(Default)]
        struct SpanScratch {
            poly: rle::PolyScratch,
            coords: Vec<f64>,
            ends: Vec<u32>,
        }
        let mask = |selected: usize, scratch: &mut SpanScratch| -> Result<MaskRef, String> {
            let index = rows[selected] as usize;
            let (image, category) = slots[index];
            let (offset, len_and_kind) = spans.get(index).copied().unwrap_or(NO_SEGMENTATION);
            let mut fast_poly = false;
            let parsed = if (offset, len_and_kind) == NO_SEGMENTATION {
                None
            } else {
                let kind = len_and_kind & !SEGM_LEN_MASK;
                let length = len_and_kind & SEGM_LEN_MASK;
                if kind == SEGM_KIND_RLE_PLAIN {
                    Some(SpanSegm::Encoded {
                        start: offset as usize,
                        len: length,
                        escaped: false,
                    })
                } else if kind == SEGM_KIND_RLE_ESCAPED {
                    Some(SpanSegm::Encoded {
                        start: offset as usize,
                        len: length,
                        escaped: true,
                    })
                } else {
                    let value = &self.raw[offset as usize..offset as usize + length as usize];
                    if super::pose_numbers::decode_polygons_into(
                        value,
                        &mut scratch.coords,
                        &mut scratch.ends,
                    ) {
                        fast_poly = true;
                        None
                    } else if let Some(encoded) = common_encoded_mask(value, base) {
                        Some(encoded)
                    } else {
                        let mut de = serde_json::Deserializer::from_slice(value);
                        let parsed = SpanGeometry(base)
                            .deserialize(&mut de)
                            .and_then(|parsed| de.end().map(|()| parsed))
                            .map_err(|e| e.to_string())?;
                        Some(parsed)
                    }
                }
            };
            let (h, w) = sizes[image as usize]
                .ok_or_else(|| format!("no image entry for image_id {}", self.ids(index).0))?;
            let group = (image, if use_cats { category } else { 0 });
            if opposing_groups.is_some_and(|groups| !groups.contains(&group))
                || detection_keep.is_some_and(|keep| !keep[selected])
            {
                return Ok(MaskRef::Ready(Default::default()));
            }
            if fast_poly {
                return Ok(MaskRef::Ready(rle::rle_fr_polys_flat_into(
                    &scratch.coords,
                    &scratch.ends,
                    h,
                    w,
                    &mut scratch.poly,
                )));
            }
            Ok(match parsed {
                Some(SpanSegm::Encoded {
                    start,
                    len,
                    escaped,
                }) => MaskRef::Encoded {
                    start,
                    len,
                    h,
                    w,
                    escaped,
                },
                Some(SpanSegm::Raw(raw)) => {
                    MaskRef::Ready(super::raw_to_rle(&raw, h, w, &mut scratch.poly))
                }
                None => MaskRef::Ready(super::raw_to_rle(
                    &self.box_geometry(index),
                    h,
                    w,
                    &mut scratch.poly,
                )),
            })
        };
        // Write each selected row directly into its final slot. Collecting
        // Result<Vec<_>> in parallel first retains worker-local vectors.
        let mut masks = Vec::with_capacity(rows.len());
        masks.resize_with(rows.len(), || MaskRef::Ready(Default::default()));
        let parsed = masks.par_iter_mut().enumerate().try_for_each_init(
            SpanScratch::default,
            |scratch, (selected, dest)| {
                *dest = mask(selected, scratch)?;
                Ok::<(), String>(())
            },
        );
        parsed
            .map(|()| masks)
            .or_else(|_| -> Result<Vec<MaskRef>, String> {
                // Report the first failing row in file order, as the sequential path does.
                let mut scratch = SpanScratch::default();
                for selected in 0..rows.len() {
                    mask(selected, &mut scratch)?;
                }
                unreachable!("a parallel mask failure must fail sequentially")
            })
            .map_err(PyValueError::new_err)
    }

    /// Read only the requested geometry from the immutable JSON snapshot.
    /// No Python annotation dictionaries or indexes are needed for evaluation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn geometry_instances(
        &self,
        is_gt: bool,
        kind: IouType,
        sizes: &IdMap<(u32, u32)>,
        image_ids: &[i64],
        slots: &[Slot],
        categories: usize,
        boundary_dilation: f64,
        timings: &ExtractTimings,
        opposing_groups: Option<&GroupSet>,
        use_cats: bool,
        max_det: usize,
    ) -> PyResult<Instances> {
        let mut out = self.instances(is_gt, |index| slots[index]);
        out.geom = super::new_geometry(out.len(), kind, boundary_dilation);
        if kind == IouType::Keypoints {
            let start = Instant::now();
            let keep = (!is_gt).then(|| {
                let mut keep =
                    ufcoco_core::eval::detection_geometry_keep(&out, categories, use_cats, max_det);
                if let Some(groups) = opposing_groups {
                    // Cells without ground truth never invoke `compute_oks`, so
                    // skip materializing coordinates (while still validating
                    // syntax, arity and finite bounds in `pose_instances`).
                    for (selected, retain) in keep.iter_mut().enumerate() {
                        if *retain {
                            let group = (
                                out.img_slot[selected],
                                if use_cats { out.cat_slot[selected] } else { 0 },
                            );
                            if !groups.contains(&group) {
                                *retain = false;
                            }
                        }
                    }
                }
                keep
            });
            self.pose_instances(&mut out, is_gt, slots, keep.as_deref())?;
            let counter = if is_gt {
                &timings.gt_read_ns
            } else {
                &timings.dt_read_ns
            };
            counter.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Ok(out);
        }
        let mask_count = out.len();
        let detection_keep = (!is_gt && kind != IouType::Keypoints).then(|| {
            ufcoco_core::eval::detection_geometry_keep(&out, categories, use_cats, max_det)
        });
        // Image sizes by slot, so the per-row geometry pass needs no hashing.
        let sizes: Vec<Option<(u32, u32)>> =
            image_ids.iter().map(|id| sizes.get(id).copied()).collect();
        if let (IouType::Segm | IouType::Boundary, Some(spans)) = (kind, &self.segm) {
            let start = Instant::now();
            let masks = self.span_masks(
                spans,
                &sizes,
                slots,
                opposing_groups,
                use_cats,
                detection_keep.as_deref(),
            )?;
            let encoded = GeomStore::EncodedMasks {
                raw: Arc::clone(&self.raw),
                masks,
            };
            out.geom = if kind == IouType::Boundary {
                GeomStore::LazyBoundaries {
                    masks: Box::new(encoded),
                    dilation_ratio: boundary_dilation,
                }
            } else {
                encoded
            };
            let counter = if is_gt {
                &timings.gt_read_ns
            } else {
                &timings.dt_read_ns
            };
            counter.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Ok(out);
        }
        std::thread::scope(|scope| -> PyResult<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(2);
            let worker = scope.spawn(|| {
                super::rasterise_chunks(rx, false, boundary_dilation, timings, mask_count)
            });
            let start = Instant::now();
            let mut geometry = GeometryRows {
                source: self,
                sizes: &sizes,
                slots,
                chunk: Vec::with_capacity(if kind == IouType::Keypoints { 0 } else { CHUNK }),
                sender: &tx,
                timings,
                opposing_groups,
                use_cats,
                detection_keep: detection_keep.as_deref(),
            };
            let mut de = serde_json::Deserializer::from_slice(&self.raw);
            let result = if self.results {
                (&mut geometry).deserialize(&mut de)
            } else {
                de.deserialize_map(&mut geometry)
            }
            .and_then(|()| de.end());
            if result.is_ok() && !geometry.chunk.is_empty() {
                tx.send(std::mem::take(&mut geometry.chunk))
                    .map_err(|_| PyValueError::new_err("mask rasteriser stopped"))?;
            }
            let counter = if is_gt {
                &timings.gt_read_ns
            } else {
                &timings.dt_read_ns
            };
            counter.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            drop(geometry);
            drop(tx);
            let masks = worker.join().expect("mask worker panicked");
            result.map_err(|e| PyValueError::new_err(e.to_string()))?;
            super::attach_masks(&mut out.geom, masks);
            Ok(())
        })?;
        Ok(out)
    }
}

#[derive(Deserialize)]
struct MaskGeometry {
    #[serde(default)]
    segmentation: Option<RawSegm>,
}

/// A `segmentation` value parsed from its own span.
enum SpanSegm {
    /// A compressed `counts` string at `raw[start..start + len]`; see
    /// [`MaskRef::Encoded`] for `escaped`.
    Encoded {
        start: usize,
        len: u32,
        escaped: bool,
    },
    Raw(RawSegm),
}

/// Parse one `segmentation` value like [`RawSegm`], but keep an unescaped
/// compressed `counts` string as a snapshot offset. The field is the address
/// of the snapshot start.
struct SpanGeometry(usize);
impl<'de> DeserializeSeed<'de> for SpanGeometry {
    type Value = SpanSegm;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<SpanSegm, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for SpanGeometry {
    type Value = SpanSegm;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("polygon rings or an RLE object")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<SpanSegm, A::Error> {
        let mut coords = Vec::new();
        let mut ends = Vec::new();
        while let Some(ring) = seq.next_element::<Vec<Coordinate>>()? {
            coords.extend(ring.into_iter().map(|value| value.0));
            ends.push(coords.len() as u32);
        }
        Ok(SpanSegm::Raw(RawSegm::Poly { coords, ends }))
    }
    // Callers try `pose_numbers::decode_polygons` on the span first.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<SpanSegm, A::Error> {
        let mut counts = None;
        while let Some(key) = map.next_key::<MaskField>()? {
            match key {
                MaskField::Counts => {
                    let value: &'de serde_json::value::RawValue = map.next_value()?;
                    counts = Some(span_counts(value, self.0).map_err(serde::de::Error::custom)?);
                }
                MaskField::Other => {
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
        }
        counts.ok_or_else(|| serde::de::Error::custom("RLE segmentation is missing counts"))
    }
}

// Common output of Python json.dump for a compressed RLE. Other layouts keep
// using the existing visitor. The outer JSON span was validated on file load.
fn common_encoded_mask(value: &[u8], base: usize) -> Option<SpanSegm> {
    let size = value.strip_prefix(br#"{"size": ["#)?;
    let digits = size.iter().position(|c| !c.is_ascii_digit())?;
    if digits == 0 {
        return None;
    }
    let width = size[digits..].strip_prefix(b", ")?;
    let digits = width.iter().position(|c| !c.is_ascii_digit())?;
    if digits == 0 {
        return None;
    }
    let inner = width[digits..]
        .strip_prefix(br#"], "counts": ""#)?
        .strip_suffix(br#""}"#)?;
    if inner.contains(&b'"') {
        return None;
    }
    encoded_counts(inner, base)
}

fn encoded_counts(inner: &[u8], base: usize) -> Option<SpanSegm> {
    let mut remaining = inner;
    let mut escaped = false;
    while let Some(i) = remaining.iter().position(|&byte| byte == b'\\') {
        if remaining.get(i + 1) != Some(&b'\\') {
            return None;
        }
        escaped = true;
        remaining = &remaining[i + 2..];
    }
    Some(SpanSegm::Encoded {
        start: inner.as_ptr() as usize - base,
        len: inner.len() as u32,
        escaped,
    })
}

/// Classify a `counts` value from its validated JSON text. A string whose only
/// escapes are `\\` pairs stays in the snapshot; any other form is decoded
/// with the same [`Counts`] visitor as the whole-file path.
fn span_counts(value: &serde_json::value::RawValue, base: usize) -> Result<SpanSegm, String> {
    let text = value.get().as_bytes();
    if let [b'"', inner @ .., b'"'] = text {
        if let Some(encoded) = encoded_counts(inner, base) {
            return Ok(encoded);
        }
    }
    let mut de = serde_json::Deserializer::from_str(value.get());
    Counts
        .deserialize(&mut de)
        .map(SpanSegm::Raw)
        .map_err(|e| e.to_string())
}

// Stream coordinates straight into evaluator storage; validate skipped rows too.
struct KeypointCoordinates<'a, const RETAIN: bool> {
    data: &'a mut Vec<f64>,
    visible: &'a mut Vec<bool>,
    k: &'a mut usize,
    is_gt: bool,
    instances: usize,
}
impl<'de, const RETAIN: bool> DeserializeSeed<'de> for KeypointCoordinates<'_, RETAIN> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_option(self)
    }
}
impl<'de, const RETAIN: bool> Visitor<'de> for KeypointCoordinates<'_, RETAIN> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("x/y/visibility triplets")
    }
    fn visit_none<E: serde::de::Error>(self) -> Result<(), E> {
        Ok(())
    }
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_seq(self)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut joints = 0;
        while let Some(x) = seq.next_element::<Coordinate>()? {
            let y = seq
                .next_element::<Coordinate>()?
                .ok_or_else(|| serde::de::Error::custom("incomplete keypoint triplet"))?;
            let v = seq
                .next_element::<Coordinate>()?
                .ok_or_else(|| serde::de::Error::custom("incomplete keypoint triplet"))?;
            if RETAIN {
                self.data.extend_from_slice(&[x.0, y.0]);
            }
            if self.is_gt {
                self.visible.push(v.0 > 0.0);
            }
            joints += 1;
        }
        if *self.k != 0 && joints != *self.k {
            return Err(serde::de::Error::custom("inconsistent keypoint counts"));
        }
        if *self.k == 0 && joints != 0 {
            *self.k = joints;
            self.data
                .reserve_exact(self.instances * joints * 2 - self.data.len());
            if self.is_gt {
                self.visible
                    .reserve_exact(self.instances * joints - self.visible.len());
            }
        }
        Ok(())
    }
}

/// A checked, allocation-free row decoder. An empty destination validates
/// discarded DT geometry without retaining it; DT visibility is still converted.
struct CoordinateSlice<'a> {
    destination: &'a mut [f64],
    joints: usize,
}
impl<'de> DeserializeSeed<'de> for CoordinateSlice<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for CoordinateSlice<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("keypoint x/y/visibility triplets")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut count = 0;
        while let Some(x) = seq.next_element::<Coordinate>()? {
            let y = seq
                .next_element::<Coordinate>()?
                .ok_or_else(|| serde::de::Error::custom("incomplete keypoint triplet"))?;
            let _v = seq
                .next_element::<Coordinate>()?
                .ok_or_else(|| serde::de::Error::custom("incomplete keypoint triplet"))?;
            if count >= self.joints {
                return Err(serde::de::Error::custom("inconsistent keypoint counts"));
            }
            if !self.destination.is_empty() {
                self.destination[count * 2] = x.0;
                self.destination[count * 2 + 1] = y.0;
            }
            count += 1;
        }
        if count != self.joints {
            return Err(serde::de::Error::custom("inconsistent keypoint counts"));
        }
        Ok(())
    }
}

struct Coordinate(f64);
impl<'de> Deserialize<'de> for Coordinate {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct CoordinateVisitor;
        impl<'de> Visitor<'de> for CoordinateVisitor {
            type Value = Coordinate;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a numeric keypoint coordinate")
            }
            fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Self::Value, E> {
                Ok(Coordinate(value))
            }
            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Self::Value, E> {
                Ok(Coordinate(value as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Self::Value, E> {
                Ok(Coordinate(value as f64))
            }
            fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Self::Value, E> {
                Ok(Coordinate(u8::from(value) as f64))
            }
        }
        d.deserialize_any(CoordinateVisitor)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum MaskField {
    Counts,
    #[serde(other)]
    Other,
}

impl<'de> Deserialize<'de> for RawSegm {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct MaskVisitor;
        impl<'de> Visitor<'de> for MaskVisitor {
            type Value = RawSegm;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("polygon rings or an RLE object")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<RawSegm, A::Error> {
                let mut coords = Vec::new();
                let mut ends = Vec::new();
                while let Some(ring) = seq.next_element::<Vec<Coordinate>>()? {
                    coords.extend(ring.into_iter().map(|value| value.0));
                    ends.push(coords.len() as u32);
                }
                Ok(RawSegm::Poly { coords, ends })
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<RawSegm, A::Error> {
                let mut counts = None;
                while let Some(key) = map.next_key::<MaskField>()? {
                    match key {
                        MaskField::Counts => counts = Some(map.next_value_seed(Counts)?),
                        MaskField::Other => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                counts.ok_or_else(|| serde::de::Error::custom("RLE segmentation is missing counts"))
            }
        }
        d.deserialize_any(MaskVisitor)
    }
}

struct RleCount(u32);
impl<'de> Deserialize<'de> for RleCount {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct CountVisitor;
        impl<'de> Visitor<'de> for CountVisitor {
            type Value = RleCount;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a uint32 run length")
            }
            fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<RleCount, E> {
                u32::try_from(value).map(RleCount).map_err(E::custom)
            }
            fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<RleCount, E> {
                u32::try_from(value).map(RleCount).map_err(E::custom)
            }
            fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<RleCount, E> {
                Ok(RleCount(u32::from(value)))
            }
        }
        d.deserialize_any(CountVisitor)
    }
}

struct Counts;
impl<'de> DeserializeSeed<'de> for Counts {
    type Value = RawSegm;
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<RawSegm, D::Error> {
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for Counts {
    type Value = RawSegm;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("RLE counts")
    }
    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<RawSegm, E> {
        Ok(RawSegm::Compressed(value.as_bytes().to_vec()))
    }
    fn visit_string<E: serde::de::Error>(self, value: String) -> Result<RawSegm, E> {
        Ok(RawSegm::Compressed(value.into_bytes()))
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<RawSegm, A::Error> {
        let mut counts = Vec::new();
        while let Some(value) = seq.next_element::<RleCount>()? {
            counts.push(value.0);
        }
        Ok(RawSegm::Uncompressed(counts))
    }
}

struct GeometryRows<'a> {
    source: &'a CompactBbox,
    /// Image `(height, width)` by image slot; `None` when the image has no entry.
    sizes: &'a [Option<(u32, u32)>],
    slots: &'a [Slot],
    chunk: Vec<(RawSegm, u32, u32)>,
    sender: &'a std::sync::mpsc::SyncSender<Vec<(RawSegm, u32, u32)>>,
    timings: &'a ExtractTimings,
    opposing_groups: Option<&'a GroupSet>,
    use_cats: bool,
    detection_keep: Option<&'a [bool]>,
}

impl<'de> DeserializeSeed<'de> for &mut GeometryRows<'_> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for &mut GeometryRows<'_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("annotation geometry")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            if key == "annotations" {
                map.next_value_seed(&mut *self)?;
            } else {
                map.next_value::<serde::de::IgnoredAny>()?;
            }
        }
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut selected = 0;
        for (index, &(image, category)) in self.slots.iter().enumerate() {
            if (image, category) == UNSELECTED {
                seq.next_element::<serde::de::IgnoredAny>()?;
                continue;
            }
            let record = seq
                .next_element::<MaskGeometry>()?
                .ok_or_else(|| serde::de::Error::custom("missing mask annotation"))?;
            let (h, w) = self.sizes[image as usize].ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "no image entry for image_id {}",
                    self.source.ids(index).0
                ))
            })?;
            let mut raw = record
                .segmentation
                .unwrap_or(RawSegm::FromBbox(self.source.boxes[index]));
            // Parse geometry and check image metadata even for unused masks.
            // Only the expensive rasterisation/storage is omitted. Crowds
            // and ignored annotations remain in the opposing group set.
            let group = (image, if self.use_cats { category } else { 0 });
            if self
                .opposing_groups
                .is_some_and(|groups| !groups.contains(&group))
                || self.detection_keep.is_some_and(|keep| !keep[selected])
            {
                raw = RawSegm::Unused;
            }
            self.chunk.push((raw, h, w));
            if self.chunk.len() >= CHUNK {
                let chunk = std::mem::replace(&mut self.chunk, Vec::with_capacity(CHUNK));
                let start = Instant::now();
                self.sender
                    .send(chunk)
                    .map_err(|_| serde::de::Error::custom("mask rasteriser stopped"))?;
                self.timings
                    .read_blocked_ns
                    .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            selected += 1;
        }
        Ok(())
    }
}

#[pymethods]
impl CompactBbox {
    /// Extract LVIS ground-truth ignore flags (in exact compact selection order)
    /// and positive `(image_id, category_id)` pairs without materialising Python
    /// annotation dicts.
    fn lvis_gt_info(
        &self,
        py: Python<'_>,
        image_ids: Vec<i64>,
        cat_ids: Vec<i64>,
        coco_protocol: bool,
    ) -> PyResult<Option<(Vec<bool>, Vec<(i64, i64)>)>> {
        let Some(gts) = &self.ground_truth else {
            return Ok(None);
        };
        Ok(Some(py.detach(|| {
            let img_map = SlotMap::from_ids(&image_ids);
            let cat_map = SlotMap::from_ids(&cat_ids);
            let mut gt_ignore = Vec::new();
            let mut pos_pairs = Vec::new();
            let mut prev_img = 0i64;
            let mut prev_img_slot: Option<u32> = None;
            let mut have_prev = false;
            for (index, gt) in gts.iter().enumerate() {
                let (image, category) = self.ids(index);
                if !have_prev || image != prev_img {
                    prev_img = image;
                    prev_img_slot = img_map.get(image);
                    have_prev = true;
                }
                if prev_img_slot.is_some() && cat_map.get(category).is_some() {
                    gt_ignore.push(if coco_protocol { gt.crowd } else { gt.ignore });
                    pos_pairs.push((image, category));
                }
            }
            (gt_ignore, pos_pairs)
        })))
    }

    /// Filter detections under federated LVIS rules into a compact snapshot
    /// sharing the immutable JSON bytes and mask spans, without re-parsing
    /// JSON or materialising Python dicts. Preserves exact pre-filter 1-based
    /// detection IDs (`orig_ids`) and official global per-image cap order.
    fn lvis_filter(
        &self,
        py: Python<'_>,
        image_ids: Vec<i64>,
        cat_ids: Vec<i64>,
        neg_by_image: Vec<Vec<i64>>,
        pos_pairs: Vec<(i64, i64)>,
        max_det: Option<usize>,
    ) -> PyResult<Option<CompactBbox>> {
        // Filtering reorders/subsets rows relative to `self.raw`, so mask
        // extraction requires per-row `segm` spans (absent on >= 4 GiB files).
        // Packed headers require file order. Use lvis_annotations to select
        // those rows and restore their original keypoints and IDs.
        if !self.results || self.from_array || self.segm.is_none() || self.packed.is_some() {
            return Ok(None);
        }
        if neg_by_image.len() != image_ids.len() {
            return Err(PyValueError::new_err(
                "neg_by_image length must match image_ids",
            ));
        }
        Ok(Some(py.detach(|| {
            let img_map = SlotMap::from_ids(&image_ids);
            let cat_map = SlotMap::from_ids(&cat_ids);
            let n_imgs = image_ids.len();
            let n_cats = cat_ids.len();
            let words = n_cats.div_ceil(64);
            enum Verified {
                Bits { words: usize, data: Vec<u64> },
                Set(HashSet<(u32, u32)>),
            }
            impl Verified {
                #[inline]
                fn contains(&self, is: u32, cs: u32) -> bool {
                    match self {
                        Verified::Bits { words, data } => {
                            let idx = is as usize * *words + (cs as usize >> 6);
                            (data[idx] >> (cs & 63)) & 1 != 0
                        }
                        Verified::Set(set) => set.contains(&(is, cs)),
                    }
                }
            }
            let verified = if let Some(total_words) =
                n_imgs.checked_mul(words).filter(|&w| w <= 8_000_000)
            {
                let mut data = vec![0u64; total_words];
                for (is, negs) in neg_by_image.iter().enumerate() {
                    let row = is * words;
                    for &c in negs {
                        if let Some(cs) = cat_map.get(c) {
                            data[row + (cs as usize >> 6)] |= 1u64 << (cs & 63);
                        }
                    }
                }
                for &(image, category) in &pos_pairs {
                    if let (Some(is), Some(cs)) = (img_map.get(image), cat_map.get(category)) {
                        data[is as usize * words + (cs as usize >> 6)] |= 1u64 << (cs & 63);
                    }
                }
                Verified::Bits { words, data }
            } else {
                let mut set = HashSet::new();
                for (is, negs) in neg_by_image.iter().enumerate() {
                    for &c in negs {
                        if let Some(cs) = cat_map.get(c) {
                            set.insert((is as u32, cs));
                        }
                    }
                }
                for &(image, category) in &pos_pairs {
                    if let (Some(is), Some(cs)) = (img_map.get(image), cat_map.get(category)) {
                        set.insert((is, cs));
                    }
                }
                Verified::Set(set)
            };

            let mut selected: Vec<usize> = Vec::new();
            let mut prev_img = 0i64;
            let mut prev_img_slot: Option<u32> = None;
            let mut have_prev = false;
            if let Some(cap) = max_det {
                let mut by_image: Vec<Vec<usize>> = vec![Vec::new(); n_imgs];
                for index in 0..self.rows.len() {
                    let (image, _) = self.ids(index);
                    if !have_prev || image != prev_img {
                        prev_img = image;
                        prev_img_slot = img_map.get(image);
                        have_prev = true;
                    }
                    if let Some(is) = prev_img_slot {
                        by_image[is as usize].push(index);
                    }
                }
                for (is, mut indices) in by_image.into_iter().enumerate() {
                    if indices.is_empty() {
                        continue;
                    }
                    if indices.len() > cap {
                        indices.sort_by(|&a, &b| {
                            let (sa, sb) = (self.rows[a].score, self.rows[b].score);
                            sb.partial_cmp(&sa)
                                .unwrap_or_else(|| sa.is_nan().cmp(&sb.is_nan()))
                        });
                        indices.truncate(cap);
                    }
                    let is_u32 = is as u32;
                    selected.extend(indices.into_iter().filter(|&index| {
                        cat_map
                            .get(self.ids(index).1)
                            .is_some_and(|cs| verified.contains(is_u32, cs))
                    }));
                }
            } else {
                for index in 0..self.rows.len() {
                    let (image, category) = self.ids(index);
                    if !have_prev || image != prev_img {
                        prev_img = image;
                        prev_img_slot = img_map.get(image);
                        have_prev = true;
                    }
                    if let (Some(is), Some(cs)) = (prev_img_slot, cat_map.get(category)) {
                        if verified.contains(is, cs) {
                            selected.push(index);
                        }
                    }
                }
            }

            let rows: Vec<Row> = selected.iter().map(|&i| self.rows[i]).collect();
            let wide: WideIds = self
                .wide
                .as_ref()
                .map(|w| selected.iter().map(|&i| w[i]).collect());
            let boxes: Vec<[f64; 4]> = selected.iter().map(|&i| self.boxes[i]).collect();
            let segm: Option<Vec<SegmSpan>> = self.segm.as_ref().map(|spans| {
                if spans.is_empty() {
                    Vec::new()
                } else {
                    selected
                        .iter()
                        .map(|&i| spans.get(i).copied().unwrap_or(NO_SEGMENTATION))
                        .collect()
                }
            });
            let orig_ids: Vec<i64> = selected.iter().map(|&i| i as i64 + 1).collect();
            CompactBbox {
                raw: Arc::clone(&self.raw),
                packed: None,
                rows,
                wide,
                ground_truth: None,
                boxes: Arc::new(boxes),
                results: true,
                pose: Vec::new(),
                segm,
                from_array: false,
                float32: self.float32,
                orig_ids: Some(orig_ids),
            }
        })))
    }

    /// Materialize only federated detections, without building the public
    /// annotation indexes or releasing the immutable snapshot. The official
    /// global image cap precedes category/federated filtering.
    fn lvis_annotations(
        &self,
        py: Python<'_>,
        image_ids: Vec<i64>,
        categories: HashSet<i64>,
        verified: HashMap<i64, HashSet<i64>>,
        max_det: Option<usize>,
    ) -> PyResult<Option<Py<PyList>>> {
        if !self.results || self.from_array {
            return Ok(None);
        }
        let mut by_image: HashMap<i64, Vec<usize>> = HashMap::new();
        for index in 0..self.rows.len() {
            let image = self.ids(index).0;
            if verified.contains_key(&image) {
                by_image.entry(image).or_default().push(index);
            }
        }
        let mut selected = Vec::new();
        for image in image_ids {
            if let Some(indices) = by_image.get_mut(&image) {
                if let Some(cap) = max_det {
                    if indices.len() > cap {
                        // Compact JSON scores are finite; equality preserves
                        // file order, including positive/negative zero.
                        indices.sort_by(|&a, &b| {
                            self.rows[b].score.partial_cmp(&self.rows[a].score).unwrap()
                        });
                        indices.truncate(cap);
                    }
                }
                selected.extend(indices.iter().copied().filter(|&index| {
                    let category = self.ids(index).1;
                    categories.contains(&category) && verified[&image].contains(&category)
                }));
            }
        }
        let mut positions = vec![usize::MAX; self.rows.len()];
        for (position, &index) in selected.iter().enumerate() {
            positions[index] = position;
        }
        let mut visitor = SelectedAnnotations {
            py,
            positions: &positions,
            memo: HashMap::with_capacity(32),
            records: std::iter::repeat_with(|| None)
                .take(selected.len())
                .collect(),
        };
        let headers = self.annotation_bytes();
        let mut de = serde_json::Deserializer::from_slice(&headers);
        de.deserialize_seq(&mut visitor)
            .and_then(|()| de.end())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let annotations = PyList::new(py, visitor.records.into_iter().map(Option::unwrap))?;
        if let Some(points) = &self.packed {
            points.restore(&self.pose, py, &annotations, selected.iter().copied())?;
        }
        super::prepare_bbox_results(py, &annotations)?;
        for (ann, index) in annotations.iter().zip(selected) {
            // loadRes assigns IDs before filtering, not within the subset.
            ann.set_item("id", index + 1)?;
        }
        Ok(Some(annotations.unbind()))
    }

    fn annotations(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.from_array {
            return Err(PyValueError::new_err(
                "array-backed results are materialized from array_rows()",
            ));
        }
        let value = super::json::parse_bytes(py, &self.annotation_bytes())?;
        let annotations = if self.results {
            value.bind(py).clone()
        } else {
            value.bind(py).get_item("annotations")?
        };
        if self.results {
            let records = annotations.cast::<PyList>()?;
            if let Some(points) = &self.packed {
                points.restore(&self.pose, py, records, 0..self.rows.len())?;
            }
            super::prepare_bbox_results(py, records)?;
        }
        Ok(annotations.unbind())
    }
    fn valid_images(&self, images: Vec<i64>) -> bool {
        let allowed: HashSet<i64> = images.into_iter().collect();
        let mut previous = None;
        (0..self.rows.len()).all(|index| {
            let image = self.ids(index).0;
            let valid = previous == Some(image) || allowed.contains(&image);
            previous = Some(image);
            valid
        })
    }
    #[getter]
    fn from_array(&self) -> bool {
        self.from_array
    }
    #[getter]
    fn float32(&self) -> bool {
        self.float32
    }
    /// The `Nx7` `[image_id, x, y, w, h, score, category_id]` rows as float64,
    /// with integer IDs as loadRes truncated them.
    fn array_rows<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        let n = self.rows.len();
        let mut out = numpy::ndarray::Array2::<f64>::zeros((n, 7));
        for (index, mut row) in out.outer_iter_mut().enumerate() {
            let (image, category) = self.ids(index);
            let [x, y, w, h] = self.boxes[index];
            for (slot, value) in [
                image as f64,
                x,
                y,
                w,
                h,
                self.rows[index].score,
                category as f64,
            ]
            .into_iter()
            .enumerate()
            {
                row[slot] = value;
            }
        }
        numpy::IntoPyArray::into_pyarray(out, py)
    }
    #[getter]
    fn annotation_count(&self) -> usize {
        self.rows.len()
    }
    #[getter]
    fn snapshot_bytes(&self) -> usize {
        self.raw.len() + self.packed.as_ref().map_or(0, |p| p.bytes())
    }
    #[getter]
    fn column_bytes(&self) -> usize {
        self.rows.capacity() * std::mem::size_of::<Row>()
            + self
                .ground_truth
                .as_ref()
                .map_or(0, |v| v.capacity() * std::mem::size_of::<GroundTruth>())
            + self.boxes.capacity() * std::mem::size_of::<[f64; 4]>()
            + self.pose.capacity() * std::mem::size_of::<PoseRanges>()
            + self
                .wide
                .as_ref()
                .map_or(0, |v| v.capacity() * std::mem::size_of::<[i64; 2]>())
    }
}

struct SelectedAnnotations<'a, 'py> {
    py: Python<'py>,
    positions: &'a [usize],
    memo: super::json::Memo,
    records: Vec<Option<Py<PyAny>>>,
}

impl<'de> Visitor<'de> for &mut SelectedAnnotations<'_, '_> {
    type Value = ();
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a detection annotation array")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        for &position in self.positions {
            if position == usize::MAX {
                seq.next_element::<serde::de::IgnoredAny>()?;
            } else {
                self.records[position] = Some(
                    seq.next_element_seed(super::json::Builder {
                        py: self.py,
                        memo: &mut self.memo,
                    })?
                    .ok_or_else(|| serde::de::Error::custom("missing selected annotation"))?,
                );
            }
        }
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature = (path, results=false))]
pub fn load_compact_bbox(
    py: Python<'_>,
    path: &str,
    results: bool,
) -> PyResult<(Py<PyDict>, CompactBbox)> {
    let input = py
        .detach(|| packed_pose::read(path, results))
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    let raw = match input {
        packed_pose::Input::Raw(raw) => raw,
        packed_pose::Input::Packed(handle) => return Ok((PyDict::new(py).unbind(), *handle)),
    };
    let segm_spans = u32::try_from(raw.len()).is_ok_and(|n| n < u32::MAX);
    let fast = if results {
        py.detach(|| fast_results(&raw, segm_spans))
            .map(|columns| (PyDict::new(py).unbind(), columns))
    } else {
        fast_gt_dataset(py, &raw, segm_spans)
    };
    let (metadata, (rows, wide, ground_truth, boxes, pose, segm)) = match fast {
        Some(parsed) => parsed,
        None => {
            let mut de = serde_json::Deserializer::from_slice(&raw);
            let parsed = if results {
                Rows(true, raw.as_ptr() as usize, segm_spans)
                    .deserialize(&mut de)
                    .map(|rows| (PyDict::new(py).unbind(), rows))
            } else {
                Dataset {
                    py,
                    raw_base: raw.as_ptr() as usize,
                    segm_spans,
                }
                .deserialize(&mut de)
            };
            let parsed = parsed.map_err(|e| PyValueError::new_err(e.to_string()))?;
            de.end().map_err(|e| PyValueError::new_err(e.to_string()))?;
            parsed
        }
    };
    Ok((
        metadata,
        CompactBbox {
            raw: Arc::new(raw),
            packed: None,
            rows,
            wide,
            ground_truth,
            boxes: Arc::new(boxes),
            results,
            pose,
            segm: segm_spans.then_some(segm),
            from_array: false,
            float32: false,
            orig_ids: None,
        },
    ))
}

/// `int(v)` for a finite float in `i64` range, as `loadNumpyAnnotations` does.
fn truncated_id(value: f64) -> Option<i64> {
    let truncated = value.trunc();
    (value.is_finite()
        && truncated >= -9_223_372_036_854_775_808.0
        && truncated < 9_223_372_036_854_775_808.0)
        .then_some(truncated as i64)
}

fn compact_from_rows<T: Copy + Into<f64>>(
    rows: numpy::ndarray::ArrayView2<'_, T>,
    float32: bool,
) -> PyResult<CompactBbox> {
    if rows.ncols() != 7 {
        return Err(PyValueError::new_err("result arrays must have 7 columns"));
    }
    let mut columns = ColumnBuilder::new(true, 0, false);
    columns.reserve(rows.nrows());
    for row in rows.outer_iter() {
        let value = |column: usize| -> f64 { row[column].into() };
        let (Some(image), Some(category)) = (truncated_id(value(0)), truncated_id(value(6))) else {
            return Err(PyValueError::new_err(
                "image and category IDs must be finite int64 values",
            ));
        };
        columns.boxes.push([value(1), value(2), value(3), value(4)]);
        columns.push_row(image, category, value(5));
    }
    let (rows, wide, ground_truth, boxes, pose, _) = columns.finish();
    Ok(CompactBbox {
        raw: Arc::new(Vec::new()),
        packed: None,
        rows,
        wide,
        ground_truth,
        boxes: Arc::new(boxes),
        results: true,
        pose,
        // No row has a segmentation value: masks come from the boxes.
        segm: Some(Vec::new()),
        from_array: true,
        float32,
        orig_ids: None,
    })
}

/// Compact result handle from an `Nx7` float64 or float32 array of
/// `[image_id, x, y, w, h, score, category_id]`, the input `loadRes` accepts
/// besides files and lists. No Python annotation objects are created; values
/// and derived fields match `loadNumpyAnnotations` followed by `loadRes`.
#[pyfunction]
pub fn load_compact_array(data: &Bound<'_, PyAny>) -> PyResult<CompactBbox> {
    if let Ok(rows) = data.extract::<numpy::PyReadonlyArray2<'_, f64>>() {
        compact_from_rows(rows.as_array(), false)
    } else if let Ok(rows) = data.extract::<numpy::PyReadonlyArray2<'_, f32>>() {
        compact_from_rows(rows.as_array(), true)
    } else {
        Err(PyValueError::new_err(
            "expected a 2-D float64 or float32 array",
        ))
    }
}
