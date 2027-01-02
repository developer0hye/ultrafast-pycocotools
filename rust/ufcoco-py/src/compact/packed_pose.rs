//! Bounded reads for large prediction arrays of numeric poses.
//! Keep all non-pose fields as JSON, with an empty array at each original key.
//! Never map mutable files or depend on the source path after loadRes.
use super::*;
use std::fs::File;
use std::io::{self, Read, Seek};

const WINDOW: usize = 4 << 20;
const PROBE: usize = 16 << 10;

pub(super) enum Input {
    Raw(Vec<u8>),
    Packed(Box<CompactBbox>),
}

/// One independently decodable block per worker chunk, in file order.
/// Each record is [shared prefix length][remaining JSON with []][packed digits].
/// PoseRanges stores the block, packed byte offset and original array length
/// including brackets. An evaluator can read any pose without visiting earlier
/// rows. Only materializing annotations needs to reconstruct shared prefixes.
pub(super) struct Points(Vec<Vec<u8>>);

// The input is the interior of a checked flat JSON number array. Each
// character needs just four bits. Spaces, tabs and newlines are equivalent
// here, as are 'e' and 'E'. The low nibble of 0..9 and +,-. is unique.
// Clamp whitespace to code 10 and both exponent markers to 15. Nothing
// rounds or converts the numbers, even when they have hundreds of digits.
#[inline(always)]
fn code(b: u8) -> u8 {
    b.clamp(0x2a, 0x3f) & 15
}

#[inline(always)]
fn character(n: u8) -> u8 {
    // Keep the two exceptions branchless. With nested conditionals LLVM
    // emits a branch per character on Apple silicon instead of vectorizing.
    // 0..9 add '0', 11..14 add ' '. Code 10 is a space and 15 is 'e'.
    let ascii = n + b'0' - (u8::from(n >= 10) << 4);
    ascii - 10 * u8::from(n == 10) + (b'e' - (b' ' + 15)) * u8::from(n == 15)
}

// Pair the two halves of each 32-byte group so the compiler can vectorize
// contiguous byte loads and stores on both x86 and ARM. No padded reads.
fn pack(raw: &[u8], dst: &mut Vec<u8>) {
    let mut src = raw.chunks_exact(32);
    for a in src.by_ref() {
        let mut b = [0u8; 16];
        for i in 0..16 {
            b[i] = code(a[i]) | code(a[i + 16]) << 4;
        }
        dst.extend_from_slice(&b);
    }
    let mut tail = src.remainder().chunks_exact(2);
    for pair in tail.by_ref() {
        dst.push(code(pair[0]) | code(pair[1]) << 4);
    }
    if let [b] = tail.remainder() {
        dst.push(code(*b));
    }
}

impl Points {
    pub(super) fn bytes(&self) -> usize {
        self.0.iter().map(Vec::len).sum()
    }

    pub(super) fn headers(&self, rows: &[PoseRanges]) -> Vec<u8> {
        let mut out = vec![b'['];
        let mut prev = 0;
        let mut start = 0;
        let mut block = 0;
        for r in rows {
            let buf = &self.0[r.block as usize];
            if block != r.block {
                start = 0;
                block = r.block;
            }
            let p = r.points.0 as usize;
            let common = buf[start] as usize;
            let pos = out.len();
            out.extend_from_within(prev..prev + common);
            prev = pos;
            out.extend_from_slice(&buf[start + 1..p]);
            out.push(b',');
            start = p + (r.points.1 as usize - 2).div_ceil(2);
        }
        *out.last_mut().unwrap() = b']';
        out
    }

    pub(super) fn unpack<'a>(&self, r: &PoseRanges, scratch: &'a mut Vec<u8>) -> &'a [u8] {
        let n = r.points.1 as usize - 2;
        let packed = &self.0[r.block as usize][r.points.0 as usize..][..n.div_ceil(2)];
        scratch.resize(n + 2, 0);
        scratch[0] = b'[';
        const CHARS: &[u8; 16] = b"0123456789 +,-.e";
        let mut dst = scratch[1..1 + n].chunks_exact_mut(32);
        for (a, b) in packed.chunks_exact(16).zip(dst.by_ref()) {
            for i in 0..16 {
                b[i] = character(a[i] & 15);
                b[i + 16] = character(a[i] >> 4);
            }
        }
        for (i, b) in dst.into_remainder().iter_mut().enumerate() {
            let byte = packed[n / 32 * 16 + i / 2];
            *b = CHARS[(byte >> (4 * (i % 2)) & 15) as usize];
        }
        scratch[n + 1] = b']';
        scratch
    }

    pub(super) fn restore(
        &self,
        pose: &[PoseRanges],
        py: Python<'_>,
        rows: &Bound<'_, PyList>,
        indices: impl Iterator<Item = usize>,
    ) -> PyResult<()> {
        let mut scratch = Vec::new();
        for (ann, index) in rows.iter().zip(indices) {
            let bytes = self.unpack(&pose[index], &mut scratch);
            ann.set_item("keypoints", super::super::json::parse_bytes(py, bytes)?)?;
        }
        Ok(())
    }
}

pub(super) fn read(path: &str, results: bool) -> io::Result<Input> {
    if !results {
        return std::fs::read(path).map(Input::Raw);
    }
    let mut file = File::open(path)?;
    let size = file
        .metadata()
        .ok()
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());
    let mut raw = Vec::new();
    if (PARALLEL_RESULTS_BYTES as u64..u32::MAX as u64).contains(&size) {
        let len = size as usize;
        (&mut file).take(PROBE as u64).read_to_end(&mut raw)?;
        let first = skip_whitespace(&raw, 0);
        let start = skip_whitespace(&raw, first + 1);
        if raw.get(first) == Some(&b'[') && probe(&raw, start) {
            // Only a complete, checked parse can publish a packed handle.
            // Rewind the same file descriptor on any unsupported record.
            if let Some(handle) = stream(&mut file, &mut raw, start, len) {
                return Ok(Input::Packed(Box::new(handle)));
            }
            file.rewind()?;
            raw.clear();
        }
    }
    file.read_to_end(&mut raw)?;
    Ok(Input::Raw(raw))
}

fn probe(raw: &[u8], start: usize) -> bool {
    parse_record_fast(raw, start, raw.as_ptr() as usize, true, true)
        .is_some_and(|(rec, _)| eligible(&rec))
}

// parse_record_fast checked the complete array with scan_number_array_checked.
// No other field may have a range pointing into the temporary read window.
fn eligible(rec: &FastRecord) -> bool {
    rec.pose_points != NO_SPAN && rec.segm == NO_SEGMENTATION && rec.pose_count == NO_SPAN
}

struct Part {
    data: Vec<u8>,
    rows: ColumnBuilder,
}

impl Part {
    fn parse(raw: &[u8], last: bool) -> Option<Self> {
        let base = raw.as_ptr() as usize;
        let mut rows = ColumnBuilder::new(true, base, true);
        let mut values = Vec::with_capacity(raw.len() * 3 / 5);
        let mut previous: &[u8] = &[];
        let mut pos = 0;
        loop {
            let (mut rec, end) = parse_record_fast(raw, pos, base, true, true)?;
            if !eligible(&rec) {
                return None;
            }
            let (offset, length) = rec.pose_points;
            let lo = offset as usize + 1;
            let hi = offset as usize + length as usize - 1;
            let prefix = &raw[pos..lo];
            // Consecutive detections often share image ID, filename, category
            // and keys. Reuse only byte-identical chunks of the last prefix.
            let mut common = 0;
            while common + 16 <= prefix.len().min(previous.len()).min(255)
                && previous[common..common + 16] == prefix[common..common + 16]
            {
                common += 16;
            }
            values.push(common as u8);
            values.extend_from_slice(&prefix[common..]);
            values.extend_from_slice(&raw[hi..end]);
            previous = prefix;
            rec.pose_points.0 = values.len() as u32;
            pack(&raw[lo..hi], &mut values);
            rows.push_fast(rec).ok()?;
            if pos == 0 {
                rows.reserve(raw.len() / end + 32);
            }
            let delim = skip_whitespace(raw, end);
            match raw.get(delim)? {
                b',' => {
                    pos = skip_whitespace(raw, delim + 1);
                    if pos == raw.len() && !last {
                        break;
                    }
                }
                b']' if last && skip_whitespace(raw, delim + 1) == raw.len() => {
                    break;
                }
                _ => return None,
            }
        }
        Some(Self { data: values, rows })
    }
}

fn stream(file: &mut File, buffer: &mut Vec<u8>, first: usize, size: usize) -> Option<CompactBbox> {
    let mut remaining = size - buffer.len();
    let mut pos = first;
    let mut values = Vec::new();
    let mut builders = Vec::new();
    // A full read advances by at least WINDOW - PROBE. Even a 4 GiB
    // input with eight pieces per window fits in the u16 block index.
    let workers = rayon::current_num_threads().min(8);
    let mut used = buffer.len();
    buffer.resize(WINDOW, 0);
    loop {
        let add = (WINDOW - used).min(remaining);
        file.read_exact(&mut buffer[used..used + add]).ok()?;
        remaining -= add;
        let last = remaining == 0;
        // End at a proposed record boundary. Parsing both sides confirms the
        // separator and the next '{', even for delimiter-like text in strings.
        let end = if last {
            used + add
        } else {
            candidate_record_start(buffer, WINDOW - PROBE)?
        };
        let mut starts = vec![pos];
        for i in 1..workers {
            let at = pos + (end - pos) * i / workers;
            if let Some(start) = candidate_record_start(&buffer[..end], at) {
                if start > *starts.last()? {
                    starts.push(start);
                }
            }
        }
        starts.push(end);
        let pieces: Vec<_> = if starts.len() == 2 {
            vec![Part::parse(&buffer[pos..end], last)]
        } else {
            starts
                .par_windows(2)
                .map(|w| Part::parse(&buffer[w[0]..w[1]], last && w[1] == end))
                .collect()
        };
        for piece in pieces {
            let mut piece = piece?;
            let block = u16::try_from(values.len()).ok()?;
            for row in &mut piece.rows.pose {
                row.block = block;
            }
            values.push(piece.data);
            builders.push(piece.rows);
        }
        if last {
            break;
        }
        buffer.copy_within(end.., 0);
        used = buffer.len() - end;
        pos = 0;
    }
    if file.read(&mut [0]).ok()? != 0 {
        return None;
    }
    let (rows, wide, ground_truth, boxes, pose, segm) = concatenate(builders, true, 0, true);
    Some(CompactBbox {
        raw: Arc::new(Vec::new()),
        packed: Some(Points(values)),
        rows,
        wide,
        ground_truth,
        boxes: Arc::new(boxes),
        results: true,
        pose,
        segm: Some(segm),
        from_array: false,
        float32: false,
        orig_ids: None,
    })
}
