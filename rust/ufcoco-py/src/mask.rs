//! The `pycocotools.mask` / `pycocotools._mask` surface.
//!
//! Signatures, return dtypes and even the error messages follow the Cython
//! original, because callers do things like `rle["counts"].decode("ascii")`
//! and `mask_util.area(rle)[0]` and will break on a `str` where they expected
//! `bytes` or a `float64` where they expected `uint32`.

use numpy::ndarray::{Array1, Array2, Array3, ArrayViewD, ShapeBuilder};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rayon::prelude::*;
use ufcoco_core::rle::{self, Rle, RleEncoder};

/// Build the `{"size": [h, w], "counts": b"..."}` dict pycocotools returns.
///
/// `counts` must be `bytes`: downstream code decodes it, and handing back a
/// `str` is the single most common way a drop-in replacement breaks callers.
pub fn rle_to_dict<'py>(py: Python<'py>, r: &Rle) -> PyResult<Bound<'py, PyDict>> {
    rle_bytes_to_dict(py, r.h, r.w, &r.to_string())
}

#[inline]
fn rle_bytes_to_dict<'py>(
    py: Python<'py>,
    h: u32,
    w: u32,
    counts: &[u8],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(intern!(py, "size"), [h as u64, w as u64])?;
    d.set_item(intern!(py, "counts"), PyBytes::new(py, counts))?;
    Ok(d)
}

/// Read one RLE out of a Python object.
///
/// Accepts both the compressed form (`counts` as `bytes`/`str`) and the
/// uncompressed form (`counts` as a list of ints). pycocotools only accepts
/// the former here and raises on the latter; accepting both is strictly more
/// permissive and cannot change a result that pycocotools would have produced.
pub fn rle_from_any(obj: &Bound<'_, PyAny>) -> PyResult<Rle> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("expected an RLE dict with 'size' and 'counts'"))?;
    let size: Vec<u64> = dict
        .get_item("size")?
        .ok_or_else(|| PyValueError::new_err("RLE dict is missing 'size'"))?
        .extract()?;
    if size.len() != 2 {
        return Err(PyValueError::new_err("RLE 'size' must be [h, w]"));
    }
    let (h, w) = (size[0] as u32, size[1] as u32);
    let counts = dict
        .get_item("counts")?
        .ok_or_else(|| PyValueError::new_err("RLE dict is missing 'counts'"))?;

    if let Ok(b) = counts.cast::<PyBytes>() {
        return Ok(Rle::from_str(b.as_bytes(), h, w));
    }
    if let Ok(s) = counts.extract::<String>() {
        return Ok(Rle::from_str(s.as_bytes(), h, w));
    }
    let cnts: Vec<u32> = counts
        .extract()
        .map_err(|_| PyTypeError::new_err("RLE 'counts' must be bytes, str, or a list of ints"))?;
    Ok(Rle::new(h, w, cnts))
}

fn rles_from_seq(objs: &Bound<'_, PyAny>) -> PyResult<Vec<Rle>> {
    let list = objs.try_iter()?;
    let mut out = Vec::new();
    for item in list {
        out.push(rle_from_any(&item?)?);
    }
    Ok(out)
}

/// A C-order plane stores adjacent columns together. Record only vertical
/// transitions, then emit in COCO column order. A dense column abandons the
/// bounded scratch and uses the general tiled encoder.
#[cfg(target_arch = "x86_64")]
fn sparse_plane(data: &[u8], h: usize, w: usize) -> Option<Vec<u8>> {
    if h < 32 || w < 64 || w > 4096 || h > u16::MAX as usize {
        return None;
    }
    let mut changes = vec![[0u16; 32]; w];
    let mut lengths = vec![0u8; w];
    let record = |pos: usize| -> Option<()> {
        let col = pos % w;
        let n = &mut lengths[col];
        *changes[col].get_mut(*n as usize)? = (1 + pos / w) as u16;
        *n += 1;
        Some(())
    };
    // Compare two flat streams one row apart. Across a row boundary the
    // same offset still names the pixel immediately below its predecessor.
    let n = data.len() - w;
    rle::visit_changes(data, w, record)?;
    let mut counts = Vec::with_capacity(w * 2);
    let mut last = 0;
    let mut before = 0;
    for col in 0..w {
        let base = (col * h) as u32;
        // At y=0 the predecessor is the previous column's last row,
        // except for the implicit background byte at the very start.
        if data[col] != before {
            counts.push(base - last);
            last = base;
        }
        before = data[n + col];
        for &y in &changes[col][..lengths[col] as usize] {
            let pos = base + u32::from(y);
            counts.push(pos - last);
            last = pos;
        }
    }
    counts.push(data.len() as u32 - last);
    let mut out = Vec::new();
    rle::encode_counts_to_string(&counts, &mut out);
    Some(out)
}

/// Transpose sixteen rows of sixteen adjacent bytes. Each unpack doubles
/// the number of consecutive rows per lane, keeping the columns in order.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn transpose(data: &[u8], stride: usize) -> [[u8; 16]; 16] {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is baseline on x86-64. Every row is bounds-checked and
    // __m128i has exactly the same size and valid bit patterns as [u8; 16].
    unsafe {
        let mut rows = [_mm_setzero_si128(); 16];
        for (i, row) in rows.iter_mut().enumerate() {
            let bytes = &data[i * stride..i * stride + 16];
            *row = _mm_loadu_si128(bytes.as_ptr().cast());
        }
        macro_rules! stage {
            ($width:expr, $lo:ident, $hi:ident) => {
                for group in rows.chunks_exact_mut(2 * $width) {
                    let mut merged = [_mm_setzero_si128(); 2 * $width];
                    for i in 0..$width {
                        let (a, b) = (group[i], group[i + $width]);
                        merged[2 * i] = $lo(a, b);
                        merged[2 * i + 1] = $hi(a, b);
                    }
                    group.copy_from_slice(&merged);
                }
            };
        }
        stage!(1, _mm_unpacklo_epi8, _mm_unpackhi_epi8);
        stage!(2, _mm_unpacklo_epi16, _mm_unpackhi_epi16);
        stage!(4, _mm_unpacklo_epi32, _mm_unpackhi_epi32);
        stage!(8, _mm_unpacklo_epi64, _mm_unpackhi_epi64);
        std::mem::transmute::<[__m128i; 16], [[u8; 16]; 16]>(rows)
    }
}

/// A full tile contains 16 / N pixels per row, each with N interleaved
/// planes. Feed the encoder successive columns without a whole-image copy.
#[cfg(target_arch = "x86_64")]
fn encode_tiled<const N: usize>(
    data: &[u8],
    h: usize,
    w: usize,
    i0: usize,
    i1: usize,
) -> Vec<RleEncoder> {
    let columns = 16 / N;
    let mut encoders: Vec<_> = (i0..i1).map(|_| RleEncoder::new()).collect();
    let mut strip = vec![0u8; h * columns * (i1 - i0)];
    for x in (0..w).step_by(columns) {
        let width = columns.min(w - x);
        let full = if width == columns { h / 16 * 16 } else { 0 };
        for y in (0..full).step_by(16) {
            let tile = transpose(&data[(y * w + x) * N..], w * N);
            for plane in i0..i1 {
                for dx in 0..columns {
                    let start = ((plane - i0) * columns + dx) * h + y;
                    strip[start..start + 16].copy_from_slice(&tile[dx * N + plane]);
                }
            }
        }
        for (b, enc) in encoders.iter_mut().enumerate() {
            let start = b * columns * h;
            let dst = &mut strip[start..start + width * h];
            for dx in 0..width {
                for y in full..h {
                    dst[dx * h + y] = data[(y * w + x + dx) * N + i0 + b];
                }
            }
            enc.push_slice(dst);
        }
    }
    encoders
}

/// Encode a batch of planes `i0..i1` (`1 <= i1 - i0 <= 8`) from a C-contiguous
/// `(h, w, n)` array using 16x8 L1-resident tiles streamed into [`RleEncoder`]s.
fn encode_c_planes(
    data: &[u8],
    h: usize,
    w: usize,
    n: usize,
    i0: usize,
    i1: usize,
) -> Vec<Vec<u8>> {
    #[cfg(target_arch = "x86_64")]
    if n == 1 {
        if let Some(bytes) = sparse_plane(data, h, w) {
            return vec![bytes];
        }
    }
    #[cfg(target_arch = "x86_64")]
    let encoders = match n {
        1 if w >= 16 => encode_tiled::<1>(data, h, w, i0, i1),
        2 if w >= 8 => encode_tiled::<2>(data, h, w, i0, i1),
        4 if w >= 4 => encode_tiled::<4>(data, h, w, i0, i1),
        8 if w >= 2 => encode_tiled::<8>(data, h, w, i0, i1),
        _ => encode_strips(data, h, w, n, i0, i1),
    };
    #[cfg(not(target_arch = "x86_64"))]
    let encoders = encode_strips(data, h, w, n, i0, i1);
    encoders
        .into_iter()
        .map(|enc| {
            let cnts = enc.finish();
            let mut s = Vec::new();
            rle::encode_counts_to_string(&cnts, &mut s);
            s
        })
        .collect()
}

fn encode_strips(
    data: &[u8],
    h: usize,
    w: usize,
    n: usize,
    i0: usize,
    i1: usize,
) -> Vec<RleEncoder> {
    const STRIP: usize = 8;
    const YBLOCK: usize = 16;
    let batch = i1 - i0;
    debug_assert!((1..=8).contains(&batch));
    let mut encoders: Vec<RleEncoder> = (0..batch).map(|_| RleEncoder::new()).collect();
    let mut strip = vec![0u8; batch * STRIP * h];
    let mut tile = [[[0u8; YBLOCK]; STRIP]; 8];
    let h_full = (h / YBLOCK) * YBLOCK;

    for x0 in (0..w).step_by(STRIP) {
        let cols = (w - x0).min(STRIP);
        let plane_stride = cols * h;
        if cols == STRIP {
            // Transpose 16x8 blocks inside a 1 KiB stack tile and flush
            // 16-byte contiguous column segments into `strip`.
            for y0 in (0..h_full).step_by(YBLOCK) {
                for dy in 0..YBLOCK {
                    let row_base = ((y0 + dy) * w + x0) * n + i0;
                    for dx in 0..STRIP {
                        let px = &data[row_base + dx * n..row_base + dx * n + batch];
                        for b in 0..batch {
                            tile[b][dx][dy] = px[b];
                        }
                    }
                }
                for b in 0..batch {
                    let dst_plane = &mut strip[b * plane_stride..(b + 1) * plane_stride];
                    for dx in 0..STRIP {
                        let off = dx * h + y0;
                        dst_plane[off..off + YBLOCK].copy_from_slice(&tile[b][dx]);
                    }
                }
            }
            for y in h_full..h {
                let row_base = (y * w + x0) * n + i0;
                for dx in 0..STRIP {
                    let px = &data[row_base + dx * n..row_base + dx * n + batch];
                    let col_off = dx * h + y;
                    for b in 0..batch {
                        strip[b * plane_stride + col_off] = px[b];
                    }
                }
            }
        } else {
            for y in 0..h {
                let row_base = (y * w + x0) * n + i0;
                for dx in 0..cols {
                    let px = &data[row_base + dx * n..row_base + dx * n + batch];
                    let col_off = dx * h + y;
                    for b in 0..batch {
                        strip[b * plane_stride + col_off] = px[b];
                    }
                }
            }
        }
        for (b, enc) in encoders.iter_mut().enumerate() {
            enc.push_slice(&strip[b * plane_stride..(b + 1) * plane_stride]);
        }
    }
    encoders
}

/// Keep the array borrow alive through the last Rayon read, including for
/// reversed views. ArrayView supplies Sync and ties the pointer to the borrow.
struct StridedMask<'a>(ArrayViewD<'a, u8>);

impl StridedMask<'_> {
    fn encode_plane(&self, i: usize, col_buf: &mut Vec<u8>) -> Vec<u8> {
        let mut enc = RleEncoder::new();
        let (h, w) = (self.0.shape()[0], self.0.shape()[1]);
        let strides = self.0.strides();
        let (sy, sx) = (strides[0], strides[1]);
        // SAFETY: `0 <= i < n`, `0 <= x < w`, `0 <= y < h` are guaranteed by
        // `ArrayViewD`'s shape and strides for non-empty arrays.
        let plane_ptr = unsafe { self.0.as_ptr().offset(i as isize * strides[2]) };
        if sy == 1 {
            for x in 0..w {
                let col =
                    unsafe { std::slice::from_raw_parts(plane_ptr.offset(x as isize * sx), h) };
                enc.push_slice(col);
            }
        } else {
            col_buf.resize(h, 0);
            for x in 0..w {
                let col_ptr = unsafe { plane_ptr.offset(x as isize * sx) };
                for (y, dst) in col_buf.iter_mut().enumerate() {
                    *dst = unsafe { *col_ptr.offset(y as isize * sy) };
                }
                enc.push_slice(col_buf);
            }
        }
        let cnts = enc.finish();
        let mut s = Vec::new();
        rle::encode_counts_to_string(&cnts, &mut s);
        s
    }
}

#[pyfunction]
pub fn encode<'py>(
    py: Python<'py>,
    mask: PyReadonlyArrayDyn<'py, u8>,
) -> PyResult<Bound<'py, PyList>> {
    let arr = mask.as_array();
    if arr.ndim() != 3 {
        return Err(PyValueError::new_err(
            "mask must be a 3-D (h, w, n) uint8 array",
        ));
    }
    let (h, w, n) = (arr.shape()[0], arr.shape()[1], arr.shape()[2]);
    let (h32, w32) = (h as u32, w as u32);
    let out = PyList::empty(py);
    if n == 0 {
        return Ok(out);
    }
    if h == 0 || w == 0 {
        for _ in 0..n {
            out.append(rle_bytes_to_dict(py, h32, w32, b"0")?)?;
        }
        return Ok(out);
    }

    let plane_len = h * w;
    let threads = rayon::current_num_threads();
    let parallel = n >= 2 && plane_len * n >= 65_536 && threads > 1;

    // Reversing the axes makes Fortran-contiguous storage standard layout.
    // Borrow it directly; D-FINE/TorchMetrics already provide this layout.
    let fortran = arr.view().reversed_axes();
    if let Some(data) = fortran.as_slice() {
        if parallel {
            let encoded: Vec<Vec<u8>> = (0..n)
                .into_par_iter()
                .map_init(
                    || Vec::with_capacity(256),
                    |cnts, i| {
                        let mut s = Vec::new();
                        rle::encode_plane(&data[i * plane_len..(i + 1) * plane_len], cnts, &mut s);
                        s
                    },
                )
                .collect();
            for s in &encoded {
                out.append(rle_bytes_to_dict(py, h32, w32, s)?)?;
            }
        } else {
            let mut cnts = Vec::with_capacity(256);
            let mut s = Vec::new();
            for i in 0..n {
                rle::encode_plane(&data[i * plane_len..(i + 1) * plane_len], &mut cnts, &mut s);
                out.append(rle_bytes_to_dict(py, h32, w32, &s)?)?;
            }
        }
        return Ok(out);
    }

    // Standard C-contiguous `(h, w, n)` layout: stream L1-resident column
    // strips directly into RLE encoders without allocating a full transpose.
    if let Some(data) = arr.as_slice() {
        let encoded: Vec<Vec<u8>> = if parallel {
            let batch = n.div_ceil(threads).clamp(1, 8);
            let ranges: Vec<(usize, usize)> = (0..n)
                .step_by(batch)
                .map(|i0| (i0, (i0 + batch).min(n)))
                .collect();
            ranges
                .into_par_iter()
                .flat_map(|(i0, i1)| encode_c_planes(data, h, w, n, i0, i1))
                .collect()
        } else {
            let mut all = Vec::with_capacity(n);
            for i0 in (0..n).step_by(8) {
                all.extend(encode_c_planes(data, h, w, n, i0, (i0 + 8).min(n)));
            }
            all
        };
        for s in &encoded {
            out.append(rle_bytes_to_dict(py, h32, w32, s)?)?;
        }
        return Ok(out);
    }

    // General strided `(h, w, n)` layout (e.g. sliced or reversed views).
    let view = StridedMask(arr);
    let encoded: Vec<Vec<u8>> = if parallel {
        (0..n)
            .into_par_iter()
            .map_init(Vec::new, |col_buf, i| view.encode_plane(i, col_buf))
            .collect()
    } else {
        let mut col_buf = Vec::new();
        (0..n).map(|i| view.encode_plane(i, &mut col_buf)).collect()
    };
    for s in &encoded {
        out.append(rle_bytes_to_dict(py, h32, w32, s)?)?;
    }
    Ok(out)
}

#[pyfunction]
pub fn decode<'py>(
    py: Python<'py>,
    rle_objs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let rles = rles_from_seq(rle_objs)?;
    if rles.is_empty() {
        return Err(PyIndexError::new_err("decode() needs at least one RLE"));
    }
    let (h, w) = (rles[0].h as usize, rles[0].w as usize);
    let n = rles.len();
    let mut data = vec![0u8; h * w * n];
    for (i, r) in rles.iter().enumerate() {
        r.decode_into(&mut data[i * h * w..(i + 1) * h * w]);
    }
    // Fortran order: pycocotools reshapes with order='F' and callers index
    // [:, :, k].
    let arr = Array3::from_shape_vec((h, w, n).f(), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (rle_objs, intersect=0))]
pub fn merge<'py>(
    py: Python<'py>,
    rle_objs: &Bound<'py, PyAny>,
    intersect: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let rles = rles_from_seq(rle_objs)?;
    let m = rle::merge(&rles, intersect != 0);
    rle_to_dict(py, &m)
}

#[pyfunction]
pub fn area<'py>(py: Python<'py>, rle_objs: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let rles = rles_from_seq(rle_objs)?;
    // uint32, matching the C `uint` the reference returns. Callers compare
    // these against annotation areas, and float64 would silently widen.
    let a: Array1<u32> = Array1::from_iter(rles.iter().map(|r| r.area()));
    Ok(a.into_pyarray(py).into_any())
}

#[pyfunction]
#[pyo3(name = "toBbox")]
pub fn to_bbox<'py>(
    py: Python<'py>,
    rle_objs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rles = rles_from_seq(rle_objs)?;
    let n = rles.len();
    let mut data = Vec::with_capacity(n * 4);
    for r in &rles {
        data.extend_from_slice(&r.to_bbox());
    }
    let arr =
        Array2::from_shape_vec((n, 4), data).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Either a stack of boxes or a stack of masks — `iou` accepts both, and both
/// sides must be the same kind.
enum IouOperand {
    Boxes(Vec<[f64; 4]>),
    Masks(Vec<Rle>),
}

impl IouOperand {
    fn len(&self) -> usize {
        match self {
            IouOperand::Boxes(v) => v.len(),
            IouOperand::Masks(v) => v.len(),
        }
    }
}

fn preproc(obj: &Bound<'_, PyAny>) -> PyResult<IouOperand> {
    // An Nx4 float array (or anything that converts to one) is boxes.
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<f64>>() {
        let a = arr.as_array();
        if a.ndim() != 2 || a.shape()[1] != 4 {
            return Err(PyValueError::new_err(
                "numpy ndarray input is only for *bounding boxes* and should have Nx4 dimension",
            ));
        }
        let mut v = Vec::with_capacity(a.shape()[0]);
        for r in 0..a.shape()[0] {
            v.push([a[[r, 0]], a[[r, 1]], a[[r, 2]], a[[r, 3]]]);
        }
        return Ok(IouOperand::Boxes(v));
    }
    let items: Vec<Bound<'_, PyAny>> = obj.try_iter()?.collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Ok(IouOperand::Boxes(Vec::new()));
    }
    if items[0].cast::<PyDict>().is_ok() {
        let mut v = Vec::with_capacity(items.len());
        for it in &items {
            v.push(rle_from_any(it)?);
        }
        return Ok(IouOperand::Masks(v));
    }
    let mut v = Vec::with_capacity(items.len());
    for it in &items {
        let b: Vec<f64> = it.extract().map_err(|_| {
            PyValueError::new_err("list input can be bounding box (Nx4) or RLEs ([RLE])")
        })?;
        if b.len() != 4 {
            return Err(PyValueError::new_err(
                "list input can be bounding box (Nx4) or RLEs ([RLE])",
            ));
        }
        v.push([b[0], b[1], b[2], b[3]]);
    }
    Ok(IouOperand::Boxes(v))
}

#[pyfunction]
pub fn iou<'py>(
    py: Python<'py>,
    dt: &Bound<'py, PyAny>,
    gt: &Bound<'py, PyAny>,
    iscrowd: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let d = preproc(dt)?;
    let g = preproc(gt)?;
    let (m, n) = (d.len(), g.len());
    if m == 0 || n == 0 {
        // pycocotools returns a plain empty list here, and cocoeval checks
        // `len(ious) == 0`, so an empty ndarray would not be equivalent.
        return Ok(PyList::empty(py).into_any());
    }
    let crowd: Vec<u8> = iscrowd
        .try_iter()?
        .map(|x| x?.extract::<i64>().map(|v| v as u8))
        .collect::<PyResult<_>>()?;

    let mut out = vec![0.0f64; m * n];
    match (&d, &g) {
        (IouOperand::Boxes(dv), IouOperand::Boxes(gv)) => rle::bb_iou(dv, gv, &crowd, &mut out),
        (IouOperand::Masks(dv), IouOperand::Masks(gv)) => rle::rle_iou(dv, gv, &crowd, &mut out),
        _ => {
            return Err(PyTypeError::new_err(
                "The dt and gt should have the same data type, either RLEs, list or np.ndarray",
            ))
        }
    }
    let arr =
        Array2::from_shape_vec((m, n), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py).into_any())
}

#[pyfunction]
#[pyo3(name = "frBbox")]
pub fn fr_bbox<'py>(
    py: Python<'py>,
    bb: &Bound<'py, PyAny>,
    h: u32,
    w: u32,
) -> PyResult<Bound<'py, PyList>> {
    let boxes = match preproc(bb)? {
        IouOperand::Boxes(v) => v,
        IouOperand::Masks(_) => return Err(PyTypeError::new_err("expected bounding boxes")),
    };
    let out = PyList::empty(py);
    for b in &boxes {
        out.append(rle_to_dict(py, &rle::rle_fr_bbox(b, h, w))?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "frPoly")]
pub fn fr_poly<'py>(
    py: Python<'py>,
    poly: &Bound<'py, PyAny>,
    h: u32,
    w: u32,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for p in poly.try_iter()? {
        let xy: Vec<f64> = p?.extract()?;
        out.append(rle_to_dict(py, &rle::rle_fr_poly(&xy, h, w))?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "frUncompressedRLE")]
pub fn fr_uncompressed<'py>(
    py: Python<'py>,
    uc: &Bound<'py, PyAny>,
    _h: u32,
    _w: u32,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for item in uc.try_iter()? {
        let item = item?;
        let dict = item
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("expected uncompressed RLE dicts"))?;
        let size: Vec<u64> = dict
            .get_item("size")?
            .ok_or_else(|| PyValueError::new_err("RLE dict is missing 'size'"))?
            .extract()?;
        let cnts: Vec<u32> = dict
            .get_item("counts")?
            .ok_or_else(|| PyValueError::new_err("RLE dict is missing 'counts'"))?
            .extract()?;
        // Note the reference uses the *annotation's* size, not the h/w
        // arguments; passing a mismatched h/w is silently ignored upstream
        // and we keep that.
        let r = rle::rle_fr_uncompressed(&cnts, size[0] as u32, size[1] as u32);
        out.append(rle_to_dict(py, &r)?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(name = "frPyObjects")]
pub fn fr_py_objects<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    h: u32,
    w: u32,
) -> PyResult<Bound<'py, PyAny>> {
    // The dispatch below mirrors the Cython original branch for branch,
    // including the "a bare list of 4 numbers is one box, a bare list of more
    // is one polygon" rule that makes a 2-point polygon impossible to express.
    if obj.extract::<PyReadonlyArrayDyn<f64>>().is_ok() {
        return Ok(fr_bbox(py, obj, h, w)?.into_any());
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        if dict.contains("counts")? && dict.contains("size")? {
            let l = PyList::empty(py);
            l.append(dict)?;
            let objs = fr_uncompressed(py, l.as_any(), h, w)?;
            return objs.get_item(0);
        }
        return Err(PyTypeError::new_err("input type is not supported."));
    }
    let items: Vec<Bound<'py, PyAny>> = obj.try_iter()?.collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Ok(PyList::empty(py).into_any());
    }
    let first = &items[0];
    if let Ok(d) = first.cast::<PyDict>() {
        if d.contains("counts")? && d.contains("size")? {
            return Ok(fr_uncompressed(py, obj, h, w)?.into_any());
        }
    }
    if first.extract::<f64>().is_ok() {
        // A flat list of numbers: 4 means one box, more means one polygon.
        let flat: Vec<f64> = obj.extract()?;
        return if flat.len() == 4 {
            let r = rle::rle_fr_bbox(&[flat[0], flat[1], flat[2], flat[3]], h, w);
            Ok(rle_to_dict(py, &r)?.into_any())
        } else {
            let r = rle::rle_fr_poly(&flat, h, w);
            Ok(rle_to_dict(py, &r)?.into_any())
        };
    }
    let inner_len = first.len()?;
    if inner_len == 4 {
        Ok(fr_bbox(py, obj, h, w)?.into_any())
    } else {
        Ok(fr_poly(py, obj, h, w)?.into_any())
    }
}

/// Extension: boundary mask of an RLE, for Boundary IoU.
#[pyfunction]
#[pyo3(name = "toBoundary", signature = (rle_objs, dilation_ratio=0.02))]
pub fn to_boundary<'py>(
    py: Python<'py>,
    rle_objs: &Bound<'py, PyAny>,
    dilation_ratio: f64,
) -> PyResult<Bound<'py, PyList>> {
    let rles = rles_from_seq(rle_objs)?;
    let out = PyList::empty(py);
    for r in &rles {
        out.append(rle_to_dict(py, &rle::rle_to_boundary(r, dilation_ratio))?)?;
    }
    Ok(out)
}
