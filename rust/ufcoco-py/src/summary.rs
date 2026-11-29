//! Gather valid summary values without dense advanced-index and mask copies.
//! NumPy still performs the mean on this same C-order sequence, preserving its
//! floating-point reduction order rather than introducing a different sum.
use numpy::ndarray::{Ix4, Ix5};
use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn summary_values<'py>(
    py: Python<'py>,
    array: PyReadonlyArrayDyn<'py, f64>,
    thresholds: Vec<usize>,
    categories: Vec<usize>,
    area: usize,
    max_det: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if !array.is_aligned() {
        return Err(PyValueError::new_err("summary array must be aligned"));
    }
    let a = array.as_array();
    let shape = a.shape();
    if !(shape.len() == 4 || shape.len() == 5) {
        return Err(PyValueError::new_err(
            "summary array must have four or five axes",
        ));
    }
    let n = shape.len();
    if thresholds.iter().any(|&t| t >= shape[0])
        || categories.iter().any(|&k| k >= shape[n - 3])
        || area >= shape[n - 2]
        || max_det >= shape[n - 1]
    {
        return Err(PyValueError::new_err(
            "summary selection is outside the array",
        ));
    }
    let mut values = Vec::new();
    if n == 5 {
        let a = a.into_dimensionality::<Ix5>().unwrap();
        for t in thresholds {
            for r in 0..a.shape()[1] {
                for &k in &categories {
                    let v = a[[t, r, k, area, max_det]];
                    if v > -1.0 {
                        values.push(v);
                    }
                }
            }
        }
    } else {
        let a = a.into_dimensionality::<Ix4>().unwrap();
        for t in thresholds {
            for &k in &categories {
                let v = a[[t, k, area, max_det]];
                if v > -1.0 {
                    values.push(v);
                }
            }
        }
    }
    Ok(values.into_pyarray(py))
}

/// Expand packed C-order category blocks into their public slots. Every
/// destination is at or above its source, so a backwards walk needs no second
/// output buffer. Empty categories have no positive GT and hence only -1s.
#[pyfunction]
pub(crate) fn expand_categories(
    mut array: PyReadwriteArrayDyn<'_, f64>,
    slots: Vec<usize>,
) -> PyResult<()> {
    let shape = array.shape();
    let n = shape.len();
    if !(n == 4 || n == 5) || !array.is_c_contiguous() || !array.is_aligned() {
        return Err(PyValueError::new_err(
            "expected a contiguous aligned COCO curve",
        ));
    }
    let full = shape[n - 3];
    if slots.last().is_some_and(|&k| k >= full) || slots.windows(2).any(|w| w[0] >= w[1]) {
        return Err(PyValueError::new_err(
            "category slots must be increasing and in bounds",
        ));
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let block = shape[n - 2] * shape[n - 1];
    let row_len = full * block;
    let data = array.as_slice_mut()?;
    if slots.is_empty() {
        data.fill(-1.0);
        return Ok(());
    }
    for row in (0..data.len() / row_len).rev() {
        let dst = row * row_len;
        let src = row * slots.len() * block;
        let mut end = full;
        for (i, &k) in slots.iter().enumerate().rev() {
            data[dst + (k + 1) * block..dst + end * block].fill(-1.0);
            data.copy_within(src + i * block..src + (i + 1) * block, dst + k * block);
            end = k;
        }
        data[dst..dst + end * block].fill(-1.0);
    }
    Ok(())
}
