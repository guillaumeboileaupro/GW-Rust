// SPDX-License-Identifier: GPL-3.0-only
//! Python adapter for immutable, contiguous little-endian complex128 batches.
//! NumPy and mutable Python buffer adapters are intentionally separate.

use gw_rust::buffer::{ArrayLayout, BufferError, ByteOrder, ByteView, DType};
use gw_rust::csd::{CsdReducer, ReductionError};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
mod likelihood;
mod welch_statistics;
mod stationary_fourier;

fn buffer_error(err: BufferError) -> PyErr {
    match err {
        BufferError::SizeOverflow => PyOverflowError::new_err(err.to_string()),
        BufferError::BudgetExceeded => PyMemoryError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn reduction_error(err: ReductionError) -> PyErr {
    match err {
        ReductionError::Input(e) => buffer_error(e),
        ReductionError::SizeOverflow => PyOverflowError::new_err(err.to_string()),
        ReductionError::BudgetExceeded | ReductionError::Allocation =>
            PyMemoryError::new_err(err.to_string()),
        ReductionError::InvalidDimensions | ReductionError::InvalidWorkers
        | ReductionError::InvalidBatch | ReductionError::NonFinite
        | ReductionError::Incomplete => PyValueError::new_err(err.to_string()),
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn size_mul(a: usize, b: usize) -> PyResult<usize> {
    a.checked_mul(b).ok_or_else(|| PyOverflowError::new_err("byte size overflow"))
}

fn stride(size: usize) -> PyResult<isize> {
    isize::try_from(size).map_err(|_| PyOverflowError::new_err("byte stride overflow"))
}

/// Cancellation is monotonic. Share this token with another Python thread.
#[pyclass(frozen, module = "gw_rust_native")]
struct CancelToken {
    flag: Arc<AtomicBool>,
}

#[pymethods]
impl CancelToken {
    #[new]
    fn new() -> Self {
        Self { flag: Arc::new(AtomicBool::new(false)) }
    }

    fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }
}

/// Immutable Python bytes are borrowed for the synchronous add_batch call.
/// The owning Python argument stays alive while the GIL is released.
/// Mutable bytearray/memoryview inputs are rejected by type extraction.
#[pyclass(name = "CsdReducer", module = "gw_rust_native")]
struct PyCsdReducer {
    inner: Option<CsdReducer>,
    output_bytes: usize,
    working_bytes: usize,
}

#[pymethods]
impl PyCsdReducer {
    #[new]
    fn new(
        segments: usize,
        frequencies: usize,
        channels: usize,
        workers: usize,
        max_working_bytes: usize,
    ) -> PyResult<Self> {
        let output_bytes = size_mul(size_mul(size_mul(frequencies,channels)?,channels)?,16)?;
        // The returned Python bytes buffer exists alongside Rust's output
        // vector during serialization; reserve both within the numeric budget.
        let core_budget = max_working_bytes.checked_sub(output_bytes)
            .ok_or_else(|| PyMemoryError::new_err("output exceeds working byte budget"))?;
        let inner = CsdReducer::new(segments,frequencies,channels,workers,core_budget)
            .map_err(reduction_error)?;
        let working_bytes = inner.working_bytes().checked_add(output_bytes)
            .ok_or_else(|| PyOverflowError::new_err("working byte size overflow"))?;
        Ok(Self { inner: Some(inner), output_bytes, working_bytes })
    }

    #[getter]
    fn working_bytes(&self) -> usize {
        self.working_bytes
    }

    #[getter]
    fn segments_seen(&self) -> PyResult<usize> {
        self.inner.as_ref().map(CsdReducer::segments_seen)
            .ok_or_else(|| PyRuntimeError::new_err("reducer already finalized"))
    }

    #[pyo3(signature = (coefficients, batch_segments, input_budget, cancel=None))]
    fn add_batch(
        &mut self,
        py: Python<'_>,
        coefficients: &Bound<'_,PyBytes>,
        batch_segments: usize,
        input_budget: usize,
        cancel: Option<PyRef<'_,CancelToken>>,
    ) -> PyResult<()> {
        let reducer = self.inner.as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("reducer already finalized"))?;
        let bins = reducer.frequencies();
        let channels = reducer.channels();
        let row = size_mul(channels,16)?;
        let segment_stride = size_mul(bins,row)?;
        let expected = size_mul(batch_segments,segment_stride)?;
        let bytes = coefficients.as_bytes();
        if bytes.len() != expected {
            return Err(PyValueError::new_err("expected exact contiguous complex128 byte length"));
        }
        let layout = ArrayLayout::new(
            &[batch_segments,bins,channels],
            &[stride(segment_stride)?,stride(row)?,16],
            DType::Complex128,ByteOrder::LittleEndian,input_budget,
        ).map_err(buffer_error)?;
        let view = ByteView::new(bytes,layout,input_budget).map_err(buffer_error)?;
        // Clone the Rust cancellation flag and drop the Python borrow before
        // the native call. No Python objects are inspected without the GIL.
        let flag = cancel.map(|token| Arc::clone(&token.flag))
            .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        py.allow_threads(move || reducer.add_batch(&view,&flag)).map_err(reduction_error)
    }

    /// Finalize once and return little-endian complex128 bytes, shape
    /// (frequency, channel, channel). An incomplete reducer remains usable.
    fn finish<'py>(&mut self,py: Python<'py>) -> PyResult<Bound<'py,PyBytes>> {
        let reducer = self.inner.as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("reducer already finalized"))?;
        if reducer.is_poisoned() {
            return Err(reduction_error(ReductionError::Poisoned));
        }
        if reducer.segments_seen() != reducer.expected_segments() {
            return Err(reduction_error(ReductionError::Incomplete));
        }
        let reducer = self.inner.take().expect("checked reducer presence");
        let values = py.allow_threads(move || reducer.finish()).map_err(reduction_error)?;
        PyBytes::new_with(py,self.output_bytes,|out| {
            for (dst,value) in out.chunks_exact_mut(16).zip(values) {
                dst[..8].copy_from_slice(&value.real.to_le_bytes());
                dst[8..].copy_from_slice(&value.imag.to_le_bytes());
            }
            Ok(())
        })
    }
}

#[pymodule]
fn gw_rust_native(module: &Bound<'_,PyModule>) -> PyResult<()> {
    module.add_class::<PyCsdReducer>()?;
    module.add_class::<CancelToken>()?;
    module.add_function(wrap_pyfunction!(likelihood::complex_averaged_nll,module)?)?;
    module.add_function(wrap_pyfunction!(likelihood::complex_affine_grid_nll,module)?)?;
    module.add_function(wrap_pyfunction!(likelihood::complex_score_fisher,module)?)?;
    module.add_function(wrap_pyfunction!(welch_statistics::white_welch_relative_covariance,module)?)?;
    module.add_class::<stationary_fourier::PyStationaryFourierPlan>()?;
    module.add_function(wrap_pyfunction!(stationary_fourier::real_gaussian_nll,module)?)?;
    module.add_function(wrap_pyfunction!(stationary_fourier::block_toeplitz_nll,module)?)?;
    module.add_function(wrap_pyfunction!(stationary_fourier::block_toeplitz_log_determinant,module)?)?;
    Ok(())
}
