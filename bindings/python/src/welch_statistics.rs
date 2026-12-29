// SPDX-License-Identifier: GPL-3.0-only
use gw_rust::welch_statistics::{self,Window,Plan,Error};
use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError,PyMemoryError,PyOverflowError};
use pyo3::types::PyBytes;

fn error(e:Error)->PyErr{
    match e {
        Error::Overflow=>PyOverflowError::new_err(e.to_string()),
        Error::Budget=>PyMemoryError::new_err(e.to_string()),
        _=>PyValueError::new_err(e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn white_welch_relative_covariance<'py>(py:Python<'py>,segment_samples:usize,
    overlap_samples:usize,segment_count:usize,window:&str,bins:Vec<usize>,
    max_working_bytes:usize,max_dft_terms:usize)->PyResult<Bound<'py,PyBytes>>{
    let window=match window{
        "boxcar"=>Window::Boxcar,
        "hann"=>Window::PeriodicHann,
        _=>return Err(PyValueError::new_err("unknown window")),
    };
    let output=bins.len().checked_mul(bins.len()).and_then(|n|n.checked_mul(8))
        .ok_or_else(||error(Error::Overflow))?;
    let budget=max_working_bytes.checked_sub(output).ok_or_else(||error(Error::Budget))?;
    let values=py.allow_threads(move ||welch_statistics::relative_power_covariance(Plan{
        segment_samples,overlap_samples,segment_count,window,bins:&bins,
        max_working_bytes:budget,max_dft_terms
    })).map_err(error)?;
    PyBytes::new_with(py,output,|out|{
        for (dst,value) in out.chunks_exact_mut(8).zip(values){dst.copy_from_slice(&value.to_le_bytes());}
        Ok(())
    })
}
