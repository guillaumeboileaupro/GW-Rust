// SPDX-License-Identifier: GPL-3.0-only
//! Exact immutable little-endian complex128 matrices; no NumPy dependency.
use gw_rust::{csd::Complex64,likelihood::{self,Grid,Matrix3,LikelihoodError},score_fisher};
use pyo3::exceptions::{PyMemoryError,PyOverflowError,PyValueError,PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const MATRIX_BYTES:usize=9*16;

fn error(e:LikelihoodError)->PyErr{
    match e {
        LikelihoodError::Budget=>PyMemoryError::new_err(e.to_string()),
        LikelihoodError::Overflow=>PyOverflowError::new_err(e.to_string()),
        LikelihoodError::Worker=>PyRuntimeError::new_err(e.to_string()),
        _=>PyValueError::new_err(e.to_string()),
    }
}

fn matrix(bytes:&[u8])->Result<Matrix3,LikelihoodError>{
    if bytes.len()!=MATRIX_BYTES{return Err(LikelihoodError::Shape);}
    Ok(std::array::from_fn(|i|std::array::from_fn(|j|{
        let k=(i*3+j)*16;
        Complex64{real:f64::from_le_bytes(bytes[k..k+8].try_into().unwrap()),
                  imag:f64::from_le_bytes(bytes[k+8..k+16].try_into().unwrap())}
    })))
}
fn decode(bytes:&[u8])->Result<Vec<Matrix3>,LikelihoodError>{
    if bytes.is_empty() || bytes.len()%MATRIX_BYTES!=0{return Err(LikelihoodError::Shape);}
    let mut out=Vec::new();
    out.try_reserve_exact(bytes.len()/MATRIX_BYTES).map_err(|_|LikelihoodError::Budget)?;
    for item in bytes.chunks_exact(MATRIX_BYTES){out.push(matrix(item)?);}
    Ok(out)
}

#[pyfunction]
pub fn complex_averaged_nll(observed:&Bound<'_,PyBytes>,model:&Bound<'_,PyBytes>,independent_count:u64)->PyResult<f64>{
    likelihood::averaged_nll(&matrix(observed.as_bytes()).map_err(error)?,
                             &matrix(model.as_bytes()).map_err(error)?,independent_count).map_err(error)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub fn complex_affine_grid_nll<'py>(py:Python<'py>,observed:&Bound<'_,PyBytes>,
    base:&Bound<'_,PyBytes>,component_a:&Bound<'_,PyBytes>,component_b:&Bound<'_,PyBytes>,
    amplitudes_a:Vec<f64>,amplitudes_b:Vec<f64>,independent_count:u64,
    workers:usize,max_working_bytes:usize)->PyResult<Bound<'py,PyBytes>>{
    let inputs=[observed.as_bytes(),base.as_bytes(),component_a.as_bytes(),component_b.as_bytes()];
    let len=inputs[0].len();
    if len==0 || len%MATRIX_BYTES!=0 || inputs.iter().any(|a|a.len()!=len){
        return Err(error(LikelihoodError::Shape));
    }
    let matrix_storage=(len/MATRIX_BYTES).checked_mul(4).and_then(|n|n.checked_mul(std::mem::size_of::<Matrix3>())).ok_or_else(||error(LikelihoodError::Overflow))?;
    let output=amplitudes_a.len().checked_mul(amplitudes_b.len())
        .and_then(|n|n.checked_mul(8)).ok_or_else(||error(LikelihoodError::Overflow))?;
    // Count decoded matrices and both Rust output and returned byte buffer.
    // Input immutable bytes, amplitude lists and worker stacks are caller-owned.
    let required=matrix_storage.checked_add(output.checked_mul(2).ok_or_else(||error(LikelihoodError::Overflow))?)
        .ok_or_else(||error(LikelihoodError::Overflow))?;
    if required>max_working_bytes{return Err(error(LikelihoodError::Budget));}
    let values=py.allow_threads(move ||{
        let observed=decode(inputs[0])?;
        let base=decode(inputs[1])?;
        let a=decode(inputs[2])?;
        let b=decode(inputs[3])?;
        likelihood::affine_grid_nll(Grid{observed:&observed,base:&base,component_a:&a,component_b:&b,
            amplitudes_a:&amplitudes_a,amplitudes_b:&amplitudes_b,independent_count,workers,max_output_bytes:output})
    }).map_err(error)?;
    PyBytes::new_with(py,output,|out|{
        for (dst,value) in out.chunks_exact_mut(8).zip(values){dst.copy_from_slice(&value.to_le_bytes());}
        Ok(())
    })
}

fn floats<'py>(py:Python<'py>,values:&[f64])->PyResult<Bound<'py,PyBytes>>{
    PyBytes::new_with(py,values.len()*8,|out|{
        for (dst,value) in out.chunks_exact_mut(8).zip(values){dst.copy_from_slice(&value.to_le_bytes());}
        Ok(())
    })
}

/// (nll, gradient, fisher) of sum_k n_k [ln det(pi C_k) + tr(C_k^-1 S_k)].
///
/// observed and model hold one matrix per bin, derivatives the same bins for
/// each parameter in turn, counts one little-endian u64 per bin. The results
/// are little-endian f64, fisher row-major. Matrices are read in place.
#[pyfunction]
pub fn complex_score_fisher<'py>(py:Python<'py>,observed:&Bound<'_,PyBytes>,model:&Bound<'_,PyBytes>,
    derivatives:&Bound<'_,PyBytes>,counts:&Bound<'_,PyBytes>,workers:usize,max_working_bytes:usize)
    ->PyResult<(f64,Bound<'py,PyBytes>,Bound<'py,PyBytes>)>{
    let (s,c,d,n)=(observed.as_bytes(),model.as_bytes(),derivatives.as_bytes(),counts.as_bytes());
    let bins=s.len()/MATRIX_BYTES;
    if s.is_empty()||s.len()%MATRIX_BYTES!=0||c.len()!=s.len()||d.is_empty()||d.len()%s.len()!=0
        ||n.len()%8!=0||n.len()/8!=bins{
        return Err(error(LikelihoodError::Shape));
    }
    let parameters=d.len()/s.len();
    // Partial sums and whitened matrices, then the two returned buffers.
    let required=score_fisher::working_bytes(bins,parameters,workers).ok()
        .and_then(|x|parameters.checked_mul(parameters+1)?.checked_mul(8)?.checked_add(x))
        .ok_or_else(||error(LikelihoodError::Overflow))?;
    if required>max_working_bytes{return Err(error(LikelihoodError::Budget));}
    let at=|bytes:&[u8],i:usize|matrix(&bytes[i*MATRIX_BYTES..(i+1)*MATRIX_BYTES]).expect("checked length");
    let result=py.allow_threads(||score_fisher::score_fisher_with(bins,parameters,workers,
        |k|at(s,k),|k|at(c,k),|j,k|at(d,j*bins+k),
        |k|u64::from_le_bytes(n[8*k..8*k+8].try_into().expect("checked length")))).map_err(error)?;
    Ok((result.nll,floats(py,&result.gradient)?,floats(py,&result.fisher)?))
}
