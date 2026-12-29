// SPDX-License-Identifier: GPL-3.0-only
use gw_rust::stationary_fourier::{self as sf,Error,Geometry,Limits};
use gw_rust::welch_statistics::Window;
use pyo3::prelude::*;
use pyo3::exceptions::{PyValueError,PyMemoryError,PyOverflowError};
use pyo3::types::PyBytes;

fn error(e:Error)->PyErr{
    match e{
        Error::Overflow=>PyOverflowError::new_err(e.to_string()),
        Error::Budget=>PyMemoryError::new_err(e.to_string()),
        _=>PyValueError::new_err(e.to_string()),
    }
}
fn add(a:usize,b:usize)->PyResult<usize>{a.checked_add(b).ok_or_else(||error(Error::Overflow))}
fn mul(a:usize,b:usize)->PyResult<usize>{a.checked_mul(b).ok_or_else(||error(Error::Overflow))}
fn reserve(budget:usize,bytes:usize,terms:usize)->PyResult<Limits>{
    Ok(Limits{max_working_bytes:budget.checked_sub(bytes).ok_or_else(||error(Error::Budget))?,
              max_terms:terms})
}
fn decode(bytes:&[u8])->Result<Vec<f64>,Error>{
    if bytes.len()%8!=0{return Err(Error::Domain);}
    let n=bytes.len()/8;
    let mut out=Vec::new();
    out.try_reserve_exact(n).map_err(|_|Error::Budget)?;
    for v in bytes.chunks_exact(8){out.push(f64::from_le_bytes(v.try_into().unwrap()));}
    Ok(out)
}
fn packed<'py>(py:Python<'py>,values:Vec<f64>)->PyResult<Bound<'py,PyBytes>>{
    PyBytes::new_with(py,mul(values.len(),8)?,|buf|{
        for (d,v) in buf.chunks_exact_mut(8).zip(values){d.copy_from_slice(&v.to_le_bytes());}
        Ok(())
    })
}

#[pyclass(frozen,module="gw_rust_native",name="StationaryFourierPlan")]
pub struct PyStationaryFourierPlan{
    n:usize,overlap:usize,count:usize,window:Window,detrend:bool,bins:Vec<usize>,
}
impl PyStationaryFourierPlan{
    fn geometry(&self)->Geometry<'_>{
        Geometry{segment_samples:self.n,overlap_samples:self.overlap,segment_count:self.count,
            window:self.window,detrend_mean:self.detrend,bins:&self.bins}
    }
}
#[pymethods]
impl PyStationaryFourierPlan{
    #[new]
    fn new(segment_samples:usize,overlap_samples:usize,segment_count:usize,window:&str,
        detrend_mean:bool,bins:Vec<usize>)->PyResult<Self>{
        let window=match window{
            "hann"=>Window::PeriodicHann,"boxcar"=>Window::Boxcar,
            _=>return Err(PyValueError::new_err("unknown window")),
        };
        let p=Self{n:segment_samples,overlap:overlap_samples,count:segment_count,
            window,detrend:detrend_mean,bins};
        p.geometry().dimensions().map_err(error)?;
        Ok(p)
    }
    #[getter]
    fn dimensions(&self)->PyResult<(usize,usize,usize)>{
        let d=self.geometry().dimensions().map_err(error)?;
        Ok((d.used_samples,d.rows_per_segment,d.rows))
    }
    /// Input exact immutable little-endian float64 samples, no discarded tail.
    fn coefficients<'py>(&self,py:Python<'py>,samples:&Bound<'_,PyBytes>,
        max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();let d=g.dimensions().map_err(error)?;
        let bytes=samples.as_bytes();
        if bytes.len()!=mul(d.used_samples,8)?{return Err(error(Error::Domain));}
        // Count decoded inputs and simultaneous returned immutable bytes.
        let limits=reserve(max_working_bytes,add(bytes.len(),mul(d.rows,8)?)?,max_terms)?;
        let values=py.allow_threads(move ||sf::real_coefficients(&g,&decode(bytes)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Input exact finite-lag Toeplitz covariance, physical sample units squared.
    fn covariance<'py>(&self,py:Python<'py>,lags:&Bound<'_,PyBytes>,
        max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();let d=g.dimensions().map_err(error)?;
        let bytes=lags.as_bytes();
        if bytes.len()!=mul(d.used_samples,8)?{return Err(error(Error::Domain));}
        let output=mul(mul(d.rows,d.rows)?,8)?;
        let limits=reserve(max_working_bytes,add(bytes.len(),output)?,max_terms)?;
        let values=py.allow_threads(move ||sf::stationary_covariance(&g,&decode(bytes)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Multichannel dimension: sample floats, rows per segment, total rows.
    fn multichannel_dimensions(&self,channels:usize)->PyResult<(usize,usize,usize)>{
        sf::multichannel_dimensions(&self.geometry(),channels).map_err(error)
    }
    /// Input little-endian float64, interleaved (time, channel).
    fn multichannel_coefficients<'py>(&self,py:Python<'py>,channels:usize,
        samples:&Bound<'_,PyBytes>,max_working_bytes:usize,max_terms:usize)
        ->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();let (length,_,rows)=sf::multichannel_dimensions(&g,channels).map_err(error)?;
        let bytes=samples.as_bytes();
        if bytes.len()!=mul(length,8)?{return Err(error(Error::Domain));}
        let limits=reserve(max_working_bytes,add(bytes.len(),mul(rows,8)?)?,max_terms)?;
        let values=py.allow_threads(move ||sf::multichannel_coefficients(&g,channels,
            &decode(bytes)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Positive cross lags R[h,i,j]=E[x_i(t)x_j(t+h)], lag-major.
    fn multichannel_covariance<'py>(&self,py:Python<'py>,channels:usize,
        lags:&Bound<'_,PyBytes>,max_working_bytes:usize,max_terms:usize)
        ->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();let (length,_,rows)=sf::multichannel_dimensions(&g,channels).map_err(error)?;
        let bytes=lags.as_bytes();
        if bytes.len()!=mul(mul(length,channels)?,8)?{return Err(error(Error::Domain));}
        let output=mul(mul(rows,rows)?,8)?;
        let limits=reserve(max_working_bytes,add(bytes.len(),output)?,max_terms)?;
        let values=py.allow_threads(move ||sf::multichannel_covariance(&g,channels,
            &decode(bytes)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Compact oriented segment-lag covariance blocks.
    fn multichannel_covariance_blocks<'py>(&self,py:Python<'py>,channels:usize,
        lags:&Bound<'_,PyBytes>,max_working_bytes:usize,max_terms:usize)
        ->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();let (length,q,_)=sf::multichannel_dimensions(&g,channels).map_err(error)?;
        let bytes=lags.as_bytes();
        if bytes.len()!=mul(mul(length,channels)?,8)?{return Err(error(Error::Domain));}
        let output=mul(mul(mul(self.count,q)?,q)?,8)?;
        let limits=reserve(max_working_bytes,add(bytes.len(),output)?,max_terms)?;
        let values=py.allow_threads(move ||sf::multichannel_covariance_blocks(&g,channels,
            &decode(bytes)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Real finite causal tap response. Latent record starts max(delays)
    /// samples before the observed output prefix. No implicit tail.
    fn apply_time_varying_response<'py>(&self,py:Python<'py>,outputs:usize,latents:usize,
        delays:Vec<usize>,response:&Bound<'_,PyBytes>,input:&Bound<'_,PyBytes>,
        max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();
        let d=gw_rust::time_varying_fourier::dimensions(&g,outputs,latents,&delays).map_err(error)?;
        let h=response.as_bytes();let x=input.as_bytes();
        if h.len()!=mul(d.response_values,8)? || x.len()!=mul(d.latent_values,8)?{
            return Err(error(Error::Domain));
        }
        let limits=reserve(max_working_bytes,add(add(h.len(),x.len())?,mul(d.output_values,8)?)?,max_terms)?;
        let values=py.allow_threads(move ||gw_rust::time_varying_fourier::apply(
            &g,outputs,latents,&delays,&decode(h)?,&decode(x)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Exact selected real Fourier covariance for a time-varying response
    /// on finite stationary latent cross-lags. Output is dense, not Toeplitz.
    fn time_varying_covariance<'py>(&self,py:Python<'py>,outputs:usize,latents:usize,
        delays:Vec<usize>,response:&Bound<'_,PyBytes>,lags:&Bound<'_,PyBytes>,
        max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();
        let d=gw_rust::time_varying_fourier::dimensions(&g,outputs,latents,&delays).map_err(error)?;
        let h=response.as_bytes();let r=lags.as_bytes();
        if h.len()!=mul(d.response_values,8)? || r.len()!=mul(d.lag_values,8)?{
            return Err(error(Error::Domain));
        }
        let output=mul(mul(d.rows,d.rows)?,8)?;
        let limits=reserve(max_working_bytes,add(add(h.len(),r.len())?,output)?,max_terms)?;
        let values=py.allow_threads(move ||gw_rust::time_varying_fourier::covariance(
            &g,outputs,latents,&delays,&decode(h)?,&decode(r)?,limits)).map_err(error)?;
        packed(py,values)
    }
    /// Moments from the exact covariance returned by this geometry.
    fn moments<'py>(&self,py:Python<'py>,covariance:&Bound<'_,PyBytes>,
        max_working_bytes:usize,max_terms:usize)->PyResult<Bound<'py,PyBytes>>{
        let g=self.geometry();let d=g.dimensions().map_err(error)?;
        let bytes=covariance.as_bytes();
        if bytes.len()!=mul(mul(d.rows,d.rows)?,8)?{return Err(error(Error::Domain));}
        let n=self.bins.len();
        let output=mul(add(n,mul(n,n)?)?,8)?;
        let limits=reserve(max_working_bytes,add(bytes.len(),output)?,max_terms)?;
        let values=py.allow_threads(move ||sf::power_moments(&g,&decode(bytes)?,limits)).map_err(error)?;
        packed(py,values)
    }
}

#[pyfunction]
pub fn real_gaussian_nll(py:Python<'_>,data:&Bound<'_,PyBytes>,covariance:&Bound<'_,PyBytes>,
    max_working_bytes:usize,max_terms:usize)->PyResult<f64>{
    let d=data.as_bytes();let c=covariance.as_bytes();
    if d.is_empty() || d.len()%8!=0 || c.len()!=mul(mul(d.len()/8,d.len()/8)?,8)?{
        return Err(error(Error::Domain));
    }
    let limits=reserve(max_working_bytes,add(d.len(),c.len())?,max_terms)?;
    py.allow_threads(move ||sf::real_gaussian_nll(&decode(d)?,&decode(c)?,limits)).map_err(error)
}


#[pyfunction]
pub fn block_toeplitz_nll(py:Python<'_>,data:&Bound<'_,PyBytes>,lags:&Bound<'_,PyBytes>,
    blocks:usize,width:usize,max_working_bytes:usize,max_terms:usize)->PyResult<f64>{
    let d=data.as_bytes();let r=lags.as_bytes();
    if blocks==0 || width==0 || d.len()!=mul(mul(blocks,width)?,8)? ||
        r.len()!=mul(mul(mul(blocks,width)?,width)?,8)?{return Err(error(Error::Domain));}
    let limits=reserve(max_working_bytes,add(d.len(),r.len())?,max_terms)?;
    py.allow_threads(move ||gw_rust::block_toeplitz::gaussian_nll(
        &decode(r)?,blocks,width,&decode(d)?,limits)).map_err(error)
}

#[pyfunction]
pub fn block_toeplitz_log_determinant(py:Python<'_>,lags:&Bound<'_,PyBytes>,
    blocks:usize,width:usize,max_working_bytes:usize,max_terms:usize)->PyResult<f64>{
    let r=lags.as_bytes();
    if blocks==0 || width==0 || r.len()!=mul(mul(mul(blocks,width)?,width)?,8)?{
        return Err(error(Error::Domain));
    }
    let limits=reserve(max_working_bytes,r.len(),max_terms)?;
    py.allow_threads(move ||gw_rust::block_toeplitz::log_determinant(
        &decode(r)?,blocks,width,limits)).map_err(error)
}
