// SPDX-License-Identifier: GPL-3.0-only
//! Streaming, deterministic complex outer-product reduction.
//! FFT, physical units, windows and one-sided frequency weights are external.

use crate::buffer::{BufferError, ByteView, DType, Scalar};
use std::fmt;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

const MAX_WORKERS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    pub real: f64,
    pub imag: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReductionError {
    InvalidDimensions,
    InvalidWorkers,
    SizeOverflow,
    BudgetExceeded,
    Allocation,
    InvalidBatch,
    Input(BufferError),
    NonFinite,
    Cancelled,
    Poisoned,
    Incomplete,
    ThreadSpawn,
    WorkerPanic,
}

impl fmt::Display for ReductionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => write!(f, "invalid input view: {error}"),
            other => write!(f, "spectral reduction: {other:?}"),
        }
    }
}

impl std::error::Error for ReductionError {}

impl From<BufferError> for ReductionError {
    fn from(error: BufferError) -> Self {
        Self::Input(error)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Kahan {
    sum: f64,
    correction: f64,
}

impl Kahan {
    fn add(&mut self, value: f64) -> Result<(), ReductionError> {
        let y = value - self.correction;
        let next = self.sum + y;
        let correction = (next - self.sum) - y;
        if !next.is_finite() || !correction.is_finite() {
            return Err(ReductionError::NonFinite);
        }
        self.sum = next;
        self.correction = correction;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ComplexSum {
    real: Kahan,
    imag: Kahan,
}

fn allocate<T: Default + Clone>(count: usize) -> Result<Vec<T>, ReductionError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| ReductionError::Allocation)?;
    values.resize(count, T::default());
    Ok(values)
}

fn mul(a: usize, b: usize) -> Result<usize, ReductionError> {
    a.checked_mul(b).ok_or(ReductionError::SizeOverflow)
}

fn add(a: usize, b: usize) -> Result<usize, ReductionError> {
    a.checked_add(b).ok_or(ReductionError::SizeOverflow)
}

/// Reduce ordered batches of complex Fourier coefficients with shape
/// (segment, frequency, channel). S_ij = mean(X_i conj(X_j)); values are
/// pre-scaled by 1/sqrt(expected_segments) before each product. The output
/// is frequency-major, row-major within each Hermitian matrix.
///
/// Batches arrive in caller-defined chronological order, and each bin is
/// owned by one worker for an entire batch. Summation always visits the
/// same segment order; chunk boundaries and worker counts do not change it.
/// No pending batch queue, full input cube or per-batch covariance is held.
/// Failure after mutation poisons the reducer; partial outputs are forbidden.
#[derive(Debug)]
pub struct CsdReducer {
    expected_segments: usize,
    frequencies: usize,
    channels: usize,
    workers: usize,
    seen: usize,
    poisoned: bool,
    state: Vec<ComplexSum>,
    working_bytes: usize,
}

impl CsdReducer {
    /// Budget covers persistent sums, final output and one channel scratch
    /// row per worker. Caller-owned input, bounded metadata and OS threads
    /// (including their stacks) are excluded. Workers are capped at 256.
    pub fn new(
        expected_segments: usize,
        frequencies: usize,
        channels: usize,
        workers: usize,
        max_working_bytes: usize,
    ) -> Result<Self, ReductionError> {
        if expected_segments == 0 || frequencies == 0 || channels == 0 {
            return Err(ReductionError::InvalidDimensions);
        }
        // Every integer segment count must be exactly representable in f64.
        if expected_segments as u128 > (1_u128 << 53) {
            return Err(ReductionError::InvalidDimensions);
        }
        if workers == 0 || workers > MAX_WORKERS {
            return Err(ReductionError::InvalidWorkers);
        }
        let workers = workers.min(frequencies);
        let cells = mul(mul(frequencies, channels)?, channels)?;
        let state_bytes = mul(cells, size_of::<ComplexSum>())?;
        let output_bytes = mul(cells, size_of::<Complex64>())?;
        let scratch_bytes = mul(mul(workers, channels)?, size_of::<Complex64>())?;
        let working_bytes = add(add(state_bytes, output_bytes)?, scratch_bytes)?;
        if working_bytes > max_working_bytes {
            return Err(ReductionError::BudgetExceeded);
        }
        Ok(Self {
            expected_segments,
            frequencies,
            channels,
            workers,
            seen: 0,
            poisoned: false,
            state: allocate(cells)?,
            working_bytes,
        })
    }

    pub fn working_bytes(&self) -> usize {
        self.working_bytes
    }

    pub fn segments_seen(&self) -> usize {
        self.seen
    }

    pub fn expected_segments(&self) -> usize {
        self.expected_segments
    }

    pub fn frequencies(&self) -> usize {
        self.frequencies
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn add_batch(
        &mut self,
        input: &ByteView<'_>,
        cancel: &AtomicBool,
    ) -> Result<(), ReductionError> {
        if self.poisoned {
            return Err(ReductionError::Poisoned);
        }
        let shape = input.layout().shape();
        if input.layout().dtype() != DType::Complex128
            || shape.len() != 3
            || shape[0] == 0
            || shape[1] != self.frequencies
            || shape[2] != self.channels
            || shape[0] > self.expected_segments - self.seen
        {
            return Err(ReductionError::InvalidBatch);
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(ReductionError::Cancelled);
        }
        let n = self.channels;
        let per_bin = mul(n, n)?;
        let bins_per_worker = (self.frequencies - 1) / self.workers + 1;
        let cells_per_worker = mul(bins_per_worker, per_bin)?;
        let scale = 1.0 / (self.expected_segments as f64).sqrt();
        let result = if self.workers == 1 {
            reduce_block(&mut self.state, 0, input, n, scale, cancel)
        } else {
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(self.workers);
                let mut error = None;
                for (block, state) in self.state.chunks_mut(cells_per_worker).enumerate() {
                    let first_bin = block * bins_per_worker;
                    match thread::Builder::new().spawn_scoped(scope, move || {
                        reduce_block(state, first_bin, input, n, scale, cancel)
                    }) {
                        Ok(handle) => handles.push(handle),
                        Err(_) => {
                            error = Some(ReductionError::ThreadSpawn);
                            break;
                        }
                    }
                }
                // Join all spawned workers even if one fails. A poisoned
                // reducer cannot publish any partially accumulated matrix.
                for handle in handles {
                    let result = handle.join().unwrap_or(Err(ReductionError::WorkerPanic));
                    if let Err(failure) = result {
                        if error.is_none() {
                            error = Some(failure);
                        }
                    }
                }
                error.map_or(Ok(()), Err)
            })
        };
        match result {
            Ok(()) => {
                self.seen += shape[0];
                Ok(())
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    /// Finalize only after the declared number of segments has arrived.
    pub fn finish(self) -> Result<Vec<Complex64>, ReductionError> {
        if self.poisoned {
            return Err(ReductionError::Poisoned);
        }
        if self.seen != self.expected_segments {
            return Err(ReductionError::Incomplete);
        }
        let n = self.channels;
        let per_bin = n * n;
        let mut result = allocate(self.state.len())?;
        for (sum, dst) in self.state.chunks_exact(per_bin)
            .zip(result.chunks_exact_mut(per_bin))
        {
            for i in 0..n {
                for j in i..n {
                    let val = Complex64 {
                        real: sum[i*n+j].real.sum,
                        imag: if i == j { 0.0 } else { sum[i*n+j].imag.sum },
                    };
                    dst[i*n+j] = val;
                    if i != j {
                        dst[j*n+i] = Complex64 { real: val.real, imag: -val.imag };
                    }
                }
            }
        }
        Ok(result)
    }
}

fn reduce_block(
    state: &mut [ComplexSum],
    first_bin: usize,
    input: &ByteView<'_>,
    n: usize,
    scale: f64,
    cancel: &AtomicBool,
) -> Result<(), ReductionError> {
    let mut values: Vec<Complex64> = allocate(n)?;
    for (offset, sums) in state.chunks_exact_mut(n*n).enumerate() {
        let bin = first_bin + offset;
        for segment in 0..input.layout().shape()[0] {
            if cancel.load(Ordering::Relaxed) {
                return Err(ReductionError::Cancelled);
            }
            for (channel, value) in values.iter_mut().enumerate() {
                let Scalar::Complex128 { real, imag } = input.read(&[segment,bin,channel])?
                else {
                    return Err(ReductionError::InvalidBatch);
                };
                if !real.is_finite() || !imag.is_finite() {
                    return Err(ReductionError::NonFinite);
                }
                *value = Complex64 { real: real*scale, imag: imag*scale };
            }
            for i in 0..n {
                for j in i..n {
                    let a = values[i];
                    let b = values[j];
                    let sum = &mut sums[i*n+j];
                    sum.real.add(a.real*b.real + a.imag*b.imag)?;
                    if i != j {
                        sum.imag.add(a.imag*b.real - a.real*b.imag)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::{ArrayLayout, ByteOrder};

    fn bytes(values: &[(f64, f64)]) -> Vec<u8> {
        values.iter().flat_map(|&(r,i)| [r.to_le_bytes(),i.to_le_bytes()].concat()).collect()
    }

    fn view(data: &[u8], segments: usize, bins: usize, n: usize) -> ByteView<'_> {
        let layout = ArrayLayout::new(&[segments,bins,n],
            &[(bins*n*16) as isize,(n*16) as isize,16],
            DType::Complex128,ByteOrder::LittleEndian,data.len()).unwrap();
        ByteView::new(data,layout,data.len()).unwrap()
    }

    #[test]
    fn exact_cross_phase_and_hermitian_convention() {
        let data = bytes(&[(2.,1.),(1.,-3.),(2.,1.),(1.,-3.)]);
        let mut reducer = CsdReducer::new(1,2,2,2,2048).unwrap();
        reducer.add_batch(&view(&data,1,2,2),&AtomicBool::new(false)).unwrap();
        let c = reducer.finish().unwrap();
        for row in c.chunks_exact(4) {
            assert_eq!(row[0],Complex64{real:5.,imag:0.});
            assert_eq!(row[1],Complex64{real:-1.,imag:7.});
            assert_eq!(row[2],Complex64{real:-1.,imag:-7.});
            assert_eq!(row[3],Complex64{real:10.,imag:0.});
        }
    }

    #[test]
    fn bitwise_deterministic_streaming_and_independent_reference() {
        let (segments,bins,n) = (7,5,3);
        let input: Vec<(f64,f64)> = (0..segments*bins*n)
            .map(|k| ((k as f64*0.31).sin(),(k as f64*0.17).cos())).collect();
        let data = bytes(&input);
        let cancel = AtomicBool::new(false);
        let mut serial = CsdReducer::new(segments,bins,n,1,16384).unwrap();
        serial.add_batch(&view(&data,segments,bins,n),&cancel).unwrap();
        let expected = serial.finish().unwrap();
        let mut parallel = CsdReducer::new(segments,bins,n,4,16384).unwrap();
        for (count,start) in [(2,0),(1,2),(4,3)] {
            let from = start*bins*n*16;
            let to = from+count*bins*n*16;
            parallel.add_batch(&view(&data[from..to],count,bins,n),&cancel).unwrap();
        }
        let actual = parallel.finish().unwrap();
        for (a,b) in expected.iter().zip(&actual) {
            assert_eq!(a.real.to_bits(),b.real.to_bits());
            assert_eq!(a.imag.to_bits(),b.imag.to_bits());
        }
        for f in 0..bins {
            for i in 0..n {
                for j in 0..n {
                    let mut r = 0.;
                    let mut m = 0.;
                    for s in 0..segments {
                        let a = input[(s*bins+f)*n+i];
                        let b = input[(s*bins+f)*n+j];
                        r += a.0*b.0+a.1*b.1;
                        m += a.1*b.0-a.0*b.1;
                    }
                    let out = actual[(f*n+i)*n+j];
                    assert!((out.real-r/segments as f64).abs()<2e-15);
                    assert!((out.imag-m/segments as f64).abs()<2e-15);
                }
            }
        }
    }

    #[test]
    fn budget_and_shape_validation() {
        let r = CsdReducer::new(1,5,3,4,65536).unwrap();
        let exact = r.working_bytes();
        assert_eq!(CsdReducer::new(1,5,3,4,exact-1).unwrap_err(),ReductionError::BudgetExceeded);
        assert!(CsdReducer::new(1,5,3,4,exact).is_ok());
        assert_eq!(CsdReducer::new(1,1,1,0,1024).unwrap_err(),ReductionError::InvalidWorkers);
        assert_eq!(CsdReducer::new(1,usize::MAX,2,1,usize::MAX).unwrap_err(),ReductionError::SizeOverflow);
        assert_eq!(CsdReducer::new(0,1,1,1,1024).unwrap_err(),ReductionError::InvalidDimensions);
        let mut r = CsdReducer::new(1,2,2,1,4096).unwrap();
        let data = bytes(&[(1.,0.);2]);
        assert_eq!(r.add_batch(&view(&data,1,1,2),&AtomicBool::new(false)),
                   Err(ReductionError::InvalidBatch));
        assert_eq!(r.finish().unwrap_err(),ReductionError::Incomplete);
    }

    #[test]
    fn cancellation_and_nonfinite_poisoning() {
        let mut r = CsdReducer::new(1,2,1,2,1024).unwrap();
        let data = bytes(&[(1.,0.),(f64::NAN,0.)]);
        let cancel = AtomicBool::new(true);
        assert_eq!(r.add_batch(&view(&data,1,2,1),&cancel),Err(ReductionError::Cancelled));
        assert_eq!(r.segments_seen(),0);
        cancel.store(false,Ordering::Relaxed);
        assert_eq!(r.add_batch(&view(&data,1,2,1),&cancel),Err(ReductionError::NonFinite));
        assert!(r.is_poisoned());
        assert_eq!(r.finish().unwrap_err(),ReductionError::Poisoned);
    }

    #[test]
    fn batch_count_and_strided_input() {
        let mut r = CsdReducer::new(2,1,1,1,1024).unwrap();
        // Padded stride between the two complex samples.
        let data = bytes(&[(1.,2.),(999.,999.),(3.,4.)]);
        let layout = ArrayLayout::new(&[2,1,1],&[32,16,16], DType::Complex128,
            ByteOrder::LittleEndian,data.len()).unwrap();
        let input = ByteView::new(&data,layout,data.len()).unwrap();
        let cancel = AtomicBool::new(false);
        r.add_batch(&input,&cancel).unwrap();
        assert_eq!(r.add_batch(&input,&cancel),Err(ReductionError::InvalidBatch));
        let out = r.finish().unwrap();
        assert!((out[0].real-15.).abs()<1e-14);
    }
}
