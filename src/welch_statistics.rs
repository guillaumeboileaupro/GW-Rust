// SPDX-License-Identifier: GPL-3.0-only
//! Exact relative Welch power covariance for zero-mean real Gaussian white noise.
//! Not a gamma/Wishart likelihood or a colored/nonstationary signal model.
use std::fmt;
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
pub enum Window { Boxcar, PeriodicHann }

#[derive(Debug, PartialEq, Eq)]
pub enum Error { Domain, Overflow, Budget, Work }
impl fmt::Display for Error {
    fn fmt(&self, f:&mut fmt::Formatter<'_>)->fmt::Result { write!(f,"Welch statistics: {:?}",self) }
}

pub struct Plan<'a> {
    pub segment_samples: usize,
    pub overlap_samples: usize,
    pub segment_count: usize,
    pub window: Window,
    pub bins: &'a [usize],
    pub max_working_bytes: usize,
    pub max_dft_terms: usize,
}

fn zeros<T:Clone>(n:usize,value:T)->Result<Vec<T>,Error>{
    let mut result=Vec::new();
    result.try_reserve_exact(n).map_err(|_|Error::Budget)?;
    result.resize(n,value);
    Ok(result)
}
fn fold(mode:usize,n:usize)->usize { mode.min(n-mode) }
fn mul(a:usize,b:usize)->Result<usize,Error>{a.checked_mul(b).ok_or(Error::Overflow)}
fn add(a:usize,b:usize)->Result<usize,Error>{a.checked_add(b).ok_or(Error::Overflow)}

/// Cov(P_k/E P_k, P_l/E P_l) of mean one-sided periodograms.
///
/// For overlapping windows separated by lag d, the Fourier coefficient
/// covariance and pseudo-covariance have squared moduli equal to the DFT
/// powers of w[t]w[t-d] at k-l and k+l, respectively, divided by (sum w^2)^2.
/// Isserlis' theorem adds both. Average over actual segment pairs, including
/// the finite K-lag weights. The one-sided scale cancels in this ratio.
/// Output row-major in strictly increasing selected FFT bins (DC and
/// Nyquist permitted here, never in the independent complex likelihood).
pub fn relative_power_covariance(plan:Plan<'_>)->Result<Vec<f64>,Error>{
    let n=plan.segment_samples;
    let k=plan.segment_count;
    let bins=plan.bins;
    if n<2 || n>(1usize<<30) || plan.overlap_samples>=n || k==0 ||
       (k as u128)>(1u128<<53) || bins.is_empty() ||
       bins.iter().any(|b|*b>n/2) || bins.windows(2).any(|p|p[0]>=p[1]){
        return Err(Error::Domain);
    }
    let modes=n/2+1;
    let cells=mul(bins.len(),bins.len())?;
    // Window, frequency mask, moment coefficients and final output.
    let bytes=add(add(mul(n,8)?,mul(modes,9)?)?,mul(cells,8)?)?;
    if bytes>plan.max_working_bytes{return Err(Error::Budget);}
    let mut used=zeros(modes,0u8)?;
    for &a in bins { for &b in bins { used[a.abs_diff(b)]=1; used[fold(a+b,n)]=1; } }
    let active=used.iter().filter(|x|**x!=0).count();
    let step=n-plan.overlap_samples;
    let last=(k-1).min((n-1)/step);
    // Closed-form count of overlap products, checked before the expensive DFT.
    let lag_count=last+1;
    let first=mul(lag_count,n)?;
    let triangular=if last%2==0 {mul(last/2,lag_count)?} else {mul(last,lag_count/2)?};
    let overlap_terms=first.checked_sub(mul(step,triangular)?).ok_or(Error::Overflow)?;
    if mul(overlap_terms,active)?>plan.max_dft_terms{return Err(Error::Work);}
    let mut w=zeros(n,1.0f64)?;
    if matches!(plan.window,Window::PeriodicHann){
        for (i,v) in w.iter_mut().enumerate(){*v=0.5-0.5*(TAU*i as f64/n as f64).cos();}
    }
    let norm=w.iter().map(|x|x*x).sum::<f64>().sqrt();
    for x in &mut w {*x/=norm;}
    let mut moment=zeros(modes,0.0f64)?;
    let kf=k as f64;
    for (mode,acc) in moment.iter_mut().enumerate(){
        if used[mode]==0 {continue;}
        for h in 0..=last {
            let d=h*step;
            let coefficient=if h==0 {1./kf} else {2.*(1.-h as f64/kf)/kf};
            let mut re=0.0;
            let mut im=0.0;
            for t in d..n {
                let v=w[t]*w[t-d];
                // Reduce the integer phase index before converting to
                // floating point; u128 prevents platform-size overflow.
                let phase=TAU*((t as u128*mode as u128 % n as u128) as f64/n as f64);
                let (s,c)=phase.sin_cos();
                re+=v*c;
                im+=v*s;
            }
            *acc+=coefficient*(re*re+im*im);
        }
    }
    let mut out=zeros(cells,0.0f64)?;
    for (i,&a) in bins.iter().enumerate(){
        for (j,&b) in bins.iter().enumerate(){
            out[i*bins.len()+j]=moment[a.abs_diff(b)]+moment[fold(a+b,n)];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    fn get(n:usize,overlap:usize,k:usize,window:Window,bins:&[usize])->Vec<f64>{
        relative_power_covariance(Plan{segment_samples:n,overlap_samples:overlap,
            segment_count:k,window,bins,max_working_bytes:100000,max_dft_terms:100000}).unwrap()
    }
    fn near(a:f64,b:f64){assert!((a-b).abs()<2e-14,"{a} != {b}");}
    #[test]
    fn boxcar_endpoints_and_overlap(){
        let a=get(8,0,4,Window::Boxcar,&[0,1,3,4]);
        for i in 0..4{for j in 0..4{near(a[4*i+j],if i!=j {0.} else if i==0||i==3{0.5}else{0.25});}}
        let odd=get(9,0,4,Window::Boxcar,&[4]);near(odd[0],0.25);
        // 50% rectangular overlap, even interior k, adjacent shared window
        // coefficient correlation 1/2, pseudo-covariance zero.
        let overlap=get(8,4,4,Window::Boxcar,&[2]);
        near(overlap[0],(4.+2.*3.*0.25)/16.);
    }
    #[test]
    fn exact_hann_adjacent_and_pseudo(){
        // DFT of w^2, normalized: DC=1; |lag 1|=2/3; |lag 2|=1/6.
        let a=get(16,0,1,Window::PeriodicHann,&[1,2,3,4,8]);
        near(a[0],1.+1./36.); // bin 1 pseudo-covariance at 2k=2
        near(a[6],1.); near(a[24],2.);
        near(a[1],4./9.); near(a[2],1./36.);
        near(a[3],0.);
    }
    #[test]
    fn finite_budget_and_invalid_bins(){
        let plan=|bins,max_working_bytes,max_dft_terms|Plan{segment_samples:16,
            overlap_samples:8,segment_count:4,window:Window::PeriodicHann,bins,
            max_working_bytes,max_dft_terms};
        assert_eq!(relative_power_covariance(plan(&[1,1],10000,10000)),Err(Error::Domain));
        assert_eq!(relative_power_covariance(plan(&[9],10000,10000)),Err(Error::Domain));
        assert_eq!(relative_power_covariance(plan(&[1,2],1,10000)),Err(Error::Budget));
        assert_eq!(relative_power_covariance(plan(&[1,2],10000,1)),Err(Error::Work));
    }
}
