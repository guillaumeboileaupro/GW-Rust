// SPDX-License-Identifier: GPL-3.0-only
//! Finite real time-varying causal tap response and projected covariance.
//! y[t,o] = sum_(j,a) H[t,j,o,a] x[t + max_delay - delay[j],a].
//! x begins max_delay samples before y. No periodic extension.
use crate::block_toeplitz;
use crate::stationary_fourier::{add,basis,cross_lag,limit,mul,sum,zeros,Error,Geometry,Limits};

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct ResponseDimensions{
    pub latent_samples:usize,
    pub latent_values:usize,
    pub output_values:usize,
    pub response_values:usize,
    pub lag_values:usize,
    pub rows_per_segment:usize,
    pub rows:usize,
}

pub fn dimensions(g:&Geometry<'_>,outputs:usize,latents:usize,delays:&[usize])
    ->Result<ResponseDimensions,Error>{
    if outputs==0 || latents==0 || delays.is_empty() || delays.windows(2).any(|p|p[0]>=p[1]){
        return Err(Error::Domain);
    }
    let d=g.dimensions()?;
    let latent_samples=add(d.used_samples,*delays.last().ok_or(Error::Domain)?)?;
    let output_values=mul(d.used_samples,outputs)?;
    Ok(ResponseDimensions{
        latent_samples,
        latent_values:mul(latent_samples,latents)?,
        output_values,
        response_values:mul(mul(output_values,delays.len())?,latents)?,
        lag_values:mul(mul(latent_samples,latents)?,latents)?,
        rows_per_segment:mul(d.rows_per_segment,outputs)?,
        rows:mul(d.rows,outputs)?,
    })
}

/// Apply the explicit sampled linear operator to a complete latent record.
/// Response order is (used output time, tap, output channel, latent channel).
/// Returned samples cover the used output prefix, not any discarded tail.
pub fn apply(g:&Geometry<'_>,outputs:usize,latents:usize,delays:&[usize],
             response:&[f64],input:&[f64],limits:Limits)->Result<Vec<f64>,Error>{
    let d=dimensions(g,outputs,latents,delays)?;
    if response.len()!=d.response_values || input.len()!=d.latent_values ||
        response.iter().chain(input).any(|v|!v.is_finite()){return Err(Error::Domain);}
    limit(d.output_values,sum(&[d.response_values,d.latent_values,d.output_values])?,limits)?;
    let mut out=zeros(d.output_values)?;
    let max_delay=delays[delays.len()-1];
    let taps=delays.len();
    for t in 0..d.output_values/outputs{
        for o in 0..outputs{
            let mut v=0.;
            for (j,&delay) in delays.iter().enumerate(){
                let hi=((t*taps+j)*outputs+o)*latents;
                let xi=(t+max_delay-delay)*latents;
                for a in 0..latents{v+=response[hi+a]*input[xi+a];}
            }
            out[t*outputs+o]=v;
        }
    }
    if out.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}

/// Exact covariance of selected real Fourier coordinates from stationary
/// latent Gaussian channels and a time-dependent deterministic tap operator.
/// Lag convention R[h,a,b]=E[x_a(t)x_b(t+h)], negative lag transposes.
/// The latent finite sample model must be resolved positive definite.
/// Output is dense because time variation generally breaks block Toeplitz.
/// No dense latent sample covariance or global response matrix is allocated.
pub fn covariance(g:&Geometry<'_>,outputs:usize,latents:usize,delays:&[usize],
                  response:&[f64],lags:&[f64],limits:Limits)->Result<Vec<f64>,Error>{
    let d=dimensions(g,outputs,latents,delays)?;
    let gdim=g.dimensions()?;
    if response.len()!=d.response_values || lags.len()!=d.lag_values ||
        response.iter().chain(lags).any(|v|!v.is_finite()){return Err(Error::Domain);}
    let n=g.segment_samples;
    let per=gdim.rows_per_segment;
    let q=d.rows_per_segment;
    let k=g.segment_count;
    let max_delay=delays[delays.len()-1];
    let taps=delays.len();
    let support=add(n,max_delay)?;
    let width=mul(support,latents)?;
    let basis_cells=mul(per,n)?;
    let projected_cells=mul(d.rows,width)?;
    let scratch=mul(q,width)?;
    let output_cells=mul(d.rows,d.rows)?;
    let (latent_cells,latent_terms)=block_toeplitz::requirements(d.latent_samples,latents)?;
    let pairs=mul(k,add(k,1)?)?/2;
    let projection_terms=mul(mul(mul(d.rows,n)?,taps)?,latents)?;
    let covariance_terms=mul(pairs,add(mul(scratch,width)?,mul(mul(q,q)?,width)?)?)?;
    // Charge input scanning, normalized lag/predictor scratch, all local
    // projected rows, output matrix, and the per-block multiplication.
    let cells=sum(&[d.lag_values,latents,basis_cells,n,projected_cells,scratch,output_cells])?;
    let terms=sum(&[latent_terms,d.response_values,d.lag_values,basis_cells,
                    projected_cells,projection_terms,covariance_terms,output_cells])?;
    limit(cells.max(latent_cells),terms,limits)?;
    let (r,scale)=block_toeplitz::normalize(lags,d.latent_samples,latents)?;
    block_toeplitz::innovations(&r,&scale,d.latent_samples,latents,None)?;
    let a=basis(g,gdim)?;
    // Each segment's rows are supported on n+max_delay latent samples.
    // Normalize latent channels once; coefficients retain output units.
    let step=n-g.overlap_samples;
    let mut b=zeros(projected_cells)?;
    for s in 0..k{
        for o in 0..outputs{
            for u in 0..per{
                let base=(s*q+o*per+u)*width;
                for i in 0..n{
                    let t=s*step+i;
                    let av=a[u*n+i];
                    for (j,&delay) in delays.iter().enumerate(){
                        let hi=((t*taps+j)*outputs+o)*latents;
                        let bi=base+(i+max_delay-delay)*latents;
                        for c in 0..latents{b[bi+c]+=av*(response[hi+c]*scale[c]);}
                    }
                }
            }
        }
    }
    if b.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    let mut tmp=zeros(scratch)?;
    let mut out=zeros(output_cells)?;
    for s in 0..k{
        for t in s..k{
            // tmp[j,i] = sum_l Cov(x_s[i],x_t[l]) B_t[j,l].
            // Read the directed latent lag on demand.
            for j in 0..q{
                let row=(t*q+j)*width;
                for i in 0..width{
                    let time_s=s*step+i/latents;
                    let ci=i%latents;
                    tmp[j*width+i]=(0..width).map(|l|
                        cross_lag(&r,latents,time_s,t*step+l/latents,ci,l%latents)*b[row+l]
                    ).sum();
                }
            }
            for i in 0..q{
                let row=(s*q+i)*width;
                for j in 0..q{
                    if s==t && j<i{continue;}
                    let v=(0..width).map(|l|b[row+l]*tmp[j*width+l]).sum::<f64>();
                    let u=s*q+i;let w=t*q+j;
                    out[u*d.rows+w]=v;out[w*d.rows+u]=v;
                }
            }
        }
    }
    if out.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::stationary_fourier::{multichannel_covariance,real_gaussian_nll};
    use crate::welch_statistics::Window;

    fn limits()->Limits{Limits{max_working_bytes:8_000_000,max_terms:20_000_000}}

    #[test]
    fn varying_gain_and_causal_delay_analytic(){
        let g=Geometry{segment_samples:2,overlap_samples:0,segment_count:2,
            window:Window::Boxcar,detrend_mean:false,bins:&[0,1]};
        let delays=[0,1];
        // y0=x0 (latent record index 1), y1=2*x0,
        // y2=3*x2, y3=x2+x3. Five latent samples including prehistory.
        let h=[1.,0.,0.,2.,3.,0.,1.,1.];
        let r=[1.,0.,0.,0.,0.];
        let input=[10.,1.,2.,3.,4.];
        let samples=apply(&g,1,1,&delays,&h,&input,limits()).unwrap();
        assert_eq!(samples,vec![1.,2.,9.,7.]);
        let c=covariance(&g,1,1,&delays,&h,&r,limits()).unwrap();
        // z0=(x0+2*x0)/sqrt2, z1=(x0-2*x0)/sqrt2.
        assert!((c[0]-4.5).abs()<2e-15);
        assert!((c[1]+1.5).abs()<2e-15);
        assert!((c[5]-0.5).abs()<2e-15);
        // z2=(4*x2+x3)/sqrt2, z3=(2*x2-x3)/sqrt2.
        assert!((c[10]-8.5).abs()<3e-15);
        assert!((c[11]-3.5).abs()<2e-15);
        assert_eq!(c[2],0.);
        // y0/y1 reuse exactly one latent sample: full z is singular.
        assert_eq!(real_gaussian_nll(&[0.;4],&c,limits()),Err(Error::NonPositive));
    }

    #[test]
    fn identity_stationary_limit_and_budgets(){
        let g=Geometry{segment_samples:7,overlap_samples:3,segment_count:3,
            window:Window::PeriodicHann,detrend_mean:true,bins:&[1,3]};
        let length=g.dimensions().unwrap().used_samples;
        let mut r=vec![0.;length*4];
        let rho=0.65f64;
        for h in 0..length{
            r[h*4]=rho.powi(h as i32);
            r[h*4+3]=r[h*4];
            r[h*4+1]=0.6*rho.powi((h as i32-1).abs());
            r[h*4+2]=0.6*rho.powi(h as i32+1);
        }
        let response=[1.,0.,0.,1.].repeat(length);
        let reference=multichannel_covariance(&g,2,&r,limits()).unwrap();
        let got=covariance(&g,2,2,&[0],&response,&r,limits()).unwrap();
        for (x,y) in got.iter().zip(reference){assert!((*x-y).abs()<3e-14);}
        assert_eq!(covariance(&g,2,2,&[0],&response,&r,
            Limits{max_working_bytes:64,max_terms:20_000_000}),Err(Error::Budget));
        assert_eq!(covariance(&g,2,2,&[0],&response,&r,
            Limits{max_working_bytes:8_000_000,max_terms:1}),Err(Error::Work));
        assert_eq!(dimensions(&g,2,2,&[1,1]),Err(Error::Domain));
        assert_eq!(dimensions(&g,2,2,&[usize::MAX]),Err(Error::Overflow));
        let bad=[1.,0.9,-0.9];
        let small=Geometry{segment_samples:3,overlap_samples:0,segment_count:1,
            window:Window::Boxcar,detrend_mean:false,bins:&[1]};
        assert_eq!(covariance(&small,1,1,&[0],&[1.;3],&bad,limits()),Err(Error::NonPositive));
    }
}
