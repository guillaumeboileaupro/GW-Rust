// SPDX-License-Identifier: GPL-3.0-only
//! Finite real block-Toeplitz Gaussian innovations.
//! R[h,i,j] = E[x_i(t) x_j(t+h)], R[-h]=R[h]^T.
//! No periodic extension, truncation, explicit inverse or diagonal jitter.
use crate::stationary_fourier::{Error, Limits};
use std::f64::consts::PI;

fn add(a:usize,b:usize)->Result<usize,Error>{a.checked_add(b).ok_or(Error::Overflow)}
fn mul(a:usize,b:usize)->Result<usize,Error>{a.checked_mul(b).ok_or(Error::Overflow)}
fn zeros(n:usize)->Result<Vec<f64>,Error>{
    let mut x=Vec::new();
    x.try_reserve_exact(n).map_err(|_|Error::Budget)?;
    x.resize(n,0.);
    Ok(x)
}

/// Conservative scalar-cell and operation bounds, including normalized lag
/// storage, both time-varying predictors and scratch. The input is borrowed.
pub(crate) fn requirements(blocks:usize,width:usize)->Result<(usize,usize),Error>{
    if blocks==0 || width==0{return Err(Error::Domain);}
    let p=mul(width,width)?;
    let l=mul(blocks,p)?;
    let cells=add(add(mul(3,l)?,mul(16,p)?)?,mul(4,width)?)?;
    let terms=add(mul(16,mul(mul(blocks,blocks)?,mul(p,width)?)?)?,mul(8,l)?)?;
    Ok((cells,terms))
}

fn check_limits(blocks:usize,width:usize,limits:Limits)->Result<(),Error>{
    let (cells,terms)=requirements(blocks,width)?;
    if mul(cells,8)?>limits.max_working_bytes{return Err(Error::Budget);}
    if terms>limits.max_terms{return Err(Error::Work);}
    Ok(())
}

/// Normalize each component by its own zero-lag standard deviation.
pub(crate) fn normalize(lags:&[f64],blocks:usize,width:usize)
    ->Result<(Vec<f64>,Vec<f64>),Error>{
    if blocks==0 || width==0{return Err(Error::Domain);}
    let p=mul(width,width)?;
    if lags.len()!=mul(blocks,p)? || lags.iter().any(|v|!v.is_finite()){
        return Err(Error::Domain);
    }
    let mut scale=zeros(width)?;
    for i in 0..width{
        let d=lags[i*width+i];
        if d<=0.{return Err(Error::NonPositive);}
        scale[i]=d.sqrt();
    }
    let mut r=zeros(lags.len())?;
    for (out,raw) in r.chunks_exact_mut(p).zip(lags.chunks_exact(p)){
        for i in 0..width{for j in 0..width{
            let v=(raw[i*width+j]/scale[i])/scale[j];
            if !v.is_finite() || v.abs()>1.+1e-12{return Err(Error::NonPositive);}
            out[i*width+j]=v;
        }}
    }
    for i in 0..width{
        r[i*width+i]=1.;
        for j in 0..i{
            let a=r[i*width+j];let b=r[j*width+i];
            if (a-b).abs()>1e-12{return Err(Error::Domain);}
            let v=0.5*a+0.5*b;
            r[i*width+j]=v;r[j*width+i]=v;
        }
    }
    Ok((r,scale))
}

fn cholesky(a:&[f64],l:&mut [f64],n:usize,floor:f64)->Result<(),Error>{
    l.fill(0.);
    for i in 0..n{for j in 0..=i{
        let v=a[i*n+j]-(0..j).map(|k|l[i*n+k]*l[j*n+k]).sum::<f64>();
        if i==j{
            if !v.is_finite() || v<=floor{return Err(Error::NonPositive);}
            l[i*n+i]=v.sqrt();
        }else{
            let x=v/l[j*n+j];
            if !x.is_finite(){return Err(Error::NonPositive);}
            l[i*n+j]=x;
        }
    }}
    Ok(())
}

// W = delta L^{-T}, K = W L^{-1}, by triangular solves row by row.
fn gain(delta:&[f64],l:&[f64],white:&mut [f64],k:&mut [f64],n:usize){
    for i in 0..n{
        for j in 0..n{
            white[i*n+j]=(delta[i*n+j]-(0..j).map(|t|white[i*n+t]*l[j*n+t]).sum::<f64>())/l[j*n+j];
        }
        for j in (0..n).rev(){
            k[i*n+j]=(white[i*n+j]-(j+1..n).map(|t|k[i*n+t]*l[t*n+j]).sum::<f64>())/l[j*n+j];
        }
    }
}

// Symmetric Schur complement update using the whitened cross-covariance.
fn reduce(c:&mut [f64],white:&[f64],n:usize){
    for i in 0..n{for j in 0..=i{
        let v=c[i*n+j]-(0..n).map(|k|white[i*n+k]*white[j*n+k]).sum::<f64>();
        c[i*n+j]=v;c[j*n+i]=v;
    }}
}

#[derive(Clone,Copy,Debug,PartialEq)]
pub struct GaussianStatistics{
    pub log_determinant:f64,
    pub quadratic:f64,
}

/// Evaluate normalized lag blocks, returning the physical log determinant
/// and, when provided, the quadratic of the physical observed data.
/// Caller has already checked requirements and normalized the input.
pub(crate) fn innovations(r:&[f64],scale:&[f64],blocks:usize,width:usize,
                         data:Option<&[f64]>)->Result<GaussianStatistics,Error>{
    let p=mul(width,width)?;
    let length=mul(blocks,width)?;
    if r.len()!=mul(blocks,p)? || scale.len()!=width || data.is_some_and(|x|
        x.len()!=length || x.iter().any(|v|!v.is_finite())){return Err(Error::Domain);}
    let mut a=zeros(mul(blocks-1,p)?)?;
    let mut b=zeros(mul(blocks-1,p)?)?;
    let mut f=zeros(p)?;f.copy_from_slice(&r[..p]);
    let mut g=zeros(p)?;g.copy_from_slice(&r[..p]);
    let mut lf=zeros(p)?;let mut lg=zeros(p)?;
    let mut delta=zeros(p)?;let mut dt=zeros(p)?;
    let mut wf=zeros(p)?;let mut wb=zeros(p)?;
    let mut kf=zeros(p)?;let mut kb=zeros(p)?;
    let mut aa=zeros(p)?;let mut bb=zeros(p)?;
    let mut z=zeros(width)?;
    let floor=64.*f64::EPSILON*length as f64;
    let reciprocity=512.*f64::EPSILON*length as f64;
    let mut logdet=0.;let mut quadratic=0.;
    let scale_log=2.*scale.iter().map(|x|x.ln()).sum::<f64>();
    for m in 0..blocks{
        if m>0{
            // Covariance of the forward and backward prediction residuals.
            // A_j predicts x_m from x_(m-j); B_j predicts x_0 from x_j.
            for i in 0..width{for j in 0..width{
                let mut v=r[m*p+j*width+i];
                let mut w=r[m*p+j*width+i];
                for h in 1..m{
                    let o=(h-1)*p;
                    let lag=(m-h)*p;
                    for k in 0..width{
                        v-=a[o+i*width+k]*r[lag+j*width+k];
                        w-=b[o+j*width+k]*r[lag+k*width+i];
                    }
                }
                // Independent forward/backward residual expressions should
                // agree. Reject numerical loss of reciprocity, never repair it.
                if !v.is_finite() || !w.is_finite() || (v-w).abs()>reciprocity{
                    return Err(Error::NonPositive);
                }
                delta[i*width+j]=v;dt[j*width+i]=v;
            }}
            gain(&delta,&lg,&mut wf,&mut kf,width);
            gain(&dt,&lf,&mut wb,&mut kb,width);
            reduce(&mut f,&wf,width);reduce(&mut g,&wb,width);
            // Each pair A_j / B_(m-j) is read before either is overwritten.
            for h in 1..m{
                let ao=(h-1)*p;
                let bo=(m-h-1)*p;
                for i in 0..width{for j in 0..width{
                    aa[i*width+j]=a[ao+i*width+j]-(0..width)
                        .map(|k|kf[i*width+k]*b[bo+k*width+j]).sum::<f64>();
                    bb[i*width+j]=b[bo+i*width+j]-(0..width)
                        .map(|k|kb[i*width+k]*a[ao+k*width+j]).sum::<f64>();
                }}
                a[ao..ao+p].copy_from_slice(&aa);
                b[bo..bo+p].copy_from_slice(&bb);
            }
            a[(m-1)*p..m*p].copy_from_slice(&kf);
            b[(m-1)*p..m*p].copy_from_slice(&kb);
        }
        // Both directed innovations must be resolved positive definite.
        cholesky(&f,&mut lf,width,floor)?;
        cholesky(&g,&mut lg,width,floor)?;
        logdet+=scale_log+2.*(0..width).map(|i|lf[i*width+i].ln()).sum::<f64>();
        if let Some(x)=data{
            for i in 0..width{
                let mut v=x[m*width+i]/scale[i];
                for h in 1..=m{
                    let o=(h-1)*p+i*width;
                    let t=(m-h)*width;
                    for j in 0..width{v-=a[o+j]*(x[t+j]/scale[j]);}
                }
                z[i]=(v-(0..i).map(|j|lf[i*width+j]*z[j]).sum::<f64>())/lf[i*width+i];
                quadratic+=z[i]*z[i];
            }
        }
        if !logdet.is_finite() || !quadratic.is_finite(){return Err(Error::NonFinite);}
    }
    Ok(GaussianStatistics{log_determinant:logdet,quadratic})
}

/// Validate all finite block-Toeplitz leading principal innovations.
/// O(blocks^2 width^3) arithmetic and O(blocks width^2) storage.
pub fn log_determinant(lags:&[f64],blocks:usize,width:usize,limits:Limits)->Result<f64,Error>{
    check_limits(blocks,width,limits)?;
    let (r,scale)=normalize(lags,blocks,width)?;
    Ok(innovations(&r,&scale,blocks,width,None)?.log_determinant)
}

/// Exact stationary finite Gaussian statistics for interleaved data.
pub fn statistics(lags:&[f64],blocks:usize,width:usize,data:&[f64],
                  limits:Limits)->Result<GaussianStatistics,Error>{
    check_limits(blocks,width,limits)?;
    let (r,scale)=normalize(lags,blocks,width)?;
    innovations(&r,&scale,blocks,width,Some(data))
}

/// Normalized Gaussian joint negative log-density (physical coordinates).
pub fn gaussian_nll(lags:&[f64],blocks:usize,width:usize,data:&[f64],limits:Limits)->Result<f64,Error>{
    let s=statistics(lags,blocks,width,data,limits)?;
    let value=0.5*(mul(blocks,width)? as f64*(2.*PI).ln()+s.log_determinant+s.quadratic);
    if !value.is_finite(){return Err(Error::NonFinite);}
    Ok(value)
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::stationary_fourier::real_gaussian_nll;

    fn limits()->Limits{Limits{max_working_bytes:16_000_000,max_terms:40_000_000}}

    fn dense(lags:&[f64],blocks:usize,width:usize)->Vec<f64>{
        let n=blocks*width;
        let mut out=vec![0.;n*n];
        for i in 0..n{for j in 0..n{
            let (s,t)=(i/width,j/width);
            let (a,b)=(i%width,j%width);
            out[i*n+j]=if t>=s{lags[((t-s)*width+a)*width+b]}
                        else{lags[((s-t)*width+b)*width+a]};
        }}
        out
    }

    #[test]
    fn scalar_ar1_analytic_density_and_logdet(){
        let n=80;
        let rho=-0.7f64;
        let scale=1e-22;
        let lag:Vec<_>=(0..n).map(|h|scale*scale*rho.powi(h as i32)).collect();
        let data:Vec<_>=(0..n).map(|i|scale*(i as f64*0.31).cos()).collect();
        let s=statistics(&lag,n,1,&data,limits()).unwrap();
        let v=1.-rho*rho;
        let q=(data[0]/scale).powi(2)+(1..n).map(|i|
            ((data[i]-rho*data[i-1])/scale).powi(2)/v).sum::<f64>();
        let det=2.*n as f64*scale.ln()+(n-1) as f64*v.ln();
        assert!((s.quadratic-q).abs()<2e-12);
        assert!((s.log_determinant-det).abs()<2e-10);
    }

    #[test]
    fn directed_delayed_driver_against_dense(){
        // x=u, y=.6*u(t-1)+.8*v; u,v independent AR(1) with same rho.
        for rho in [0.65f64,-0.5]{
            let n=12;
            let scale=[1e-22,1e-16];
            let mut r=vec![0.;n*4];
            for h in 0..n{
                let h=h as i32;
                let v=rho.powi(h);
                let o=h as usize*4;
                r[o]=v*scale[0]*scale[0];
                r[o+1]=0.6*rho.powi((h-1).abs())*scale[0]*scale[1];
                r[o+2]=0.6*rho.powi(h+1)*scale[0]*scale[1];
                r[o+3]=v*scale[1]*scale[1];
            }
            let z:Vec<_>=(0..n*2).map(|i|(i as f64*0.37).sin()*scale[i%2]).collect();
            let reference=real_gaussian_nll(&z,&dense(&r,n,2),limits()).unwrap();
            let got=gaussian_nll(&r,n,2,&z,limits()).unwrap();
            assert!((got-reference).abs()<2e-11);
            let logdet=log_determinant(&r,n,2,limits()).unwrap();
            let nll_zero=real_gaussian_nll(&vec![0.;n*2],&dense(&r,n,2),limits()).unwrap();
            assert!((logdet-(2.*nll_zero-(2*n) as f64*(2.*PI).ln())).abs()<2e-11);
        }
    }

    #[test]
    fn invalid_lags_and_linear_storage_gate(){
        assert_eq!(log_determinant(&[1.,0.4,0.,1.],1,2,limits()),Err(Error::Domain));
        assert_eq!(log_determinant(&[1.,1.],2,1,limits()),Err(Error::NonPositive));
        assert_eq!(log_determinant(&[1.,0.9,-0.9],3,1,limits()),Err(Error::NonPositive));
        assert_eq!(statistics(&[1.],1,1,&[f64::NAN],limits()),Err(Error::Domain));
        // A 128x3 coefficient sequence fits its structured budget but not
        // a dense 384x384 Cholesky workspace. White identity logdet is zero.
        let n=128;let c=3;let mut r=vec![0.;n*c*c];
        for i in 0..c{r[i*c+i]=1.;}
        let tight=Limits{max_working_bytes:40_000,max_terms:20_000_000};
        assert_eq!(log_determinant(&r,n,c,tight).unwrap(),0.);
        assert_eq!(real_gaussian_nll(&vec![0.;n*c],&dense(&r,n,c),tight),Err(Error::Budget));
        assert_eq!(log_determinant(&r,n,c,Limits{max_working_bytes:64,max_terms:20_000_000}),
                   Err(Error::Budget));
        assert_eq!(log_determinant(&r,n,c,Limits{max_working_bytes:40_000,max_terms:1}),
                   Err(Error::Work));
    }
}
