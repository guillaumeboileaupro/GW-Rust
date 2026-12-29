// SPDX-License-Identifier: GPL-3.0-only
//! Finite real stationary Gaussian coefficient covariance and real NLL.
//! A stationary covariance model, not a likelihood for averaged spectra.
use crate::welch_statistics::Window;
use std::f64::consts::{PI, TAU};
use std::fmt;

#[derive(Debug,PartialEq,Eq)]
pub enum Error { Domain, Overflow, Budget, Work, NonPositive, NonFinite }
impl fmt::Display for Error {
    fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{write!(f,"stationary Fourier: {:?}",self)}
}
#[derive(Clone,Copy)]
pub struct Limits { pub max_working_bytes:usize, pub max_terms:usize }
pub struct Geometry<'a>{
    pub segment_samples:usize,
    pub overlap_samples:usize,
    pub segment_count:usize,
    pub window:Window,
    pub detrend_mean:bool,
    pub bins:&'a [usize],
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Dimensions{pub used_samples:usize,pub rows_per_segment:usize,pub rows:usize}

fn mul(a:usize,b:usize)->Result<usize,Error>{a.checked_mul(b).ok_or(Error::Overflow)}
fn add(a:usize,b:usize)->Result<usize,Error>{a.checked_add(b).ok_or(Error::Overflow)}
fn sum(values:&[usize])->Result<usize,Error>{values.iter().try_fold(0usize,|a,&b|add(a,b))}
fn zeros(n:usize)->Result<Vec<f64>,Error>{
    let mut v=Vec::new();
    v.try_reserve_exact(n).map_err(|_|Error::Budget)?;
    v.resize(n,0.);Ok(v)
}
fn limit(cells:usize,terms:usize,limits:Limits)->Result<(),Error>{
    if mul(cells,8)?>limits.max_working_bytes{return Err(Error::Budget);}
    if terms>limits.max_terms{return Err(Error::Work);}
    Ok(())
}
fn endpoint(k:usize,n:usize)->bool{k==0 || (n%2==0 && k==n/2)}

impl Geometry<'_>{
    pub fn dimensions(&self)->Result<Dimensions,Error>{
        let n=self.segment_samples;
        if n<2 || n>(1usize<<30) || self.overlap_samples>=n || self.segment_count==0 ||
           self.bins.is_empty() || self.bins.iter().any(|&k|k>n/2) ||
           self.bins.windows(2).any(|p|p[0]>=p[1]){
            return Err(Error::Domain);
        }
        let d=self.bins.iter().try_fold(0,|v,&k|add(v,if endpoint(k,n){1}else{2}))?;
        let used=add(n,mul(self.segment_count-1,n-self.overlap_samples)?)?;
        Ok(Dimensions{used_samples:used,rows_per_segment:d,rows:mul(d,self.segment_count)?})
    }
}

// Rows are normalized by sqrt(sum(window^2)), before detrending. For
// arithmetic-mean removal apply P=I-11^T/N to the coefficient row.
// DC/even Nyquist have one exactly real coordinate.
fn basis(g:&Geometry<'_>,d:Dimensions)->Result<Vec<f64>,Error>{
    let n=g.segment_samples;
    let mut w=zeros(n)?;
    for (i,v) in w.iter_mut().enumerate(){
        *v=match g.window{Window::Boxcar=>1.,Window::PeriodicHann=>0.5-0.5*(TAU*i as f64/n as f64).cos()};
    }
    let norm=w.iter().map(|x|x*x).sum::<f64>().sqrt();
    for x in &mut w{*x/=norm;}
    let mut a=zeros(mul(d.rows_per_segment,n)?)?;
    let mut row=0;
    for &k in g.bins{
        let real_only=endpoint(k,n);
        for i in 0..n{
            if real_only{
                a[row*n+i]=if k==0 || i%2==0{w[i]}else{-w[i]};
            }else{
                let phase=TAU*((i as u128*k as u128%n as u128) as f64/n as f64);
                let (s,c)=phase.sin_cos();
                a[row*n+i]=w[i]*c;
                a[(row+1)*n+i]=-w[i]*s;
            }
        }
        row+=if real_only{1}else{2};
    }
    if g.detrend_mean{
        for (i,r) in a.chunks_exact_mut(n).enumerate(){
            if i==0 && g.bins[0]==0 && matches!(g.window,Window::Boxcar){
                r.fill(0.);
            }else{
                let mean=r.iter().sum::<f64>()/n as f64;
                for x in r{*x-=mean;}
            }
        }
    }
    Ok(a)
}

// Validate the complete finite Toeplitz sample covariance by the
// Levinson reflection/innovation recursion. No omitted lag or diagonal
// jitter; reject invalid or unresolved innovation variance.
fn normalized_lags(r:&[f64],len:usize)->Result<Vec<f64>,Error>{
    if r.len()!=len || !r[0].is_finite() || r[0]<=0. || r.iter().any(|x|!x.is_finite()){
        return Err(Error::Domain);
    }
    let mut x=zeros(len)?;
    for (dst,s) in x.iter_mut().zip(r){*dst=*s/r[0];}
    if x.iter().any(|v|!v.is_finite() || v.abs()>1.){return Err(Error::NonPositive);}
    let mut old=zeros(len)?;
    let mut new=zeros(len)?;
    let mut variance=1.0;
    for m in 1..len{
        let residual=x[m]-(1..m).map(|j|old[j-1]*x[m-j]).sum::<f64>();
        let reflection=residual/variance;
        if !reflection.is_finite() || reflection.abs()>=1.{return Err(Error::NonPositive);}
        for j in 1..m{new[j-1]=old[j-1]-reflection*old[m-j-1];}
        new[m-1]=reflection;
        variance*=1.-reflection*reflection;
        if !variance.is_finite() || variance<=64.*f64::EPSILON{return Err(Error::NonPositive);}
        std::mem::swap(&mut old,&mut new);
    }
    Ok(x)
}

/// Projection of a real calibrated zero-mean sample record. Exact used
/// samples only; caller removes declared discarded tail. Order is
/// (segment, increasing bin, real, imaginary if interior).
pub fn real_coefficients(g:&Geometry<'_>,samples:&[f64],limits:Limits)->Result<Vec<f64>,Error>{
    let d=g.dimensions()?;
    let n=g.segment_samples;
    if samples.len()!=d.used_samples || samples.iter().any(|x|!x.is_finite()){return Err(Error::Domain);}
    let basis_cells=mul(d.rows_per_segment,n)?;
    limit(sum(&[basis_cells,n,d.rows])?,add(basis_cells,mul(d.rows,n)?)?,limits)?;
    let a=basis(g,d)?;
    let mut out=zeros(d.rows)?;
    let step=n-g.overlap_samples;
    for s in 0..g.segment_count{
        for r in 0..d.rows_per_segment{
            out[s*d.rows_per_segment+r]=a[r*n..(r+1)*n].iter()
                .zip(&samples[s*step..s*step+n]).map(|(x,y)|x*y).sum();
        }
    }
    if out.iter().any(|x|!x.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}

/// Exact coefficient covariance for a real finite stationary sample
/// model R[s,t]=autocovariance[abs(s-t)], in physical sample units^2.
/// Use block Toeplitz in segment index; never materialize dense sample R.
pub fn stationary_covariance(g:&Geometry<'_>,autocovariance:&[f64],limits:Limits)->Result<Vec<f64>,Error>{
    let d=g.dimensions()?;
    let n=g.segment_samples;
    let q=d.rows_per_segment;
    let cells=mul(d.rows,d.rows)?;
    let b=mul(q,n)?;
    let block=mul(q,q)?;
    let work=sum(&[mul(2,mul(d.used_samples,d.used_samples)?)?,b,
        mul(g.segment_count,add(mul(b,n)?,mul(block,n)?)?)?,cells])?;
    limit(sum(&[cells,mul(2,b)?,block,n,mul(3,d.used_samples)?])?,work,limits)?;
    let r=normalized_lags(autocovariance,d.used_samples)?;
    let a=basis(g,d)?;
    let mut tmp=zeros(b)?;
    let mut c=zeros(block)?;
    let mut out=zeros(cells)?;
    let step=n-g.overlap_samples;
    for h in 0..g.segment_count{
        let offset=h*step;
        // tmp[j,i] = sum_l R(offset+l-i) A[j,l].
        for j in 0..q{
            for i in 0..n{
                let mut v=0.;
                for l in 0..n{v+=r[(offset+l).abs_diff(i)]*a[j*n+l];}
                tmp[j*n+i]=v;
            }
        }
        for i in 0..q{
            for j in 0..q{
                if h==0 && j<i{c[i*q+j]=c[j*q+i];continue;}
                let mut v=0.;
                for l in 0..n{v+=a[i*n+l]*tmp[j*n+l];}
                c[i*q+j]=v*autocovariance[0];
            }
        }
        for s in 0..g.segment_count-h{
            let t=s+h;
            for i in 0..q{for j in 0..q{
                let u=s*q+i;let v=t*q+j;
                out[u*d.rows+v]=c[i*q+j];out[v*d.rows+u]=c[i*q+j];
            }}
        }
    }
    if out.iter().any(|x|!x.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}


/// Geometry for interleaved real samples (time, channel) and output
/// (segment, channel, selected bin, real/imaginary component).
pub fn multichannel_dimensions(g:&Geometry<'_>,channels:usize)->Result<(usize,usize,usize),Error>{
    if channels==0{return Err(Error::Domain);}
    let d=g.dimensions()?;
    Ok((mul(d.used_samples,channels)?,mul(d.rows_per_segment,channels)?,mul(d.rows,channels)?))
}

pub fn multichannel_coefficients(g:&Geometry<'_>,channels:usize,samples:&[f64],
                                 limits:Limits)->Result<Vec<f64>,Error>{
    let d=g.dimensions()?;
    let (length,q,rows)=multichannel_dimensions(g,channels)?;
    if samples.len()!=length || samples.iter().any(|v|!v.is_finite()){return Err(Error::Domain);}
    let n=g.segment_samples;
    let basis_cells=mul(d.rows_per_segment,n)?;
    limit(sum(&[basis_cells,n,rows])?,sum(&[length,basis_cells,mul(rows,n)?])?,limits)?;
    let a=basis(g,d)?;
    let mut out=zeros(rows)?;
    let step=n-g.overlap_samples;
    for s in 0..g.segment_count{
        for c in 0..channels{
            for r in 0..d.rows_per_segment{
                out[s*q+c*d.rows_per_segment+r]=(0..n)
                    .map(|i|a[r*n+i]*samples[(s*step+i)*channels+c]).sum();
            }
        }
    }
    if out.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}

// Positive lag convention R[h,i,j] = E[x_i(t) x_j(t+h)].
// Negative lags are inferred by transpose, not by symmetry at h>0.
fn cross_lag(r:&[f64],c:usize,t:usize,u:usize,i:usize,j:usize)->f64{
    if u>=t{r[((u-t)*c+i)*c+j]}else{r[((t-u)*c+j)*c+i]}
}

/// Dense, diagonal-equilibrated Cholesky of the full finite sample
/// correlation operator, evaluated directly from oriented lag blocks.
/// Only the factor is allocated; no second dense sample matrix.
/// This validation is cubic in the full sample-channel count.
fn validate_block_toeplitz(r:&[f64],channels:usize,length:usize)->Result<(),Error>{
    let dim=mul(length,channels)?;
    let mut l=zeros(mul(dim,dim)?)?;
    let floor=64.*f64::EPSILON*dim as f64;
    for i in 0..dim{
        for j in 0..=i{
            let v=cross_lag(r,channels,i/channels,j/channels,i%channels,j%channels)
                -(0..j).map(|k|l[i*dim+k]*l[j*dim+k]).sum::<f64>();
            if i==j{
                if !v.is_finite() || v<=floor{return Err(Error::NonPositive);}
                l[i*dim+i]=v.sqrt();
            }else{
                let x=v/l[j*dim+j];
                if !x.is_finite(){return Err(Error::NonPositive);}
                l[i*dim+j]=x;
            }
        }
    }
    Ok(())
}

/// Complete finite multichannel covariance. The lag array has shape
/// (used_samples, channels, channels), in physical amplitude squared.
/// Zero-lag must be symmetric; positive-lag cross blocks can be asymmetric.
/// Validate strict finite-record PD before projection. Redundant
/// projected coordinates are allowed here but rejected by the NLL.
pub fn multichannel_covariance(g:&Geometry<'_>,channels:usize,lags:&[f64],
                               limits:Limits)->Result<Vec<f64>,Error>{
    let d=g.dimensions()?;
    let (length,q,rows)=multichannel_dimensions(g,channels)?;
    let n=g.segment_samples;
    let per=d.rows_per_segment;
    let pairs=mul(channels,channels)?;
    let lag_cells=mul(d.used_samples,pairs)?;
    if lags.len()!=lag_cells || lags.iter().any(|v|!v.is_finite()){return Err(Error::Domain);}
    let sample_cells=mul(length,length)?;
    let cells=mul(rows,rows)?;
    let b=mul(per,n)?;
    let block=mul(per,per)?;
    // Conservative work/storage limits, with checked shape arithmetic.
    let validation_work=mul(sample_cells,length)?;
    let projection_work=mul(mul(g.segment_count,pairs)?,
                            add(mul(b,n)?,mul(block,n)?)?)?;
    let work=sum(&[validation_work,projection_work,lag_cells,b,cells])?;
    let validation_storage=sum(&[lag_cells,channels,sample_cells])?;
    let projection_storage=sum(&[lag_cells,channels,mul(2,b)?,block,n,cells])?;
    limit(validation_storage.max(projection_storage),work,limits)?;
    let mut scale=zeros(channels)?;
    for i in 0..channels{
        let v=lags[i*channels+i];
        if v<=0.{return Err(Error::NonPositive);}
        scale[i]=v.sqrt();
    }
    let mut r=zeros(lag_cells)?;
    for h in 0..d.used_samples{
        for i in 0..channels{
            for j in 0..channels{
                let index=(h*channels+i)*channels+j;
                let v=(lags[index]/scale[i])/scale[j];
                if !v.is_finite() || v.abs()>1.+1e-12{return Err(Error::NonPositive);}
                r[index]=v;
            }
        }
    }
    for i in 0..channels{
        r[i*channels+i]=1.;
        for j in 0..i{
            let a=r[i*channels+j];let b=r[j*channels+i];
            if (a-b).abs()>1e-12{return Err(Error::Domain);}
            let v=0.5*a+0.5*b;
            r[i*channels+j]=v;r[j*channels+i]=v;
        }
    }
    validate_block_toeplitz(&r,channels,d.used_samples)?;
    let a=basis(g,d)?;
    let mut tmp=zeros(b)?;
    let mut out=zeros(cells)?;
    let step=n-g.overlap_samples;
    // Block Toeplitz in segment index. Within each block retain the
    // directed channel-pair relation and distinct real/imaginary rows.
    for h in 0..g.segment_count{
        let offset=h*step;
        for ci in 0..channels{
            for cj in 0..channels{
                if h==0 && cj<ci{continue;}
                for j in 0..per{
                    for i in 0..n{
                        tmp[j*n+i]=(0..n)
                            .map(|l|cross_lag(&r,channels,i,offset+l,ci,cj)*a[j*n+l]).sum();
                    }
                }
                for i in 0..per{
                    for j in 0..per{
                        if h==0 && ci==cj && j<i{continue;}
                        let v=(0..n).map(|l|a[i*n+l]*tmp[j*n+l]).sum::<f64>();
                        let v=(v*scale[ci])*scale[cj];
                        for s in 0..g.segment_count-h{
                            let u=s*q+ci*per+i;
                            let w=(s+h)*q+cj*per+j;
                            out[u*rows+w]=v;out[w*rows+u]=v;
                        }
                    }
                }
            }
        }
    }
    if out.iter().any(|v|!v.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}

/// Proper real multivariate Gaussian NLL (not a complex-bin count).
/// Covariance is full row-major symmetric. Tiny roundoff asymmetry is
/// averaged after diagonal equilibration; singular or unresolved correlation
/// pivots reject. Each coordinate retains its physical determinant scale.
pub fn real_gaussian_nll(data:&[f64],covariance:&[f64],limits:Limits)->Result<f64,Error>{
    let n=data.len();
    let cells=mul(n,n)?;
    if n==0 || covariance.len()!=cells || data.iter().chain(covariance).any(|x|!x.is_finite()){
        return Err(Error::Domain);
    }
    let work=add(mul(cells,n)?,mul(3,cells)?)?;
    limit(add(cells,mul(2,n)?)?,work,limits)?;
    let mut scale=zeros(n)?;
    for i in 0..n{
        let v=covariance[i*n+i];
        if v<=0.{return Err(Error::NonPositive);}
        scale[i]=v.sqrt();
    }
    let mut l=zeros(cells)?;
    let mut z=zeros(n)?;
    let mut logdet=0.;
    let floor=64.*f64::EPSILON*n as f64;
    for i in 0..n{
        for j in 0..=i{
            let a=(covariance[i*n+j]/scale[i])/scale[j];
            let b=(covariance[j*n+i]/scale[j])/scale[i];
            if !a.is_finite() || !b.is_finite() || (a-b).abs()>1e-12{return Err(Error::Domain);}
            let v=0.5*a+0.5*b-(0..j).map(|k|l[i*n+k]*l[j*n+k]).sum::<f64>();
            if i==j{
                if !v.is_finite() || v<=floor{return Err(Error::NonPositive);}
                l[i*n+i]=v.sqrt();
                logdet+=v.ln()+2.*scale[i].ln();
            }else{l[i*n+j]=v/l[j*n+j];}
        }
        z[i]=(data[i]/scale[i]-(0..i).map(|j|l[i*n+j]*z[j]).sum::<f64>())/l[i*n+i];
    }
    let nll=0.5*(n as f64*(2.*PI).ln()+logdet+z.iter().map(|v|v*v).sum::<f64>());
    if !nll.is_finite(){return Err(Error::NonFinite);}
    Ok(nll)
}

/// Return mean normalized Fourier power (before 1/fs and one-sided
/// factor) followed by row-major relative covariance of averaged powers.
/// Uses exact real Gaussian square covariance 2*Cov(x,y)^2.
pub fn power_moments(g:&Geometry<'_>,covariance:&[f64],limits:Limits)->Result<Vec<f64>,Error>{
    let d=g.dimensions()?;
    let q=d.rows_per_segment;let n=d.rows;let b=g.bins.len();
    let cells=mul(n,n)?;
    let result=add(b,mul(b,b)?)?;
    if covariance.len()!=cells || covariance.iter().any(|x|!x.is_finite()){return Err(Error::Domain);}
    limit(add(result,b)?,add(mul(2,cells)?,mul(b,b)?)?,limits)?;
    let scale=(0..n).map(|i|covariance[i*n+i]).fold(0.,f64::max);
    if scale<=0.{return Err(Error::NonPositive);}
    // The full PSD guarantee comes from stationary_covariance. Reject
    // malformed symmetry and invalid pairwise covariance even at this
    // low-level moment boundary; do not certify arbitrary input PSD.
    for i in 0..n{
        let di=covariance[i*n+i]/scale;
        if di<0.{return Err(Error::NonPositive);}
        for j in 0..i{
            let a=covariance[i*n+j]/scale;
            let b=covariance[j*n+i]/scale;
            let dj=covariance[j*n+j]/scale;
            if (a-b).abs()>1e-12 || a*a>di*dj+1e-12{return Err(Error::Domain);}
        }
    }
    let mut out=zeros(result)?;
    let mut m=zeros(b)?;
    let mut off=0;
    for (k,&bin) in g.bins.iter().enumerate(){
        let width=if endpoint(bin,g.segment_samples){1}else{2};
        for s in 0..g.segment_count{for i in 0..width{
            let i=s*q+off+i;
            m[k]+=covariance[i*n+i]/scale;
        }}
        if m[k]<=0.||!m[k].is_finite(){return Err(Error::NonPositive);}
        out[k]=m[k]/g.segment_count as f64*scale;
        if out[k]<=0. || !out[k].is_finite(){return Err(Error::NonPositive);}
        off+=width;
    }
    let mut a=0;
    for (i,&bi) in g.bins.iter().enumerate(){
        let wi=if endpoint(bi,g.segment_samples){1}else{2};
        let mut b_off=0;
        for (j,&bj) in g.bins.iter().enumerate(){
            let wj=if endpoint(bj,g.segment_samples){1}else{2};
            let mut v=0.;
            for s in 0..g.segment_count{for t in 0..g.segment_count{
                for u in 0..wi{for w in 0..wj{
                    let x=covariance[(s*q+a+u)*n+t*q+b_off+w]/scale;
                    v+=x*x;
                }}
            }}
            out[g.bins.len()+i*b+j]=2.*v/(m[i]*m[j]);
            b_off+=wj;
        }
        a+=wi;
    }
    if out.iter().any(|x|!x.is_finite()){return Err(Error::NonFinite);}
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    fn limits()->Limits{Limits{max_working_bytes:1_000_000,max_terms:1_000_000}}
    #[test]
    fn exact_two_records_ar1_and_white(){
        let g=Geometry{segment_samples:2,overlap_samples:0,segment_count:2,
            window:Window::Boxcar,detrend_mean:false,bins:&[0,1]};
        let cov=stationary_covariance(&g,&[1.,0.5,0.25,0.125],limits()).unwrap();
        // Cov of (x0+x1)/sqrt2 and (x2-x3)/sqrt2: (r2-r3+r1-r2)/2.
        assert!((cov[3]-0.1875).abs()<2e-15);
        assert!((cov[0]-1.5).abs()<2e-15);
        assert!((cov[5]-0.5).abs()<2e-15);
        assert_eq!(cov[3],cov[12]);
        let white=stationary_covariance(&g,&[1.,0.,0.,0.],limits()).unwrap();
        let moments=power_moments(&g,&white,limits()).unwrap();
        assert!((moments[2]-1.).abs()<2e-15); // K=2, real endpoints
        let z=real_coefficients(&g,&[1.,2.,3.,4.],limits()).unwrap();
        let expected=0.5*(4.*(2.*PI).ln()+30.);
        assert!((real_gaussian_nll(&z,&white,limits()).unwrap()-expected).abs()<1e-13);
    }
    #[test]
    fn directed_cross_lags_and_interleaved_coordinates(){
        let g=Geometry{segment_samples:2,overlap_samples:0,segment_count:1,
            window:Window::Boxcar,detrend_mean:false,bins:&[0,1]};
        let lags=[1.,0.,0.,1.,0.,0.6,0.,0.];
        let c=multichannel_covariance(&g,2,&lags,limits()).unwrap();
        assert!((c[3]+0.3).abs()<2e-15);
        assert!((c[6]-0.3).abs()<2e-15);
        assert_eq!(c[3],c[12]);
        let z=multichannel_coefficients(&g,2,&[1.,2.,3.,5.],limits()).unwrap();
        let r=2f64.sqrt();
        for (x,y) in z.iter().zip([4./r,-2./r,7./r,-3./r]){
            assert!((*x-y).abs()<2e-15);
        }
        let bad=[1.,0.,0.,1.,0.,0.9,0.9,0.9];
        assert_eq!(multichannel_covariance(&g,2,&bad,limits()),Err(Error::NonPositive));
        assert_eq!(multichannel_covariance(&g,2,&lags,
            Limits{max_working_bytes:8,max_terms:10000}),Err(Error::Budget));
        assert_eq!(multichannel_covariance(&g,2,&lags,
            Limits{max_working_bytes:10000,max_terms:1}),Err(Error::Work));
    }

    #[test]
    fn diagonally_equilibrated_absolute_density(){
        let c=[1e-44,0.25e-26,0.25e-26,1e-8];
        let z=[0.5e-22,-0.3e-4];
        let quadratic=(0.5f64.powi(2)+0.3f64.powi(2)+2.*0.25*0.5*0.3)/(1.-0.25f64.powi(2));
        let expected=0.5*(2.*(2.*PI).ln()+1e-44f64.ln()+1e-8f64.ln()+
                          (1.-0.25f64.powi(2)).ln()+quadratic);
        assert!((real_gaussian_nll(&z,&c,limits()).unwrap()-expected).abs()<2e-13);
    }
    #[test]
    fn invalid_lags_and_singular_overlapping_operator(){
        let g=Geometry{segment_samples:4,overlap_samples:2,segment_count:2,
            window:Window::Boxcar,detrend_mean:false,bins:&[0,1,2]};
        assert_eq!(stationary_covariance(&g,&[1.,0.9,-0.9,0.,0.,0.],limits()),Err(Error::NonPositive));
        let cov=stationary_covariance(&g,&[1.,0.,0.,0.,0.,0.],limits()).unwrap();
        assert_eq!(real_gaussian_nll(&[0.;8],&cov,limits()),Err(Error::NonPositive));
        assert_eq!(stationary_covariance(&g,&[1.,0.,0.,0.,0.,0.],
            Limits{max_working_bytes:1,max_terms:100000}),Err(Error::Budget));
        assert_eq!(stationary_covariance(&g,&[1.,0.,0.,0.,0.,0.],
            Limits{max_working_bytes:100000,max_terms:1}),Err(Error::Work));
    }
}
