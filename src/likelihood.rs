// SPDX-License-Identifier: GPL-3.0-only
//! Detector-independent 3-channel proper complex Gaussian sufficient statistics.
//! The caller owns units, independent-bin/segment provenance and physical models.
use crate::csd::Complex64 as C;
use std::{fmt,thread};
use std::mem::size_of;

pub type Matrix3=[[C;3];3];
const TOL:f64=1e-12;

#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub enum LikelihoodError { Shape, InvalidCount, NonFinite, Hermitian, NotPsd, NotPd, Accuracy, Budget, Overflow, Worker }
impl fmt::Display for LikelihoodError{
    fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{write!(f,"complex Gaussian likelihood: {self:?}")}
}
impl std::error::Error for LikelihoodError{}
fn c(re:f64,im:f64)->C{C{real:re,imag:im}}
fn add(a:C,b:C)->C{c(a.real+b.real,a.imag+b.imag)}
fn sub(a:C,b:C)->C{c(a.real-b.real,a.imag-b.imag)}
fn conj(a:C)->C{c(a.real,-a.imag)}
fn mul(a:C,b:C)->C{c(a.real*b.real-a.imag*b.imag,a.real*b.imag+a.imag*b.real)}
fn scale(a:C,s:f64)->C{c(a.real*s,a.imag*s)}
fn div(a:C,s:f64)->C{c(a.real/s,a.imag/s)}
fn magnitude(a:C)->f64{a.real.hypot(a.imag)}
fn norm2(a:C)->f64{a.real*a.real+a.imag*a.imag}
fn finite(a:C)->bool{a.real.is_finite()&&a.imag.is_finite()}
fn matrix_finite(a:&Matrix3)->bool{a.iter().flatten().all(|&x|finite(x))}
pub(crate) fn count_value(count:u64)->Result<f64,LikelihoodError>{
    if count==0 || count>(1_u64<<53){return Err(LikelihoodError::InvalidCount);}
    Ok(count as f64)
}

/// All principal minors characterize a Hermitian 3x3 PSD. Normalize before
/// the tests: strain PSDs may be ~1e-45 and rank-deficient observations valid.
fn validate_psd(s:&Matrix3)->Result<(),LikelihoodError>{
    if !matrix_finite(s){return Err(LikelihoodError::NonFinite);}
    let max=s.iter().flatten().map(|&x|magnitude(x)).fold(0.,f64::max);
    if !max.is_finite(){return Err(LikelihoodError::NonFinite);}
    if max==0.{return Ok(());}
    let a=s.map(|row|row.map(|x|div(x,max)));
    for i in 0..3{
        for j in 0..3{
            if magnitude(sub(a[i][j],conj(a[j][i])))>TOL{return Err(LikelihoodError::Hermitian);}
        }
    }
    let d=[a[0][0].real,a[1][1].real,a[2][2].real];
    if d.iter().any(|&v|v< -TOL){return Err(LikelihoodError::NotPsd);}
    for (i,j) in [(0,1),(0,2),(1,2)]{
        if d[i]*d[j]-norm2(a[i][j])< -TOL{return Err(LikelihoodError::NotPsd);}
    }
    let det=d[0]*d[1]*d[2]+2.*mul(mul(a[0][1],a[1][2]),a[2][0]).real
        -d[0]*norm2(a[1][2])-d[1]*norm2(a[0][2])-d[2]*norm2(a[0][1]);
    if det< -TOL{return Err(LikelihoodError::NotPsd);}
    Ok(())
}

fn factor(model:&Matrix3)->Result<(Matrix3,f64,f64),LikelihoodError>{
    if !matrix_finite(model){return Err(LikelihoodError::NonFinite);}
    let mut max=0_f64;
    for (i,row) in model.iter().enumerate(){
        let d=row[i];
        if d.real<=0. {return Err(LikelihoodError::NotPd);}
        if d.imag.abs()>TOL*d.real{return Err(LikelihoodError::Hermitian);}
        max=max.max(d.real);
    }
    let mut a=model.map(|row|row.map(|x|div(x,max)));
    for i in 0..3{
        a[i][i].imag=0.;
        for j in 0..i{
            let l=a[i][j]; let r=conj(a[j][i]);
            if !finite(l)||!finite(r){return Err(LikelihoodError::NonFinite);}
            if magnitude(sub(l,r))>TOL*magnitude(l).max(magnitude(r)){
                return Err(LikelihoodError::Hermitian);
            }
            if magnitude(l)>1.+TOL{return Err(LikelihoodError::NotPd);}
            a[i][j]=scale(add(l,r),0.5);
        }
    }
    let mut lower=[[C::default();3];3];
    for i in 0..3{
        for j in 0..=i{
            let mut value=a[i][j];
            for k in 0..j{value=sub(value,mul(lower[i][k],conj(lower[j][k])));}
            if i==j{
                if !value.real.is_finite() || value.real<=0.{return Err(LikelihoodError::NotPd);}
                lower[i][i]=c(value.real.sqrt(),0.);
            }else{
                lower[i][j]=div(value,lower[j][j].real);
                if !finite(lower[i][j]){return Err(LikelihoodError::NonFinite);}
            }
        }
    }
    let normalization=3.*(std::f64::consts::PI.ln()+max.ln())
        +2.*(lower[0][0].real.ln()+lower[1][1].real.ln()+lower[2][2].real.ln());
    if !normalization.is_finite(){return Err(LikelihoodError::NonFinite);}
    Ok((lower,max,normalization))
}

fn nll_validated(observed:&Matrix3,model:&Matrix3,count:f64)->Result<f64,LikelihoodError>{
    let (l,scale,normalization)=factor(model)?;
    // Three triangular solves of L^-1; do not form the inverse covariance.
    let mut inverse=[[C::default();3];3];
    for i in 0..3{
        for j in 0..=i{
            let mut x=c(if i==j{1.}else{0.},0.);
            for k in 0..i{x=sub(x,mul(l[i][k],inverse[k][j]));}
            inverse[i][j]=div(x,l[i][i].real);
        }
    }
    let s=observed.map(|row|row.map(|z|div(z,scale)));
    let mut quadratic=C::default();
    for (i,row) in inverse.iter().enumerate(){
        for j in 0..=i{
            for k in 0..=i{
                quadratic=add(quadratic,mul(mul(row[j],s[j][k]),conj(row[k])));
            }
        }
    }
    if !finite(quadratic) || quadratic.imag.abs()>1e-10*quadratic.real.abs().max(1.){
        return Err(LikelihoodError::Accuracy);
    }
    let result=count*(normalization+quadratic.real);
    if !result.is_finite(){return Err(LikelihoodError::NonFinite);}
    Ok(result)
}

/// K [log det(pi C) + tr(C^-1 S)], where S is a mean outer product of
/// independent proper complex vectors in the same units as C.
/// No normalization as a probability density over sample covariances.
pub fn averaged_nll(observed:&Matrix3,model:&Matrix3,count:u64)->Result<f64,LikelihoodError>{
    validate_psd(observed)?;
    nll_validated(observed,model,count_value(count)?)
}

pub struct Grid<'a>{
    pub observed:&'a [Matrix3],
    pub base:&'a [Matrix3],
    pub component_a:&'a [Matrix3],
    pub component_b:&'a [Matrix3],
    pub amplitudes_a:&'a [f64],
    pub amplitudes_b:&'a [f64],
    pub independent_count:u64,
    pub workers:usize,
    /// Numeric output bytes only; input slices/caller copies and thread stacks are separate.
    pub max_output_bytes:usize,
}

/// Scan C(f) = base(f)+a*component_a(f)+b*component_b(f), row-major in
/// (a,b). No grid-sized covariance tensor, no inverse covariance matrices,
/// fixed bin summation order. A non-positive-definite candidate is an error,
/// not an implicit regularization or an unflagged missing point.
pub fn affine_grid_nll(grid:Grid<'_>)->Result<Vec<f64>,LikelihoodError>{
    let n=grid.observed.len();
    let m=grid.amplitudes_b.len();
    if n==0 || grid.base.len()!=n || grid.component_a.len()!=n || grid.component_b.len()!=n
        || m==0 || grid.amplitudes_a.is_empty() || grid.workers==0 || grid.workers>256{
        return Err(LikelihoodError::Shape);
    }
    if !grid.amplitudes_a.iter().chain(grid.amplitudes_b).all(|x|x.is_finite()){
        return Err(LikelihoodError::NonFinite);
    }
    let count=count_value(grid.independent_count)?;
    let len=grid.amplitudes_a.len().checked_mul(m).ok_or(LikelihoodError::Overflow)?;
    let bytes=len.checked_mul(size_of::<f64>()).ok_or(LikelihoodError::Overflow)?;
    if bytes>grid.max_output_bytes{return Err(LikelihoodError::Budget);}
    for s in grid.observed{validate_psd(s)?;}
    let mut out=Vec::new();
    out.try_reserve_exact(len).map_err(|_|LikelihoodError::Budget)?;
    out.resize(len,0.);
    let cell=|index:usize|->Result<f64,LikelihoodError>{
        let a=grid.amplitudes_a[index/m];
        let b=grid.amplitudes_b[index%m];
        let (mut sum,mut corr)=(0.,0.);
        for f in 0..n{
            let model=std::array::from_fn(|i|std::array::from_fn(|j|
                add(add(grid.base[f][i][j],scale(grid.component_a[f][i][j],a)),
                    scale(grid.component_b[f][i][j],b))));
            let value=nll_validated(&grid.observed[f],&model,count)?;
            let y=value-corr;
            let next=sum+y;
            corr=(next-sum)-y;
            sum=next;
        }
        if !sum.is_finite(){return Err(LikelihoodError::NonFinite);}
        Ok(sum)
    };
    let chunk=len.div_ceil(grid.workers.min(len));
    thread::scope(|scope|{
        let mut jobs=Vec::new();
        for (i,values) in out.chunks_mut(chunk).enumerate(){
            let cell=&cell;
            jobs.push(thread::Builder::new().spawn_scoped(scope,move ||{
                for (j,value) in values.iter_mut().enumerate(){*value=cell(i*chunk+j)?;}
                Ok::<(),LikelihoodError>(())
            }).map_err(|_|LikelihoodError::Worker)?);
        }
        for job in jobs{job.join().map_err(|_|LikelihoodError::Worker)??;}
        Ok::<(),LikelihoodError>(())
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests{
    use super::*;
    fn diagonal(a:f64,b:f64,d:f64)->Matrix3{
        [[c(a,0.),c(0.,0.),c(0.,0.)],[c(0.,0.),c(b,0.),c(0.,0.)],[c(0.,0.),c(0.,0.),c(d,0.)]]
    }
    #[test]
    fn independent_complex_oracle_and_scaling(){
        // Off-diagonal 2x2 block has explicit inverse and determinant.
        let z=[c(1.,2.),c(3.,-1.),c(0.,2.)];
        let mut model=diagonal(4.,5.,3.);
        model[0][1]=c(1.,2.);model[1][0]=conj(model[0][1]);
        let observed=std::array::from_fn(|i|std::array::from_fn(|j|mul(z[i],conj(z[j]))));
        let determinant=4.*5.-5.;
        let expected=(determinant*3.*std::f64::consts::PI.powi(3)).ln()
            +(5.*norm2(z[0])+4.*norm2(z[1])-2.*mul(mul(conj(z[0]),model[0][1]),z[1]).real)/determinant
            +norm2(z[2])/3.;
        let result=averaged_nll(&observed,&model,1).unwrap();
        assert!((result-expected).abs()<2e-14);
        let physical=|a:Matrix3|a.map(|row|row.map(|z|scale(z,1e-45)));
        let small=averaged_nll(&physical(observed),&physical(model),1).unwrap();
        assert!((small-result-3.*1e-45_f64.ln()).abs()<2e-12);
    }
    #[test]
    fn invalid_contracts_and_parallel_scan(){
        let s=diagonal(4.,5.,6.);
        let invalid=diagonal(4.,-5.,6.);
        assert_eq!(averaged_nll(&invalid,&s,1),Err(LikelihoodError::NotPsd));
        assert_eq!(averaged_nll(&s,&invalid,1),Err(LikelihoodError::NotPd));
        assert_eq!(averaged_nll(&s,&s,0),Err(LikelihoodError::InvalidCount));
        let base=diagonal(1.,1.,1.);
        let a=diagonal(1.,0.,0.);
        let b=diagonal(0.,1.,0.);
        let obs=[diagonal(2.,3.,1.);7];
        let bases=[base;7];let aa=[a;7];let bb=[b;7];
        let scan=|workers,budget|affine_grid_nll(Grid{observed:&obs,base:&bases,
            component_a:&aa,component_b:&bb,amplitudes_a:&[0.,1.,2.,3.],
            amplitudes_b:&[0.,1.,2.,3.],independent_count:8,workers,max_output_bytes:budget});
        let serial=scan(1,128).unwrap();
        let parallel=scan(4,128).unwrap();
        assert_eq!(serial.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),
                   parallel.iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        let index=serial.iter().enumerate().min_by(|(_,x),(_,y)|x.total_cmp(y)).unwrap().0;
        assert_eq!(index,6);
        assert_eq!(scan(4,127),Err(LikelihoodError::Budget));
    }
}
