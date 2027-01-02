// SPDX-License-Identifier: GPL-3.0-only
//! Likelihood, gradient and Fisher matrix of 3-channel proper complex spectra.
//!
//! For independent bins k with n_k vectors of mean outer product S_k, model
//! C_k and real parameters with Hermitian derivatives D_jk = dC_k/da_j:
//!
//! ```text
//! nll      = sum_k n_k [ln det(pi C_k) + tr(C_k^-1 S_k)]
//! gradient = sum_k n_k tr(C_k^-1 D_jk C_k^-1 (C_k - S_k))
//! fisher   = sum_k n_k tr(C_k^-1 D_ik C_k^-1 D_jk)
//! ```
//!
//! The caller owns units, independent counts and physical models.
use crate::csd::Complex64;
use crate::likelihood::{count_value,LikelihoodError,Matrix3};
use std::f64::consts::{PI,SQRT_2};
use std::{mem::size_of,thread};

const TOL:f64=1e-12;
/// Partial sums depend on this number only, never on the worker count.
const BLOCKS:usize=64;
const MAX_WORKERS:usize=256;

#[derive(Debug,Clone,PartialEq)]
pub struct ScoreFisher{
    pub nll:f64,
    pub gradient:Vec<f64>,
    /// Row-major symmetric matrix.
    pub fisher:Vec<f64>,
}

/// Bytes of partial sums, whitened matrices and result for one call.
pub fn working_bytes(bins:usize,parameters:usize,workers:usize)->Result<usize,LikelihoodError>{
    let over=LikelihoodError::Overflow;
    let sums=parameters.checked_mul(parameters).and_then(|n|n.checked_add(parameters))
        .and_then(|n|n.checked_add(2)).ok_or(over)?;
    let partial=sums.checked_mul(bins.min(BLOCKS)+1).and_then(|n|n.checked_mul(size_of::<f64>())).ok_or(over)?;
    let white=parameters.checked_mul(size_of::<Packed>()).and_then(|n|n.checked_mul(workers.min(BLOCKS))).ok_or(over)?;
    partial.checked_add(white).ok_or(over)
}

/// Lower Cholesky factor: inverse of the real diagonal, entries 10, 20, 21.
struct Factor{inverse:[f64;3],l10:Complex64,l20:Complex64,l21:Complex64}
/// Hermitian matrix as nine reals whose dot product is tr(A B).
type Packed=[f64;9];

#[inline(always)]
fn c(real:f64,imag:f64)->Complex64{Complex64{real,imag}}
#[inline(always)]
/// a - b q
fn less(a:Complex64,b:Complex64,q:Complex64)->Complex64{
    c(a.real-(b.real*q.real-b.imag*q.imag),a.imag-(b.real*q.imag+b.imag*q.real))
}
#[inline(always)]
fn conj(a:Complex64)->Complex64{c(a.real,-a.imag)}
#[inline(always)]
fn times(a:Complex64,x:f64)->Complex64{c(a.real*x,a.imag*x)}
#[inline(always)]
fn norm2(a:Complex64)->f64{a.real*a.real+a.imag*a.imag}

#[inline]
/// Check finite Hermitian input relative to its largest entry, then average
/// both triangles and multiply by unit, a power of two.
fn hermitian(a:&Matrix3,unit:f64)->Result<Matrix3,LikelihoodError>{
    let (mut max,mut apart,mut finite)=(0_f64,0_f64,true);
    let mut out=[[Complex64::default();3];3];
    for i in 0..3{
        for j in 0..=i{
            let (x,y)=(times(a[i][j],unit),times(conj(a[j][i]),unit));
            let (p,q)=(c(x.real-y.real,x.imag-y.imag),c(0.5*(x.real+y.real),0.5*(x.imag+y.imag)));
            // f64::max ignores NaN, hence the separate test.
            finite&=q.real.is_finite()&&q.imag.is_finite()&&p.real.is_finite()&&p.imag.is_finite();
            max=max.max(q.real.abs()).max(q.imag.abs());
            apart=apart.max(p.real.abs()).max(p.imag.abs());
            out[i][j]=q;
            out[j][i]=conj(q);
        }
    }
    if !finite{return Err(LikelihoodError::NonFinite);}
    if apart>TOL*max{return Err(LikelihoodError::Hermitian);}
    Ok(out)
}

/// Principal minors of a Hermitian matrix, relative to its largest variance.
fn positive_semidefinite(a:&Matrix3)->Result<(),LikelihoodError>{
    let d=[a[0][0].real,a[1][1].real,a[2][2].real];
    let max=d[0].max(d[1]).max(d[2]);
    let (x,y,z)=(a[1][0],a[2][0],a[2][1]);
    let (p,q,r)=(norm2(x),norm2(y),norm2(z));
    let edge=-TOL*max;
    let cycle=less(c(0.,0.),z,x);  // -a21 a10
    let det=d[0]*d[1]*d[2]-2.*(cycle.real*y.real+cycle.imag*y.imag)-d[0]*r-d[1]*q-d[2]*p;
    if d[0]<edge||d[1]<edge||d[2]<edge||d[0]*d[1]-p<edge*max||d[0]*d[2]-q<edge*max
        ||d[1]*d[2]-r<edge*max||det<edge*max*max{return Err(LikelihoodError::NotPsd);}
    Ok(())
}

/// Inverse of the power of two just below x, for normal positive x.
fn unit_of(x:f64)->Result<f64,LikelihoodError>{
    if !x.is_finite(){return Err(LikelihoodError::NonFinite);}
    if x<=0.{return Err(LikelihoodError::NotPd);}
    // Keep the exponent bits only; subnormal or huge values have no safe inverse.
    let power=f64::from_bits(x.to_bits()&0x7FF0_0000_0000_0000);
    let unit=1./power;
    if power==0.||!unit.is_normal(){return Err(LikelihoodError::Overflow);}
    Ok(unit)
}

fn root(x:f64)->Result<f64,LikelihoodError>{
    if x>0.&&x.is_finite(){Ok(x.sqrt())}else{Err(LikelihoodError::NotPd)}
}

fn factor(a:&Matrix3)->Result<Factor,LikelihoodError>{
    let d0=1./root(a[0][0].real)?;
    let (l10,l20)=(times(a[1][0],d0),times(a[2][0],d0));
    let d1=1./root(a[1][1].real-norm2(l10))?;
    let l21=times(less(a[2][1],l20,conj(l10)),d1);
    let d2=1./root(a[2][2].real-norm2(l20)-norm2(l21))?;
    Ok(Factor{inverse:[d0,d1,d2],l10,l20,l21})
}

impl Factor{
    /// L^-1 A L^-H for Hermitian A.
    #[inline]
    fn whiten(&self,a:&Matrix3)->Packed{
        let (d,l10,l20,l21)=(&self.inverse,self.l10,self.l20,self.l21);
        // Columns of B = L^-1 A.
        let b:[[Complex64;3];3]=std::array::from_fn(|j|{
            let x0=times(a[0][j],d[0]);
            let x1=times(less(a[1][j],l10,x0),d[1]);
            [x0,x1,times(less(less(a[2][j],l20,x0),l21,x1),d[2])]
        });
        // Lower triangle of W = L^-1 B^H, row by row of B.
        let (b0,b1,b2)=([conj(b[0][0]),conj(b[1][0]),conj(b[2][0])],
                        [conj(b[0][1]),conj(b[1][1]),conj(b[2][1])],
                        [conj(b[0][2]),conj(b[1][2]),conj(b[2][2])]);
        let w00=times(b0[0],d[0]);
        let w10=times(less(b0[1],l10,w00),d[1]);
        let w20=times(less(less(b0[2],l20,w00),l21,w10),d[2]);
        let w01=times(b1[0],d[0]);
        let w11=times(less(b1[1],l10,w01),d[1]);
        let w21=times(less(less(b1[2],l20,w01),l21,w11),d[2]);
        let w02=times(b2[0],d[0]);
        let w12=times(less(b2[1],l10,w02),d[1]);
        let w22=times(less(less(b2[2],l20,w02),l21,w12),d[2]);
        [w00.real,w11.real,w22.real,SQRT_2*w10.real,SQRT_2*w10.imag,
         SQRT_2*w20.real,SQRT_2*w20.imag,SQRT_2*w21.real,SQRT_2*w21.imag]
    }
}

#[inline(always)]
fn dot(a:&Packed,b:&Packed)->f64{
    let mut sum=0.;
    for i in 0..9{sum+=a[i]*b[i];}
    sum
}

/// Compensated sum: (value, correction) at the first two places of a block.
fn accumulate(sum:&mut [f64],value:f64){
    let y=value-sum[1];
    let next=sum[0]+y;
    sum[1]=(next-sum[0])-y;
    sum[0]=next;
}

/// Add one bin to [nll, correction, gradient.., lower triangle of fisher..].
fn add_bin(out:&mut [f64],white:&mut [Packed],observed:&Matrix3,model:&Matrix3,
           derivative:impl Fn(usize)->Matrix3,count:f64)->Result<(),LikelihoodError>{
    // Strain spectra may be near 1e-45: work near one, without rounding.
    if !model.iter().enumerate().all(|(i,row)|row[i].real.is_finite()){return Err(LikelihoodError::NonFinite);}
    let unit=unit_of((0..3).map(|i|model[i][i].real).fold(0.,f64::max))?;
    let l=factor(&hermitian(model,unit)?)?;
    let observed=hermitian(observed,unit)?;
    positive_semidefinite(&observed)?;
    let s=l.whiten(&observed);
    let d=l.inverse;
    accumulate(out,count*(3.*(PI.ln()-unit.ln())-2.*(d[0]*d[1]*d[2]).ln()+s[0]+s[1]+s[2]));
    let n=white.len();
    for a in 0..n{
        white[a]=l.whiten(&hermitian(&derivative(a),unit)?);
        let w=&white[a];
        out[2+a]+=count*(w[0]+w[1]+w[2]-dot(w,&s));
        for (b,other) in white[..=a].iter().enumerate(){out[2+n+a*n+b]+=count*dot(w,other);}
    }
    Ok(())
}

/// Generic over the storage: each closure returns one matrix on demand.
/// `derivative(j, k)` is the derivative for parameter j in bin k.
pub fn score_fisher_with(bins:usize,parameters:usize,workers:usize,
    observed:impl Fn(usize)->Matrix3+Sync,model:impl Fn(usize)->Matrix3+Sync,
    derivative:impl Fn(usize,usize)->Matrix3+Sync,count:impl Fn(usize)->u64+Sync)
    ->Result<ScoreFisher,LikelihoodError>{
    if bins==0||parameters==0||workers==0||workers>MAX_WORKERS{return Err(LikelihoodError::Shape);}
    working_bytes(bins,parameters,workers)?;
    let size=2+parameters+parameters*parameters;
    let blocks=bins.min(BLOCKS);
    let mut partial=Vec::new();
    partial.try_reserve_exact(size*blocks).map_err(|_|LikelihoodError::Budget)?;
    partial.resize(size*blocks,0.);
    // Split without overflow: the first `rest` blocks hold one more bin.
    let (length,rest)=(bins/blocks,bins%blocks);
    let start=|b:usize|b*length+b.min(rest);
    let run=|first:usize,part:&mut [f64]|->Result<(),LikelihoodError>{
        let mut white=Vec::new();
        white.try_reserve_exact(parameters).map_err(|_|LikelihoodError::Budget)?;
        white.resize(parameters,[0.;9]);
        for (i,out) in part.chunks_mut(size).enumerate(){
            for k in start(first+i)..start(first+i+1){
                add_bin(out,&mut white,&observed(k),&model(k),|j|derivative(j,k),count_value(count(k))?)?;
            }
        }
        Ok(())
    };
    let share=blocks.div_ceil(workers.min(blocks));
    if share==blocks{
        run(0,&mut partial)?;
    }else{
        thread::scope(|scope|{
            let mut jobs=Vec::new();
            for (i,part) in partial.chunks_mut(share*size).enumerate(){
                let run=&run;
                jobs.push(thread::Builder::new().spawn_scoped(scope,move ||run(i*share,part))
                    .map_err(|_|LikelihoodError::Worker)?);
            }
            // The first failing bin is reported, whatever the worker count.
            for job in jobs{job.join().map_err(|_|LikelihoodError::Worker)??;}
            Ok(())
        })?;
    }
    let mut total=[0.;2];
    let mut gradient=vec![0.;parameters];
    let mut fisher=vec![0.;parameters*parameters];
    for part in partial.chunks(size){
        accumulate(&mut total,part[0]);
        accumulate(&mut total,-part[1]);
        for (x,y) in gradient.iter_mut().zip(&part[2..]){*x+=y;}
        for (x,y) in fisher.iter_mut().zip(&part[2+parameters..]){*x+=y;}
    }
    for a in 0..parameters{for b in 0..a{fisher[b*parameters+a]=fisher[a*parameters+b];}}
    if !total[0].is_finite()||!gradient.iter().chain(&fisher).all(|x|x.is_finite()){
        return Err(LikelihoodError::NonFinite);
    }
    Ok(ScoreFisher{nll:total[0],gradient,fisher})
}

/// Derivatives are stored parameter by parameter, bins contiguous.
pub fn score_fisher(observed:&[Matrix3],model:&[Matrix3],derivatives:&[Matrix3],counts:&[u64],
                    workers:usize)->Result<ScoreFisher,LikelihoodError>{
    let bins=observed.len();
    if bins==0||model.len()!=bins||counts.len()!=bins||derivatives.is_empty()||derivatives.len()%bins!=0{
        return Err(LikelihoodError::Shape);
    }
    score_fisher_with(bins,derivatives.len()/bins,workers,|k|observed[k],|k|model[k],
                      |j,k|derivatives[j*bins+k],|k|counts[k])
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::likelihood::averaged_nll;

    /// Reproducible values in (-1, 1), no statistical claim.
    struct Values(u64);
    impl Values{
        fn next(&mut self)->f64{
            self.0^=self.0<<13; self.0^=self.0>>7; self.0^=self.0<<17;
            (self.0>>11) as f64/(1_u64<<52) as f64-1.
        }
        fn hermitian(&mut self)->Matrix3{
            let mut a=[[Complex64::default();3];3];
            for i in 0..3{
                a[i][i]=c(self.next(),0.);
                for j in 0..i{a[i][j]=c(self.next(),self.next());a[j][i]=conj(a[i][j]);}
            }
            a
        }
        /// Sum of outer products of `rank` vectors, plus `floor` on the diagonal.
        fn positive(&mut self,rank:usize,floor:f64)->Matrix3{
            let mut a=[[Complex64::default();3];3];
            for _ in 0..rank{
                let z:[Complex64;3]=std::array::from_fn(|_|c(self.next(),self.next()));
                for i in 0..3{for j in 0..3{a[i][j]=less(a[i][j],c(-z[i].real,-z[i].imag),conj(z[j]));}}
            }
            for (i,row) in a.iter_mut().enumerate(){row[i]=c(row[i].real+floor,0.);}
            a
        }
    }
    fn scaled(a:&Matrix3,x:f64)->Matrix3{a.map(|row|row.map(|z|times(z,x)))}
    fn sum(a:&Matrix3,b:&Matrix3)->Matrix3{
        std::array::from_fn(|i|std::array::from_fn(|j|c(a[i][j].real+b[i][j].real,a[i][j].imag+b[i][j].imag)))
    }

    struct Case{observed:Vec<Matrix3>,model:Vec<Matrix3>,derivatives:Vec<Matrix3>,counts:Vec<u64>}
    fn case(bins:usize,parameters:usize)->Case{
        let mut v=Values(0x9E37_79B9_7F4A_7C15);
        Case{observed:(0..bins).map(|k|v.positive(1+k%4,0.)).collect(),
             model:(0..bins).map(|_|v.positive(3,1.)).collect(),
             derivatives:(0..bins*parameters).map(|_|v.hermitian()).collect(),
             counts:(0..bins).map(|k|1+k as u64%7).collect()}
    }
    impl Case{
        fn run(&self,workers:usize)->Result<ScoreFisher,LikelihoodError>{
            score_fisher(&self.observed,&self.model,&self.derivatives,&self.counts,workers)
        }
        /// Likelihood from the existing kernel, parameter j moved by h.
        fn nll(&self,j:usize,h:f64)->f64{
            let bins=self.model.len();
            (0..bins).map(|k|averaged_nll(&self.observed[k],
                &sum(&self.model[k],&scaled(&self.derivatives[j*bins+k],h)),self.counts[k]).unwrap()).sum()
        }
    }

    #[test]
    fn matches_existing_likelihood_and_its_differences(){
        let case=case(11,3);
        let got=case.run(1).unwrap();
        assert!((got.nll/case.nll(0,0.)-1.).abs()<1e-14);
        let h=1e-5;
        for j in 0..3{
            let slope=(case.nll(j,h)-case.nll(j,-h))/(2.*h);
            assert!((got.gradient[j]-slope).abs()<1e-7*got.fisher[4*j].sqrt().max(1.),"{j}");
        }
        // With S = C the curvature is the Fisher matrix and the gradient vanishes.
        let mut exact=case;
        exact.observed=exact.model.clone();
        let got=exact.run(1).unwrap();
        let h=1e-3;
        for j in 0..3{
            assert!(got.gradient[j].abs()<1e-13*got.fisher[4*j].max(1.));
            let curvature=(exact.nll(j,h)-2.*exact.nll(j,0.)+exact.nll(j,-h))/(h*h);
            assert!((curvature/got.fisher[4*j]-1.).abs()<1e-4);
        }
    }

    #[test]
    fn closed_form_diagonal(){
        // C = diag(a), D_j = e_j: gradient n (1/a - s/a^2), fisher n/a^2.
        let (a,s)=([2.,5.,0.5],[3.,4.,1.]);
        let diagonal=|v:[f64;3]|{let mut m=[[Complex64::default();3];3];for i in 0..3{m[i][i].real=v[i];}m};
        let unit:Vec<Matrix3>=(0..3).map(|j|diagonal(std::array::from_fn(|i|f64::from(u8::from(i==j))))).collect();
        let got=score_fisher(&[diagonal(s)],&[diagonal(a)],&unit,&[6],1).unwrap();
        for i in 0..3{
            assert!((got.gradient[i]-6.*(1./a[i]-s[i]/(a[i]*a[i]))).abs()<1e-13);
            for j in 0..3{
                let expected=if i==j{6./(a[i]*a[i])}else{0.};
                assert!((got.fisher[3*i+j]-expected).abs()<1e-13);
            }
        }
    }

    #[test]
    fn workers_do_not_change_bits(){
        for bins in [1,5,64,65,200]{
            let case=case(bins,4);
            let serial=case.run(1).unwrap();
            for workers in [2,3,7,64,256]{
                let parallel=case.run(workers).unwrap();
                assert_eq!(serial.nll.to_bits(),parallel.nll.to_bits());
                assert_eq!(serial,parallel);
            }
            for a in 0..4{for b in 0..4{assert_eq!(serial.fisher[4*a+b],serial.fisher[4*b+a]);}}
        }
    }

    #[test]
    fn strain_units(){
        let case=case(9,2);
        let unit=1e-45;
        let small=Case{observed:case.observed.iter().map(|a|scaled(a,unit)).collect(),
            model:case.model.iter().map(|a|scaled(a,unit)).collect(),
            derivatives:case.derivatives.iter().map(|a|scaled(a,unit)).collect(),counts:case.counts.clone()};
        let (a,b)=(case.run(1).unwrap(),small.run(2).unwrap());
        let n:u64=case.counts.iter().sum();
        assert!((b.nll-a.nll-3.*n as f64*unit.ln()).abs()<1e-12*b.nll.abs());
        for (x,y) in a.gradient.iter().chain(&a.fisher).zip(b.gradient.iter().chain(&b.fisher)){
            assert!((x-y).abs()<1e-12*a.fisher[0].max(a.fisher[3]));
        }
    }

    #[test]
    fn same_observed_spectra_accepted_as_by_the_likelihood(){
        let mut v=Values(11);
        let mut identity=[[Complex64::default();3];3];
        for (i,row) in identity.iter_mut().enumerate(){row[i].real=1.;}
        let mut accepted=0;
        for k in 0..3000{
            let s=sum(&v.hermitian(),&scaled(&identity,0.6*f64::from(k%5)));
            let expected=averaged_nll(&s,&identity,1).map(|_|());
            assert_eq!(score_fisher(&[s],&[identity],&[identity],&[1],1).map(|_|()),expected);
            accepted+=usize::from(expected.is_ok());
        }
        assert!((500..2500).contains(&accepted),"{accepted}");
    }

    #[test]
    fn invalid_input(){
        use LikelihoodError::*;
        let good=case(3,2);
        let refused=|change:&dyn Fn(&mut Case)|{
            let mut bad=case(3,2);
            change(&mut bad);
            bad.run(1).unwrap_err()
        };
        assert_eq!(refused(&|x|{x.model.pop();}),Shape);
        assert_eq!(refused(&|x|{x.derivatives.pop();}),Shape);
        assert_eq!(refused(&|x|x.derivatives.clear()),Shape);
        assert_eq!(refused(&|x|x.counts[1]=0),InvalidCount);
        assert_eq!(refused(&|x|x.model[2]=scaled(&x.model[2],-1.)),NotPd);
        assert_eq!(refused(&|x|x.model[2]=x.observed[0]),NotPd);
        assert_eq!(refused(&|x|x.observed[2]=scaled(&x.model[2],-1.)),NotPsd);
        assert_eq!(refused(&|x|x.model[0][0][1].imag+=1e-3),Hermitian);
        assert_eq!(refused(&|x|x.derivatives[4][2][2].imag=1e-3),Hermitian);
        assert_eq!(refused(&|x|x.derivatives[5][0][1].real=f64::NAN),NonFinite);
        // Entries without a representable inverse scale are refused, not rounded.
        assert_eq!(refused(&|x|x.model[1]=scaled(&x.model[1],1e-310)),Overflow);
        assert_eq!(good.run(0),Err(Shape));
        assert_eq!(good.run(257),Err(Shape));
        // The first bad bin decides the error, also in parallel.
        let mut two=case(100,2);
        two.model[10]=scaled(&two.model[10],-1.);
        two.counts[90]=0;
        for workers in [1,4]{assert_eq!(two.run(workers),Err(NotPd));}
    }
}
