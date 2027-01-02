// SPDX-License-Identifier: GPL-3.0-only
//! Time of one likelihood, gradient and Fisher evaluation on synthetic bins.
//!
//! cargo run --release --example score_fisher_bench -- BINS PARAMETERS WORKERS
use gw_rust::{csd::Complex64,likelihood::Matrix3,score_fisher::score_fisher};
use std::time::Instant;

fn main(){
    let arguments:Vec<usize>=std::env::args().skip(1).map(|x|x.parse().expect("integer")).collect();
    let [bins,parameters,workers]=arguments[..] else{panic!("BINS PARAMETERS WORKERS required")};
    let matrix=|seed:usize,floor:f64|->Matrix3{
        let x=|k:usize|((seed*31+k*17)%97) as f64/97.-0.5;
        std::array::from_fn(|i|std::array::from_fn(|j|{
            let (a,b)=(i.max(j),i.min(j));
            let sign=if i>j{1.}else if i<j{-1.}else{0.};
            Complex64{real:x(3*a+b)+if i==j{floor}else{0.},imag:sign*x(20+3*a+b)}
        }))
    };
    let observed:Vec<_>=(0..bins).map(|k|matrix(k,4.)).collect();
    let model:Vec<_>=(0..bins).map(|k|matrix(k+7,4.)).collect();
    let derivatives:Vec<_>=(0..bins*parameters).map(|k|matrix(k+13,0.)).collect();
    let counts=vec![100;bins];
    let mut best=f64::INFINITY;
    let mut result=None;
    for _ in 0..200{
        let start=Instant::now();
        result=Some(score_fisher(&observed,&model,&derivatives,&counts,workers).expect("valid input"));
        best=best.min(start.elapsed().as_secs_f64());
    }
    println!("bins={bins} parameters={parameters} workers={workers} best_ms={:.3} nll={:016x}",
             best*1e3,result.expect("at least one run").nll.to_bits());
}
