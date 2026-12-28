// SPDX-License-Identifier: GPL-3.0-only
use gw_rust::buffer::{ArrayLayout, ByteOrder, ByteView, DType};
use gw_rust::csd::CsdReducer;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn main() {
    let workers: usize = std::env::args().nth(1).expect("worker count").parse().unwrap();
    let (segments,bins,channels,batch_size) = (128usize,512usize,6usize,8usize);
    let cancel = AtomicBool::new(false);
    let mut reducer = CsdReducer::new(segments,bins,channels,workers,32*1024*1024).unwrap();
    let working = reducer.working_bytes();
    let input_bytes = batch_size*bins*channels*16;
    let start = Instant::now();
    for batch in 0..segments/batch_size {
        let mut data = Vec::with_capacity(input_bytes);
        for k in 0..batch_size*bins*channels {
            let q = (batch*batch_size*bins*channels+k) as f64;
            data.extend_from_slice(&(q*0.001).sin().to_le_bytes());
            data.extend_from_slice(&(q*0.0017).cos().to_le_bytes());
        }
        let layout = ArrayLayout::new(&[batch_size,bins,channels],
            &[(bins*channels*16) as isize,(channels*16) as isize,16],
            DType::Complex128,ByteOrder::LittleEndian,input_bytes).unwrap();
        let view = ByteView::new(&data,layout,input_bytes).unwrap();
        reducer.add_batch(&view,&cancel).unwrap();
    }
    let output = reducer.finish().unwrap();
    let hash = output.iter().fold(0u64,|h,x| {
        h.rotate_left(7)^x.real.to_bits()^x.imag.to_bits()
    });
    println!("workers={workers} segments={segments} bins={bins} channels={channels} batch={batch_size} input_batch_bytes={input_bytes} planned_working_bytes={working} elapsed_s={:.6} checksum={hash:016x}", start.elapsed().as_secs_f64());
}
