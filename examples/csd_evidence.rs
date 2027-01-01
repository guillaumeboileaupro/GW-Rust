// SPDX-License-Identifier: GPL-3.0-only
//! Reduce a little-endian complex128 file (segment, frequency, channel) in
//! bounded batches, write the CSD bytes and print timing and memory as JSON.
//!
//!   csd_evidence INPUT OUTPUT SEGMENTS BINS CHANNELS WORKERS BATCH
use gw_rust::buffer::{ArrayLayout, ByteOrder, ByteView, DType};
use gw_rust::csd::CsdReducer;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

const WORKING_BUDGET: usize = 64 * 1024 * 1024;

/// Peak resident set of this process in bytes (Linux).
fn peak_resident_bytes() -> Result<u64, Box<dyn Error>> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:")).ok_or("VmHWM is missing")?;
    Ok(line.split_whitespace().nth(1).ok_or("VmHWM is invalid")?.parse::<u64>()? * 1024)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 7 {
        return Err("expected INPUT OUTPUT SEGMENTS BINS CHANNELS WORKERS BATCH".into());
    }
    let sizes = args[2..].iter().map(|x| x.parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
    let (segments, bins, channels, workers, batch) =
        (sizes[0], sizes[1], sizes[2], sizes[3], sizes[4]);
    if batch == 0 {
        return Err("batch must be positive".into());
    }
    let cancel = AtomicBool::new(false);
    let mut reducer = CsdReducer::new(segments, bins, channels, workers, WORKING_BUDGET)?;
    let working = reducer.working_bytes();
    let row = channels * 16;
    let segment_bytes = bins * row;
    if File::open(&args[0])?.metadata()?.len() != (segments * segment_bytes) as u64 {
        return Err("input size does not match the declared shape".into());
    }
    let mut input = File::open(&args[0])?;
    let mut buffer = vec![0u8; batch.min(segments) * segment_bytes];
    let mut elapsed = Duration::ZERO;
    let mut done = 0;
    while done < segments {
        let count = batch.min(segments - done);
        let bytes = &mut buffer[..count * segment_bytes];
        input.read_exact(bytes)?;
        let layout = ArrayLayout::new(&[count, bins, channels],
            &[segment_bytes as isize, row as isize, 16],
            DType::Complex128, ByteOrder::LittleEndian, bytes.len())?;
        let view = ByteView::new(bytes, layout, bytes.len())?;
        let start = Instant::now();
        reducer.add_batch(&view, &cancel)?;
        elapsed += start.elapsed();
        done += count;
    }
    let start = Instant::now();
    let result = reducer.finish()?;
    elapsed += start.elapsed();
    let mut output = BufWriter::new(File::create(&args[1])?);
    for value in &result {
        output.write_all(&value.real.to_le_bytes())?;
        output.write_all(&value.imag.to_le_bytes())?;
    }
    output.flush()?;
    println!("{{\"reduction_seconds\": {:.9}, \"peak_resident_bytes\": {}, \"input_batch_bytes\": {}, \"working_bytes\": {}}}",
        elapsed.as_secs_f64(), peak_resident_bytes()?, buffer.len(), working);
    Ok(())
}
