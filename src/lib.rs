// SPDX-License-Identifier: GPL-3.0-only
use std::ops::Range;

pub mod buffer;
pub mod csd;
pub mod likelihood;
pub mod score_fisher;
pub mod welch_statistics;
pub mod stationary_fourier;
pub mod block_toeplitz;
pub mod time_varying_fourier;

/// Traverse contiguous ranges without storing all chunk boundaries in memory.
pub fn chunk_ranges(length: usize, chunk_size: usize) -> Result<impl Iterator<Item = Range<usize>>, &'static str> {
    if chunk_size == 0 {
        return Err("chunk_size must be positive");
    }
    Ok((0..length).step_by(chunk_size).map(move |start| {
        start..start.saturating_add(chunk_size).min(length)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_partial_chunk() {
        assert_eq!(chunk_ranges(10, 4).unwrap().collect::<Vec<_>>(), vec![0..4, 4..8, 8..10]);
    }

    #[test]
    fn invalid_chunk_size() {
        assert!(chunk_ranges(10, 0).is_err());
    }

    #[test]
    fn empty_input() {
        assert_eq!(chunk_ranges(0, 4).unwrap().count(), 0);
    }
}
