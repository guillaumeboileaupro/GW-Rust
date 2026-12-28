// SPDX-License-Identifier: GPL-3.0-only
//! Checked, read-only byte views for native scientific array adapters.
//!
//! No raw pointers, allocations proportional to array size or unchecked casts.
//! Strides are byte offsets from the first logical element.

use std::fmt;

pub const MAX_RANK: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    Complex128,
}

impl DType {
    pub const fn item_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
            Self::Complex128 => 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    LittleEndian,
    BigEndian,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    F32(f32),
    F64(f64),
    Complex128 { real: f64, imag: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferError {
    RankLimit,
    StrideRankMismatch,
    UnsupportedStride,
    SizeOverflow,
    BudgetExceeded,
    Truncated,
    IndexOutOfBounds,
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::RankLimit => "array rank exceeds the supported limit",
            Self::StrideRankMismatch => "shape and stride ranks differ",
            Self::UnsupportedStride => "negative, broadcast or non-element-aligned stride",
            Self::SizeOverflow => "array size or offset overflows usize",
            Self::BudgetExceeded => "logical size, byte span or buffer length exceeds budget",
            Self::Truncated => "buffer is shorter than its declared byte span",
            Self::IndexOutOfBounds => "array index is outside the declared shape",
        })
    }
}

impl std::error::Error for BufferError {}

/// Immutable metadata for an array with nonnegative, element-aligned strides.
/// This read-only contract permits positive overlapping strides; repeated
/// logical elements may refer to the same bytes. Writable views are not
/// provided. Negative strides and broadcast dimensions are unsupported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayLayout {
    shape: Vec<usize>,
    byte_strides: Vec<usize>,
    dtype: DType,
    byte_order: ByteOrder,
    logical_bytes: usize,
    span_bytes: usize,
}

impl ArrayLayout {
    /// Rank zero is a scalar. Any zero-length dimension makes the array empty.
    /// Both logical payload and addressed byte span must fit the byte budget.
    pub fn new(
        shape: &[usize],
        byte_strides: &[isize],
        dtype: DType,
        byte_order: ByteOrder,
        max_bytes: usize,
    ) -> Result<Self, BufferError> {
        if shape.len() > MAX_RANK {
            return Err(BufferError::RankLimit);
        }
        if shape.len() != byte_strides.len() {
            return Err(BufferError::StrideRankMismatch);
        }
        let empty = shape.contains(&0);
        let width = dtype.item_size();
        let mut strides = Vec::with_capacity(shape.len());
        for (&dimension, &stride) in shape.iter().zip(byte_strides) {
            let stride = usize::try_from(stride).map_err(|_| BufferError::UnsupportedStride)?;
            if stride % width != 0 || (!empty && dimension > 1 && stride == 0) {
                return Err(BufferError::UnsupportedStride);
            }
            strides.push(stride);
        }
        let (logical_bytes, span_bytes) = if empty {
            (0, 0)
        } else {
            let mut logical_bytes = width;
            let mut span_bytes = width;
            for (&dimension, &stride) in shape.iter().zip(&strides) {
                logical_bytes = logical_bytes
                    .checked_mul(dimension)
                    .ok_or(BufferError::SizeOverflow)?;
                let extent = (dimension - 1)
                    .checked_mul(stride)
                    .ok_or(BufferError::SizeOverflow)?;
                span_bytes = span_bytes
                    .checked_add(extent)
                    .ok_or(BufferError::SizeOverflow)?;
            }
            (logical_bytes, span_bytes)
        };
        if logical_bytes > max_bytes || span_bytes > max_bytes {
            return Err(BufferError::BudgetExceeded);
        }
        Ok(Self {
            shape: shape.to_vec(),
            byte_strides: strides,
            dtype,
            byte_order,
            logical_bytes,
            span_bytes,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn byte_strides(&self) -> &[usize] {
        &self.byte_strides
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn byte_order(&self) -> ByteOrder {
        self.byte_order
    }

    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub fn span_bytes(&self) -> usize {
        self.span_bytes
    }

    fn offset(&self, indices: &[usize]) -> Result<usize, BufferError> {
        if indices.len() != self.shape.len() {
            return Err(BufferError::IndexOutOfBounds);
        }
        let mut offset = 0usize;
        for ((&index, &dimension), &stride) in
            indices.iter().zip(&self.shape).zip(&self.byte_strides)
        {
            if index >= dimension {
                return Err(BufferError::IndexOutOfBounds);
            }
            let displacement = index.checked_mul(stride).ok_or(BufferError::SizeOverflow)?;
            offset = offset.checked_add(displacement).ok_or(BufferError::SizeOverflow)?;
        }
        Ok(offset)
    }
}

/// A borrowed, immutable view. The Rust lifetime binds access to the owner
/// of the backing slice. Metadata is at most MAX_RANK dimensions; the data
/// buffer is never copied. Its complete supplied length is budget-checked.
///
/// The view cannot outlive its owner:
///
/// ```compile_fail
/// use gw_rust::buffer::{ArrayLayout, ByteOrder, ByteView, DType};
/// let view;
/// {
///     let owned = vec![0_u8; 8];
///     let layout = ArrayLayout::new(&[1], &[8], DType::F64,
///         ByteOrder::LittleEndian, 8).unwrap();
///     view = ByteView::new(&owned, layout, 8).unwrap();
/// }
/// let _ = view.read(&[0]);
/// ```
#[derive(Debug)]
pub struct ByteView<'a> {
    bytes: &'a [u8],
    layout: ArrayLayout,
}

impl<'a> ByteView<'a> {
    pub fn new(
        bytes: &'a [u8],
        layout: ArrayLayout,
        max_bytes: usize,
    ) -> Result<Self, BufferError> {
        if layout.logical_bytes > max_bytes
            || layout.span_bytes > max_bytes
            || bytes.len() > max_bytes
        {
            return Err(BufferError::BudgetExceeded);
        }
        if bytes.len() < layout.span_bytes {
            return Err(BufferError::Truncated);
        }
        Ok(Self { bytes, layout })
    }

    pub fn layout(&self) -> &ArrayLayout {
        &self.layout
    }

    /// Borrow the exact bytes for an element; no cast or alignment assumption.
    pub fn element_bytes(&self, indices: &[usize]) -> Result<&'a [u8], BufferError> {
        let start = self.layout.offset(indices)?;
        let end = start
            .checked_add(self.layout.dtype.item_size())
            .ok_or(BufferError::SizeOverflow)?;
        self.bytes.get(start..end).ok_or(BufferError::Truncated)
    }

    /// Decode explicit wire byte order. Complex128 is real f64 followed by
    /// imaginary f64. Nonfinite bit patterns are preserved, not reinterpreted
    /// as valid scientific values.
    pub fn read(&self, indices: &[usize]) -> Result<Scalar, BufferError> {
        let bytes = self.element_bytes(indices)?;
        let order = self.layout.byte_order;
        let f64_at = |offset: usize| {
            let raw: [u8; 8] = bytes[offset..offset + 8]
                .try_into()
                .expect("validated f64 element width");
            match order {
                ByteOrder::LittleEndian => f64::from_le_bytes(raw),
                ByteOrder::BigEndian => f64::from_be_bytes(raw),
            }
        };
        Ok(match self.layout.dtype {
            DType::F32 => {
                let raw: [u8; 4] = bytes.try_into().expect("validated f32 element width");
                Scalar::F32(match order {
                    ByteOrder::LittleEndian => f32::from_le_bytes(raw),
                    ByteOrder::BigEndian => f32::from_be_bytes(raw),
                })
            }
            DType::F64 => Scalar::F64(f64_at(0)),
            DType::Complex128 => Scalar::Complex128 {
                real: f64_at(0),
                imag: f64_at(8),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ByteOrder::{BigEndian, LittleEndian};

    #[test]
    fn contiguous_and_transposed_views_share_backing_bytes() {
        let bytes: Vec<u8> = (0..6).flat_map(|x| (x as f64).to_le_bytes()).collect();
        let row_major = ArrayLayout::new(&[2, 3], &[24, 8], DType::F64, LittleEndian, 48)
            .unwrap();
        let transposed = ArrayLayout::new(&[3, 2], &[8, 24], DType::F64, LittleEndian, 48)
            .unwrap();
        let a = ByteView::new(&bytes, row_major, 48).unwrap();
        let b = ByteView::new(&bytes, transposed, 48).unwrap();
        assert_eq!(a.layout().logical_bytes(), 48);
        assert_eq!(a.layout().span_bytes(), 48);
        assert_eq!(a.read(&[1, 2]).unwrap(), Scalar::F64(5.0));
        assert_eq!(b.read(&[2, 1]).unwrap(), Scalar::F64(5.0));
        assert_eq!(a.element_bytes(&[1, 2]).unwrap().as_ptr(),
                   bytes[40..].as_ptr());
    }

    #[test]
    fn strided_padding_and_exact_span() {
        let bytes: Vec<u8> = [2.0_f64, 99.0, 3.0]
            .into_iter().flat_map(f64::to_le_bytes).collect();
        let layout = ArrayLayout::new(&[2], &[16], DType::F64, LittleEndian, 24).unwrap();
        assert_eq!(layout.logical_bytes(), 16);
        assert_eq!(layout.span_bytes(), 24);
        assert_eq!(ByteView::new(&bytes, layout, 24).unwrap().read(&[1]).unwrap(),
                   Scalar::F64(3.0));
    }

    #[test]
    fn big_endian_complex_and_little_endian_float() {
        let bytes = [1.25_f64.to_be_bytes(), (-2.5_f64).to_be_bytes()].concat();
        let layout = ArrayLayout::new(&[], &[], DType::Complex128, BigEndian, 16)
            .unwrap();
        let view = ByteView::new(&bytes, layout, 16).unwrap();
        assert_eq!(view.read(&[]).unwrap(), Scalar::Complex128 { real: 1.25, imag: -2.5 });
        let bytes = 1.5_f32.to_le_bytes();
        let layout = ArrayLayout::new(&[1], &[0], DType::F32, LittleEndian, 4)
            .unwrap();
        assert_eq!(ByteView::new(&bytes, layout, 4).unwrap().read(&[0]).unwrap(),
                   Scalar::F32(1.5));
    }

    #[test]
    fn empty_array_and_scalar_offsets() {
        let layout = ArrayLayout::new(&[usize::MAX, 0], &[0, 0], DType::F64,
                                      LittleEndian, 0).unwrap();
        let view = ByteView::new(&[], layout, 0).unwrap();
        assert_eq!(view.layout().span_bytes(), 0);
        assert_eq!(view.read(&[0, 0]), Err(BufferError::IndexOutOfBounds));
        let layout = ArrayLayout::new(&[], &[], DType::F64, LittleEndian, 8).unwrap();
        let view = ByteView::new(&[0; 8], layout, 8).unwrap();
        assert_eq!(view.read(&[]).unwrap(), Scalar::F64(0.0));
        assert_eq!(view.read(&[0]), Err(BufferError::IndexOutOfBounds));
    }

    #[test]
    fn rejected_layouts_and_overflows() {
        assert_eq!(ArrayLayout::new(&[2], &[-8], DType::F64, LittleEndian, 16),
                   Err(BufferError::UnsupportedStride));
        assert_eq!(ArrayLayout::new(&[2], &[0], DType::F64, LittleEndian, 16),
                   Err(BufferError::UnsupportedStride));
        assert_eq!(ArrayLayout::new(&[2], &[3], DType::F64, LittleEndian, 16),
                   Err(BufferError::UnsupportedStride));
        assert_eq!(ArrayLayout::new(&[2], &[], DType::F64, LittleEndian, 16),
                   Err(BufferError::StrideRankMismatch));
        assert_eq!(ArrayLayout::new(&[1; MAX_RANK + 1], &[0; MAX_RANK + 1],
                                   DType::F64, LittleEndian, 16), Err(BufferError::RankLimit));
        assert_eq!(ArrayLayout::new(&[usize::MAX], &[8], DType::F64, LittleEndian,
                                   usize::MAX), Err(BufferError::SizeOverflow));
        let large_stride = (isize::MAX / 8) * 8;
        assert_eq!(ArrayLayout::new(&[4], &[large_stride], DType::F64, LittleEndian,
                                   usize::MAX), Err(BufferError::SizeOverflow));
    }

    #[test]
    fn byte_budgets_and_truncated_backing() {
        assert_eq!(ArrayLayout::new(&[2], &[16], DType::F64, LittleEndian, 23),
                   Err(BufferError::BudgetExceeded));
        // Positive overlapping strides consume more logical bytes than span.
        assert_eq!(ArrayLayout::new(&[2, 2], &[8, 8], DType::F64, LittleEndian, 24),
                   Err(BufferError::BudgetExceeded));
        let layout = ArrayLayout::new(&[2], &[8], DType::F64, LittleEndian, 16).unwrap();
        assert_eq!(ByteView::new(&[0; 15], layout.clone(), 16).unwrap_err(),
                   BufferError::Truncated);
        assert_eq!(ByteView::new(&[0; 17], layout.clone(), 16).unwrap_err(),
                   BufferError::BudgetExceeded);
        let view = ByteView::new(&[0; 16], layout, 16).unwrap();
        assert_eq!(view.read(&[2]), Err(BufferError::IndexOutOfBounds));
    }
}
