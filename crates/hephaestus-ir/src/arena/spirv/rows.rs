use mnemosyne_arena::AlignedVec;

/// Every insertion appends exactly N words. Clearing and inserting preserve
/// divisibility by N, so a row view is an exact partition without padding.
pub(crate) struct Rows<const N: usize>(AlignedVec<u32>);

impl<const N: usize> Rows<N> {
    pub(crate) const fn new() -> Self {
        const {
            assert!(N > 0);
        }
        Self(AlignedVec::dangling())
    }

    pub(crate) fn with_capacity(rows: usize) -> Self {
        Self(AlignedVec::with_capacity(
            rows.checked_mul(N).expect("SPIR-V table capacity overflow"),
        ))
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    /// Module metadata gives an exact row count before the first insertion.
    pub(crate) fn prepare(&mut self, rows: usize) {
        debug_assert!(self.0.is_empty());
        if rows > self.0.capacity() / N {
            *self = Self::with_capacity(rows);
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, row: [u32; N]) {
        self.0.extend_from_slice(&row);
    }

    #[inline]
    pub(crate) fn pop(&mut self) -> Option<[u32; N]> {
        let row = *self.rows().last()?;
        self.0.truncate(self.0.len() - N);
        Some(row)
    }

    #[inline]
    pub(crate) fn rows(&self) -> &[[u32; N]] {
        self.0.as_slice().as_chunks::<N>().0
    }
}
