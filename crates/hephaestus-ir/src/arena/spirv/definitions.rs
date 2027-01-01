use mnemosyne_arena::AlignedVec;

/// A dense bitmap at the portable SPIR-V ID limit costs at most 512 KiB
/// of initialized words. One bit per ID preserves sparse numbering.
pub(crate) struct Definitions(AlignedVec<u64>);

impl Definitions {
    /// SPIRV-Tools default maximum ID bound (SPIR-V Universal Limits).
    const MAX_BOUND: u32 = 0x003f_ffff;
    pub(crate) const fn new() -> Self {
        Self(AlignedVec::dangling())
    }
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    pub(crate) const fn accepts(bound: u32) -> bool {
        bound >= 2 && bound <= Self::MAX_BOUND
    }

    /// A single cache line covers 512 IDs. Larger modules reuse the aligned
    /// workspace. Every active word is reset even after a validation error.
    #[inline]
    pub(crate) fn start<'a>(&'a mut self, bound: u32, inline: &'a mut [u64; 8]) -> Defined<'a> {
        debug_assert!(Self::accepts(bound));
        let words = bound.div_ceil(u64::BITS) as usize;
        if words <= inline.len() {
            inline.fill(0);
            return Defined(inline);
        }
        self.clear();
        self.0.resize(words, 0);
        Defined(self.0.as_mut_slice())
    }
}

pub(crate) struct Defined<'a>(&'a mut [u64]);

impl Defined<'_> {
    /// For id < bound, floor(id/64) < ceil(bound/64). The quotient and
    /// remainder uniquely identify the bit, even across adjacent words.
    #[inline]
    pub(crate) fn insert(&mut self, id: u32) -> bool {
        let word = &mut self.0[(id / u64::BITS) as usize];
        let mask = 1u64 << (id % u64::BITS);
        let fresh = *word & mask == 0;
        *word |= mask;
        fresh
    }
}
