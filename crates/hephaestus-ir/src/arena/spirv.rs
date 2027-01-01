//! Native SPIR-V word tables. Keep storage policy in Mnemosyne without
//! assuming that Rust enums or tuples implement the sealed ScratchElement.
mod definitions;
mod rows;

pub(crate) use definitions::Definitions;
pub(crate) use rows::Rows;
