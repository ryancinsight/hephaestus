//! Intern types and literals by their SPIR-V representations.
use super::{
    OP_CONSTANT, OP_CONSTANT_FALSE, OP_CONSTANT_NULL, OP_CONSTANT_TRUE, OP_TYPE_BOOL,
    OP_TYPE_FLOAT, OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_VECTOR, SpirvEmitter, encode_op,
};
use crate::{IrError, IrType, Result, ScalarType};

#[derive(Clone, Copy)]
pub(super) enum WordKind {
    Unsigned,
    Signed,
    Float,
}

impl SpirvEmitter<'_> {
    pub(super) fn scalar_ty(&mut self, s: ScalarType) -> Result<u32> {
        if let Some(id) = self.scalar_tys[s as usize] {
            return Ok(id.get());
        }
        let id = self.fresh_id();
        match s {
            ScalarType::Bool => encode_op(self.sec_types, OP_TYPE_BOOL, &[id]),
            ScalarType::I32 => encode_op(self.sec_types, OP_TYPE_INT, &[id, 32, 1]),
            ScalarType::U32 => encode_op(self.sec_types, OP_TYPE_INT, &[id, 32, 0]),
            ScalarType::F16 => encode_op(self.sec_types, OP_TYPE_FLOAT, &[id, 16]),
            ScalarType::F32 => encode_op(self.sec_types, OP_TYPE_FLOAT, &[id, 32]),
            ScalarType::F64 => encode_op(self.sec_types, OP_TYPE_FLOAT, &[id, 64]),
            ScalarType::Bf16 => {
                return Err(IrError::UnsupportedByTarget {
                    target: "spirv-1.3",
                    detail: "bf16 requires SPV_KHR_bfloat16 extension beyond baseline SPIR-V 1.3"
                        .to_owned(),
                });
            }
        }
        self.scalar_tys[s as usize] = core::num::NonZeroU32::new(id);
        Ok(id)
    }

    pub(super) fn ir_ty(&mut self, ty: IrType) -> Result<u32> {
        if let IrType::Scalar(s) = ty {
            self.scalar_ty(s)
        } else {
            // The scalar discriminant fits in one byte. Lane count in the
            // next byte makes the key injective without relying on enum layout.
            let key = u32::from(ty.scalar() as u8) | (u32::from(ty.lanes()) << 8);
            for &[k, id] in self.vec_tys.rows() {
                if k == key {
                    return Ok(id);
                }
            }
            let elem_id = self.scalar_ty(ty.scalar())?;
            let id = self.fresh_id();
            encode_op(
                self.sec_types,
                OP_TYPE_VECTOR,
                &[id, elem_id, u32::from(ty.lanes())],
            );
            self.vec_tys.push([key, id]);
            Ok(id)
        }
    }

    pub(super) fn ptr_ty(&mut self, storage_class: u32, pointee_ty: u32) -> u32 {
        for &[sc, pt, id] in self.ptr_tys.rows() {
            if sc == storage_class && pt == pointee_ty {
                return id;
            }
        }
        let id = self.fresh_id();
        encode_op(
            self.sec_types,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee_ty],
        );
        self.ptr_tys.push([storage_class, pointee_ty, id]);
        id
    }

    pub(super) fn const_bool(&mut self, v: bool) -> Result<u32> {
        if v {
            if let Some(id) = self.const_true {
                return Ok(id);
            }
            let bty = self.scalar_ty(ScalarType::Bool)?;
            let id = self.fresh_id();
            encode_op(self.sec_types, OP_CONSTANT_TRUE, &[bty, id]);
            self.const_true = Some(id);
            Ok(id)
        } else {
            if let Some(id) = self.const_false {
                return Ok(id);
            }
            let bty = self.scalar_ty(ScalarType::Bool)?;
            let id = self.fresh_id();
            encode_op(self.sec_types, OP_CONSTANT_FALSE, &[bty, id]);
            self.const_false = Some(id);
            Ok(id)
        }
    }

    // Keep raw bit patterns and types distinct, including signed zero and
    // NaN payloads. Index by kind so equal bits never alias across types.
    #[inline]
    pub(super) fn word_literal(&mut self, kind: WordKind, bits: u32) -> Result<u32> {
        for &[key, id] in self.word_literals[kind as usize].rows() {
            if key == bits {
                return Ok(id);
            }
        }
        let ty = self.scalar_ty(match kind {
            WordKind::Unsigned => ScalarType::U32,
            WordKind::Signed => ScalarType::I32,
            WordKind::Float => ScalarType::F32,
        })?;
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT, &[ty, id, bits]);
        self.word_literals[kind as usize].push([bits, id]);
        Ok(id)
    }

    pub(super) fn wide_literal(&mut self, bits: u64) -> Result<u32> {
        // SPIR-V encodes the low word first, independent of host endianness.
        let lo = bits as u32;
        let hi = (bits >> 32) as u32;
        for &[low, high, id] in self.wide_literals.rows() {
            if (low, high) == (lo, hi) {
                return Ok(id);
            }
        }
        let ty = self.scalar_ty(ScalarType::F64)?;
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT, &[ty, id, lo, hi]);
        self.wide_literals.push([lo, hi, id]);
        Ok(id)
    }

    pub(super) fn const_null(&mut self, ty_id: u32) -> u32 {
        for &[k, id] in self.const_nulls.rows() {
            if k == ty_id {
                return id;
            }
        }
        let id = self.fresh_id();
        encode_op(self.sec_types, OP_CONSTANT_NULL, &[ty_id, id]);
        self.const_nulls.push([ty_id, id]);
        id
    }
}
