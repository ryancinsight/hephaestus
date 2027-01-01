//! Keep sixteen frames inline. Deeper modules reuse workspace storage even
//! after an early error because clear_spirv resets the logical row count.
//! Encoding only overflow avoids a per-emission Vec and requires no assumptions
//! about enum layout or validity of a zeroed Rust value.
use crate::{arena::spirv::Rows, ir::VarId, scalar::ValueId};

#[derive(Clone, Copy)]
pub(super) enum SpvControl {
    If {
        else_label: u32,
        merge_label: u32,
        in_else: bool,
    },
    For {
        var: VarId,
        step: ValueId,
        header_label: u32,
        cont_label: u32,
        merge_label: u32,
    },
    Loop {
        header_label: u32,
        cont_label: u32,
        merge_label: u32,
    },
}

pub(super) struct SpvControlStack<'a> {
    inline: [Option<SpvControl>; 16],
    inline_len: usize,
    overflow: &'a mut Rows<5>,
}

impl<'a> SpvControlStack<'a> {
    pub(super) fn new(overflow: &'a mut Rows<5>) -> Self {
        Self {
            inline: [None; 16],
            inline_len: 0,
            overflow,
        }
    }

    pub(super) fn push(&mut self, frame: SpvControl) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = Some(frame);
            self.inline_len += 1;
        } else {
            if self.overflow.rows().is_empty() {
                // Preserve the former Vec initial capacity on first spill.
                self.overflow.prepare(4);
            }
            self.overflow.push(frame.words());
        }
    }

    pub(super) fn pop(&mut self) -> Option<SpvControl> {
        if let Some(frame) = self.overflow.pop() {
            return Some(SpvControl::decode(frame));
        }
        if self.inline_len > 0 {
            self.inline_len -= 1;
            return self.inline[self.inline_len].take();
        }
        None
    }

    pub(super) fn enter_else(&mut self) -> Option<(u32, u32)> {
        let mut frame = self.pop()?;
        let labels = match &mut frame {
            SpvControl::If {
                else_label,
                merge_label,
                in_else,
            } => {
                *in_else = true;
                Some((*else_label, *merge_label))
            }
            _ => None,
        };
        self.push(frame);
        labels
    }

    pub(super) fn find_loop_merge(&self) -> Option<u32> {
        for f in self
            .overflow
            .rows()
            .iter()
            .rev()
            .copied()
            .map(SpvControl::decode)
        {
            if let SpvControl::Loop { merge_label, .. } = f {
                return Some(merge_label);
            }
        }
        for slot in self.inline[..self.inline_len].iter().rev() {
            if let Some(SpvControl::Loop { merge_label, .. }) = slot {
                return Some(*merge_label);
            }
        }
        None
    }
}

impl SpvControl {
    // The three fixed tags precede a disjoint interval [3, 65538] for
    // counted loops. Adding three to a widened u16 is exact. The other
    // four operands remain full-width, including all SSA and label IDs.
    const THEN: u32 = 0;
    const ELSE: u32 = 1;
    const LOOP: u32 = 2;
    const FOR_BASE: u32 = 3;

    fn words(self) -> [u32; 5] {
        match self {
            Self::If {
                else_label,
                merge_label,
                in_else,
            } => [
                if in_else { Self::ELSE } else { Self::THEN },
                merge_label,
                else_label,
                0,
                0,
            ],
            Self::Loop {
                header_label,
                cont_label,
                merge_label,
            } => [Self::LOOP, merge_label, header_label, cont_label, 0],
            Self::For {
                var,
                step,
                header_label,
                cont_label,
                merge_label,
            } => [
                Self::FOR_BASE + u32::from(var.0),
                merge_label,
                header_label,
                cont_label,
                step.0,
            ],
        }
    }

    fn decode([tag, merge_label, header_label, cont_label, step]: [u32; 5]) -> Self {
        match tag {
            Self::THEN | Self::ELSE => Self::If {
                else_label: header_label,
                merge_label,
                in_else: tag == Self::ELSE,
            },
            Self::LOOP => Self::Loop {
                header_label,
                cont_label,
                merge_label,
            },
            _ => Self::For {
                var: VarId(u16::try_from(tag - Self::FOR_BASE).expect("encoded variable fits u16")),
                step: ValueId(step),
                header_label,
                cont_label,
                merge_label,
            },
        }
    }
}
