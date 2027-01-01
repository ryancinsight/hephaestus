"""Check the staged cross-invocation tree against the historical logical tree."""
import hashlib
from pathlib import Path
import unittest


def old_tree(column):
    values = [(lane, column) for lane in range(256)]
    width = 128
    while width:
        for lane in range(width):
            values[lane] = (values[lane], values[lane + width])
        width //= 2
    return values[0]


def mapped_tree():
    combined = [None] * 256
    for row_half in range(2):
        pairs = [None] * 256
        for pair_index in range(2):
            # Each shared entry has one writer, followed by a uniform barrier.
            shared = []
            for tid in range(256):
                row_lane, column = divmod(tid, 4)
                slot, upper = row_lane % 32, row_lane // 32
                logical = 32 * row_half + (slot + 1) % 32 + 64 * pair_index + 128 * upper
                shared.append((logical, column))
            assert len(set(shared)) == 256
            # Every reader uses values materialized by two different physical
            # invocations; barrier prevents reuse before all reads finish.
            for tid in range(256):
                row_lane, column = divmod(tid, 4)
                slot, upper = row_lane % 32, row_lane // 32
                if upper == pair_index:
                    prev_index = 4 * ((slot + 31) % 32) + column
                    assert tid not in (prev_index, prev_index + 128)
                    assert pairs[tid] is None
                    pairs[tid] = (shared[prev_index], shared[prev_index + 128])
        assert None not in pairs
        # The first-level pairs occupy all 256 distinct shared entries.
        # Distinct readers combine them across invocations, not registers.
        for tid in range(256):
            row_lane, column = divmod(tid, 4)
            slot, upper = row_lane % 32, row_lane // 32
            if upper == row_half:
                next_index = 4 * ((slot + 1) % 32) + column
                assert tid not in (next_index, next_index + 128)
                assert combined[tid] is None
                combined[tid] = (pairs[next_index], pairs[next_index + 128])
    assert None not in combined
    shared = [None] * 256
    for tid in range(256):
        row_lane, column = divmod(tid, 4)
        slot, upper = row_lane % 32, row_lane // 32
        destination = 4 * (32 * upper + (slot + 1) % 32) + column
        assert destination != tid
        assert shared[destination] is None
        shared[destination] = combined[tid]
    assert None not in shared
    width = 32
    while width:
        for row_lane in range(width):
            for col in range(4):
                tid = 4 * row_lane + col
                shared[tid] = (shared[tid], shared[tid + 4 * width])
        width //= 2
    return shared[:4]


class PairMappingTests(unittest.TestCase):
    def test_exact_symbolic_tree(self):
        # A nested ordered tuple is stronger than comparing sums: it detects
        # a swapped width-128 pair or a reassociated width-64 fold.
        self.assertEqual(mapped_tree(), [old_tree(c) for c in range(4)])

    def test_ragged_rows_columns(self):
        for m in (0,1,3,4,5,31,32,33,63,64,65,255,256,257,2048):
            cols = [4 * group + lane for group in range((m+3)//4) for lane in range(4)
                    if 4 * group + lane < m]
            self.assertEqual(cols, list(range(m)))
            for k in {0,m//2,max(m-1,0)}:
                span=m-k
                seen = [r for lane in range(64) for r in range(lane,span,64)]
                self.assertEqual(sorted(seen),list(range(span)))

    def test_source_and_frozen_witness(self):
        root=Path(__file__).resolve().parents[2]
        qr=root/"crates/hephaestus-wgpu/src/application/decomposition/qr"
        source=(qr/"accumulate.rs").read_text()
        wgsl=source.split('r#"')[1].split('"#')[0]
        self.assertIn('var<workgroup> sdata: array<f32, 256>;',wgsl)
        self.assertIn('@workgroup_size(256)',wgsl)
        self.assertIn('let lane = 32u * row_half + next_slot + 64u * pair_index + 128u * upper;',wgsl)
        self.assertIn('pair = sdata[prev_index] + sdata[prev_index + 128u];',wgsl)
        self.assertIn('combined = sdata[next_index] + sdata[next_index + 128u];',wgsl)
        self.assertIn('sdata[4u * (32u * upper + next_slot) + col_lane] = combined;',wgsl)
        self.assertNotIn('return;',wgsl)
        self.assertNotIn('continue;',wgsl)
        self.assertEqual(wgsl.count('storageBarrier();'),1)
        self.assertEqual(wgsl.count('workgroupBarrier();'),8)
        fixture=(qr/"tests/q_tile_portable/metal-255x9-factor.bin").read_bytes()
        self.assertEqual(len(fixture),9300)
        self.assertEqual(hashlib.sha256(fixture).hexdigest(),"5571a1ffd05aa7d351078426f6e3c98154ec373defa54a1eaa88a940c425a720")
