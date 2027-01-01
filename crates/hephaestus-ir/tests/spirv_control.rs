//! Cross both sides of the inline stack boundary through the public emitter.
use hephaestus_ir::{
    ComputeBuilder, ComputeModule, EmitWorkspace, IrTarget, SpirvTarget, UnaryOp, WorkgroupSize,
};

fn nested(depth: usize, fail: bool) -> ComputeModule {
    fn branch(b: &mut ComputeBuilder, n: usize, fail: bool) {
        let cond = b.const_bool(true);
        if n > 0 {
            b.if_then(cond, |b| branch(b, n - 1, fail));
            return;
        }
        b.loop_block(|b| {
            b.if_else(
                cond,
                |b| {
                    if fail {
                        let x = b.const_f64(2.);
                        let _ = b.unary(UnaryOp::Sin, x);
                    }
                    b.break_if(cond);
                },
                |b| b.break_if(cond),
            );
            b.break_if(cond);
        });
    }
    let mut b = ComputeBuilder::new("nested", WorkgroupSize::new_1d(1));
    b.loop_block(|b| {
        fn wrap(b: &mut ComputeBuilder, outer: usize, inner: usize, fail: bool) {
            if outer > 0 {
                let cond = b.const_bool(true);
                b.if_then(cond, |b| wrap(b, outer - 1, inner, fail));
                return;
            }
            let start = b.const_u32(0);
            let end = b.const_u32(2);
            let step = b.const_u32(1);
            b.for_range(start, end, step, |b, _| branch(b, inner, fail));
        }
        // Four fixed frames plus optional branches. At depth 36 place
        // sixteen branches before the counted loop to spill its variable.
        let outer = depth.saturating_sub(20);
        wrap(b, outer, depth - 4 - outer, fail);
        let cond = b.const_bool(true);
        b.break_if(cond);
    });
    b.ret();
    b.build().expect("valid structured IR")
}
fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn nearest_loop_survives_spill_and_failed_emission() {
    let _trace = trace();
    let (mut ws, bad) =
        tracing::info_span!("arrange").in_scope(|| (EmitWorkspace::new(), nested(33, true)));
    for depth in [15, 16, 17, 18, 19, 33, 36, 16] {
        let m = nested(depth, false);
        let (err, words) = tracing::info_span!("act", depth).in_scope(|| {
            let err = SpirvTarget::emit(&bad, &mut ws).expect_err("unsupported transcendental");
            (err, SpirvTarget::emit(&m, &mut ws).expect("recovered"))
        });
        tracing::info_span!("assert", depth).in_scope(|| {
            assert!(err.to_string().contains("transcendental"));
            assert_eq!(
                words,
                SpirvTarget::emit(&m, &mut EmitWorkspace::new()).expect("fresh")
            );
            // OpLoopMerge declares outer, counted and inner merge targets in preorder.
            // The final four OpBranchConditional true edges are the explicit breaks.
            let mut merges = Vec::new();
            let mut branches = Vec::new();
            let mut stream = &words[5..];
            while !stream.is_empty() {
                let len = (stream[0] >> 16) as usize;
                assert!(len > 0);
                match stream[0] & 0xffff {
                    246 => merges.push(stream[1]),
                    250 => branches.push(stream[2]),
                    _ => {}
                }
                stream = &stream[len..];
            }
            assert_eq!(merges.len(), 3);
            assert_eq!(
                &branches[branches.len() - 4..],
                &[merges[2], merges[2], merges[2], merges[0]]
            );
        });
    }
}
