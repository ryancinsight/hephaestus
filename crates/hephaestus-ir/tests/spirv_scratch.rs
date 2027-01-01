//! Public entry points exercise both standalone and workspace verification.
use hephaestus_ir::{
    EmitWorkspace, IrTarget, SpirvTarget, build_saxpy_f32_kernel,
    build_workgroup_reduce_sum_f32_kernel, verify_spirv_binary,
};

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
fn verifier_checks_the_bound_and_sparse_definition_bits() {
    let _trace = trace();
    let mut words = tracing::info_span!("arrange").in_scope(|| {
        let mut ws = EmitWorkspace::new();
        let module = build_saxpy_f32_kernel(64).expect("valid kernel");
        SpirvTarget::emit(&module, &mut ws)
            .expect("valid binary")
            .to_vec()
    });
    // SPIRV-Tools' default universal limit. An ID bound is exclusive.
    let max = 0x003f_ffff;
    let (label, void) = tracing::info_span!("act").in_scope(|| {
        let mut pos = 5;
        let mut label = None;
        let mut void = None;
        while pos < words.len() {
            let len = (words[pos] >> 16) as usize;
            assert!(len > 0);
            match words[pos] & 0xffff {
                248 => label = Some(pos + 1), // OpLabel
                19 => void = Some(pos + 1),   // OpTypeVoid
                _ => {}
            }
            pos += len;
        }
        (label.expect("basic block"), void.expect("void type"))
    });
    tracing::info_span!("assert").in_scope(|| {
        words[3] = max;
        verify_spirv_binary(&words).expect("maximum portable bound");
        for bound in [511, 512, 513] {
            words[3] = bound;
            words[label] = bound - 1;
            words[void] = bound - 2;
            verify_spirv_binary(&words).expect("inline to retained boundary");
        }
        words[3] = max + 1;
        assert!(verify_spirv_binary(&words).is_err(), "oversized ID bound");
        words[3] = max;
        for id in [127, 128, 129, max - 1] {
            words[label] = id;
            words[void] = id - 1;
            verify_spirv_binary(&words).expect("distinct sparse definitions");
            words[void] = id;
            let err = verify_spirv_binary(&words).expect_err("duplicate definition");
            assert!(err.to_string().contains("duplicate SSA"));
        }
        for invalid in [0, max] {
            words[label] = invalid;
            assert!(verify_spirv_binary(&words).is_err());
        }
    });
}

#[test]
fn alternating_shapes_match_fresh_emission() {
    let _trace = trace();
    let (modules, mut workspace) = tracing::info_span!("arrange").in_scope(|| {
        (
            [
                build_saxpy_f32_kernel(1).expect("scalar group"),
                build_workgroup_reduce_sum_f32_kernel(256).expect("reduction"),
                build_saxpy_f32_kernel(64).expect("vector group"),
            ],
            EmitWorkspace::new(),
        )
    });
    for module in modules.iter().chain(modules.iter().rev()) {
        let expected = SpirvTarget::emit(module, &mut EmitWorkspace::new())
            .expect("fresh")
            .to_vec();
        let actual = tracing::info_span!("act")
            .in_scope(|| SpirvTarget::emit(module, &mut workspace).expect("reused"));
        tracing::info_span!("assert").in_scope(|| assert_eq!(actual, expected));
    }
}

#[test]
fn constant_identity_includes_scalar_type_and_every_literal_word() {
    use hephaestus_ir::{ComputeBuilder, WorkgroupSize};
    let _trace = trace();
    let module = tracing::info_span!("arrange").in_scope(|| {
        let mut b = ComputeBuilder::new("literal_identity", WorkgroupSize::new_1d(1));
        for _ in 0..2 {
            let _ = b.const_i32(i32::MIN);
            let _ = b.const_u32(0x8000_0000);
            let _ = b.const_f32(-0.0);
            let _ = b.const_f32(0.0);
            let _ = b.const_f64(f64::from_bits(0x3ff0_0000_0000_0001));
            let _ = b.const_f64(1.0);
            let _ = b.const_f64(-1.0);
        }
        b.build().expect("typed literal module")
    });
    let mut ws = EmitWorkspace::new();
    let words = tracing::info_span!("act")
        .in_scope(|| SpirvTarget::emit(&module, &mut ws).expect("literal emission"));
    tracing::info_span!("assert").in_scope(|| {
        let mut types = std::collections::BTreeMap::new();
        let mut literals = Vec::new();
        let mut pos = 5;
        while pos < words.len() {
            let len = (words[pos] >> 16) as usize;
            assert!(len > 0);
            let args = &words[pos + 1..pos + len];
            match words[pos] & 0xffff {
                21 => {
                    types.insert(args[0], (21, args[1], args[2]));
                }
                22 => {
                    types.insert(args[0], (22, args[1], 0));
                }
                43 => {
                    literals.push((types[&args[0]], &args[2..]));
                }
                _ => {}
            }
            pos += len;
        }
        for key in [(21, 32, 0), (21, 32, 1), (22, 32, 0)] {
            assert_eq!(
                literals
                    .iter()
                    .filter(|(ty, bits)| *ty == key && *bits == [0x8000_0000])
                    .count(),
                1
            );
        }
        assert_eq!(
            literals
                .iter()
                .filter(|(ty, bits)| *ty == (22, 32, 0) && *bits == [0])
                .count(),
            1
        );
        for pair in [[1, 0x3ff0_0000], [0, 0x3ff0_0000], [0, 0xbff0_0000]] {
            assert_eq!(
                literals
                    .iter()
                    .filter(|(ty, bits)| *ty == (22, 64, 0) && *bits == pair)
                    .count(),
                1
            );
        }
    });
}
