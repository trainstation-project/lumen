use super::*;
use crate::Scalar;
use crate::codegen::devices::triton::Triton;
use crate::codegen::dot_general::triton::row as triton_row;
use crate::codegen::row::triton::{combine, combine_plan};
use crate::graph::{Graph, Primitive};
use crate::tensor::contiguous_strides;

fn matmul(out_dtype: DType) -> Primitive {
    Primitive::DotGeneral {
        lhs_contracting: vec![1],
        rhs_contracting: vec![1],
        lhs_batch: vec![],
        rhs_batch: vec![],
        accum_dtype: DType::F32,
        output_dtype: out_dtype,
    }
}

fn rms_norm_residual(m: usize, n: usize, keep_f32: bool) -> Graph {
    let mut g = Graph::new();
    let x = g.input(TensorType::new(DType::BF16, &[m, n]));
    let w = g.input(TensorType::new(DType::BF16, &[n, n]));
    let r = g.input(TensorType::new(DType::F32, &[m, n]));
    let scale = g.input(TensorType::new(DType::F32, &[n]));
    let dot = g.apply(matmul(DType::F32), &[x, w]).unwrap();
    let s = g.apply(Primitive::Add, &[dot, r]).unwrap();

    let s_bf = g
        .apply(
            Primitive::Cast {
                new_dtype: DType::BF16,
            },
            &[s],
        )
        .unwrap();

    let f = g
        .apply(
            Primitive::Cast {
                new_dtype: DType::F32,
            },
            &[s_bf],
        )
        .unwrap();

    let sq = g.apply(Primitive::Mul, &[f, f]).unwrap();

    let sum = g
        .apply(
            Primitive::ReduceSum {
                axes: vec![1],
                accum_dtype: DType::F32,
            },
            &[sq],
        )
        .unwrap();

    let n_val = g
        .apply(
            Primitive::Full {
                shape: vec![m],
                fill_value: Scalar::Float(n as f64),
                dtype: DType::F32,
            },
            &[],
        )
        .unwrap();

    let mean = g.apply(Primitive::Div, &[sum, n_val]).unwrap();

    let eps = g
        .apply(
            Primitive::Full {
                shape: vec![m],
                fill_value: Scalar::Float(1e-6),
                dtype: DType::F32,
            },
            &[],
        )
        .unwrap();
    let var = g.apply(Primitive::Add, &[mean, eps]).unwrap();
    let rms = g.apply(Primitive::Sqrt, &[var]).unwrap();
    let rms_b = g
        .apply(
            Primitive::BroadcastInDim {
                shape: vec![m, n],
                broadcast_dimensions: vec![0],
            },
            &[rms],
        )
        .unwrap();
    let normed = g.apply(Primitive::Div, &[f, rms_b]).unwrap();
    let scale_b = g
        .apply(
            Primitive::BroadcastInDim {
                shape: vec![m, n],
                broadcast_dimensions: vec![1],
            },
            &[scale],
        )
        .unwrap();
    let scaled = g.apply(Primitive::Mul, &[normed, scale_b]).unwrap();
    let out = g
        .apply(
            Primitive::Cast {
                new_dtype: DType::BF16,
            },
            &[scaled],
        )
        .unwrap();

    if keep_f32 {
        g.set_outputs(&[out, s]).unwrap();
    } else {
        g.set_outputs(&[out]).unwrap();
    }

    g
}

#[test]
fn triton_cuts_at_output_without_staging_dot() {
    let g = rms_norm_residual(64, 1024, true);
    let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
    assert_eq!(triton_row::early_outputs(&g), vec![1]);
    assert_eq!(triton_row::cut(&g, dot.output), Cut::Output(1));

    let scratch = triton_row::tile_scratch(&g).expect("wide scratch");
    assert_eq!(scratch.dot, None);
    assert_eq!(scratch.cut, None);
    assert_eq!(scratch.partials.len(), 1);
    assert_eq!(
        scratch.bytes,
        (64 * 1024usize.div_ceil(32) * 4).next_multiple_of(crate::plan::ALIGNMENT)
    );

    let passes = triton_row::tile_passes(&g).expect("tile passes");
    assert_eq!(passes.early, vec![1]);
    assert_eq!(passes.read, Some(1));
    assert_eq!(passes.combine, vec![3]);
    assert_eq!(passes.scratch.len(), 1);
    assert_eq!(passes.scratch[0].shape, vec![64, 32]);
}

#[test]
fn triton_cuts_at_narrower_scratch_intermediate() {
    let g = rms_norm_residual(64, 1024, false);
    let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
    let cut = triton_row::cut(&g, dot.output);
    let Cut::Scratch(u) = cut else {
        panic!("expected Scratch cut at bf16 cast, got {cut:?}");
    };
    assert_eq!(g.type_of(u).dtype, DType::BF16);

    let scratch = triton_row::tile_scratch(&g).expect("wide scratch");
    assert_eq!(scratch.dot, None);
    assert!(scratch.cut.is_some());
    assert_eq!(scratch.partials.len(), 1);
}

#[test]
fn triton_pure_row_reduction_uses_cut_nothing() {
    let (m, n) = (64, 1000);
    let mut g = Graph::new();
    let x = g.input(TensorType::new(DType::BF16, &[m, n]));
    let w = g.input(TensorType::new(DType::BF16, &[n, n]));
    let dot = g.apply(matmul(DType::F32), &[x, w]).unwrap();
    let sum = g
        .apply(
            Primitive::ReduceSum {
                axes: vec![1],
                accum_dtype: DType::F32,
            },
            &[dot],
        )
        .unwrap();
    let peak = g
        .apply(Primitive::ReduceMax { axes: vec![1] }, &[dot])
        .unwrap();
    let out = g.apply(Primitive::Add, &[sum, peak]).unwrap();
    g.set_outputs(&[out]).unwrap();

    let dot_node = triton_row::row_dot(&g).expect("wide dot_row fits");
    assert_eq!(triton_row::cut(&g, dot_node.output), Cut::Nothing);

    let scratch = triton_row::tile_scratch(&g).expect("wide scratch");
    assert_eq!(scratch.dot, None);
    assert_eq!(scratch.cut, None);
    assert_eq!(scratch.partials.len(), 2);

    let passes = triton_row::tile_passes(&g).expect("tile passes");
    let tiled = triton_row::tile_reductions(&g).unwrap();
    let plan = combine_plan(
        &g,
        dot_node.output,
        &tiled,
        Cut::Nothing,
        &passes.early,
        &passes.combine,
        32,
    );
    assert!(plan.no_rows);
    assert_eq!(plan.tiles, 1000usize.div_ceil(32));

    let kernel = combine(&plan, &[false]);
    assert_eq!(kernel.lanes, 32);
    assert!(kernel.source.contains("tl.sum("));
}

#[test]
fn dot_as_output_cuts_at_output_not_dot() {
    let (m, n) = (64, 512);
    let mut g = Graph::new();
    let x = g.input(TensorType::new(DType::BF16, &[m, n]));
    let w = g.input(TensorType::new(DType::BF16, &[n, n]));
    let dot = g.apply(matmul(DType::F32), &[x, w]).unwrap();
    let sq = g.apply(Primitive::Mul, &[dot, dot]).unwrap();
    let sum = g
        .apply(
            Primitive::ReduceSum {
                axes: vec![1],
                accum_dtype: DType::F32,
            },
            &[sq],
        )
        .unwrap();
    let b = g
        .apply(
            Primitive::BroadcastInDim {
                shape: vec![m, n],
                broadcast_dimensions: vec![0],
            },
            &[sum],
        )
        .unwrap();
    let out = g.apply(Primitive::Div, &[dot, b]).unwrap();
    g.set_outputs(&[out, dot]).unwrap();

    assert_eq!(cut::<Triton>(&g, dot), Cut::Output(1));
    assert_eq!(tile_scratch::<Triton>(&g).unwrap().dot, None);
}

#[test]
fn triton_generates_partials_and_combine_for_residual_rms_norm() {
    let g = rms_norm_residual(64, 1024, true);
    let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
    let inputs: Vec<(Vec<usize>, Vec<usize>)> = g
        .inputs()
        .iter()
        .map(|&v| {
            let s = g.type_of(v).shape.clone();
            let st = contiguous_strides(&s);
            (s, st)
        })
        .collect();
    let in_refs: Vec<(&[usize], &[usize])> = inputs
        .iter()
        .map(|(s, st)| (s.as_slice(), st.as_slice()))
        .collect();
    let outputs: Vec<(Vec<usize>, Vec<usize>)> = g
        .outputs()
        .iter()
        .map(|&v| {
            let s = g.type_of(v).shape.clone();
            let st = contiguous_strides(&s);
            (s, st)
        })
        .collect();
    let out_refs: Vec<(&[usize], &[usize])> = outputs
        .iter()
        .map(|(s, st)| (s.as_slice(), st.as_slice()))
        .collect();

    let (_, partials_src) =
        triton_row::partials_epilogue(&g, &[false; 4], dot, &in_refs, &out_refs, [64, 1024]);
    assert!(partials_src.contains("tiles0 = EXTRA[5]"), "{partials_src}");
    assert!(!partials_src.contains("dotv"), "{partials_src}");
    assert!(partials_src.contains("tl.store(out1 + "), "{partials_src}");
    assert!(
        partials_src.contains("tl.store(tiles0 + "),
        "{partials_src}"
    );

    let passes = triton_row::tile_passes(&g).unwrap();
    let tiled = triton_row::tile_reductions(&g).unwrap();
    let plan = combine_plan(
        &g,
        dot.output,
        &tiled,
        Cut::Output(1),
        &passes.early,
        &passes.combine,
        32,
    );
    let kernel = combine(&plan, &[false, false, false]);
    assert!(!plan.no_rows);
    assert_eq!(plan.tiles, 32);
    assert_eq!(kernel.lanes, 1024);
    assert!(
        kernel.source.contains("LOAD1(in1, o * 32"),
        "{}",
        kernel.source
    );
    assert!(kernel.source.contains("LOAD2(in2, "), "{}", kernel.source);
}

#[test]
fn triton_generates_chunked_combine_for_very_wide_rows() {
    let g = rms_norm_residual(4, 100_003, true);
    let dot = triton_row::row_dot(&g).expect("wide dot_row fits");
    let passes = triton_row::tile_passes(&g).unwrap();
    let tiled = triton_row::tile_reductions(&g).unwrap();
    let cut = triton_row::cut(&g, dot.output);
    let plan = combine_plan(
        &g,
        dot.output,
        &tiled,
        cut,
        &passes.early,
        &passes.combine,
        32,
    );
    assert!(plan.looped);
    assert_eq!(plan.tiles, 100_003usize.div_ceil(32));

    let kernel = combine(&plan, &[false, false, false]);
    assert_eq!(kernel.lanes, 1);
    assert!(
        kernel
            .source
            .contains("for start in range(0, 100003, BLOCK_SIZE):"),
        "{}",
        kernel.source
    );
}
