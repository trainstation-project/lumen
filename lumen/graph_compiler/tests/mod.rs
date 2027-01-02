#[cfg(lumen_mps_linked)]
mod mps;
mod tpu;
use super::passes::names as pass_name;
use crate::graph::Primitive::*;
use crate::graph::{Graph, Primitive, TensorType, Var};
use crate::plan::tests::data;
use crate::{DType, Scalar};

fn simplified(g: &Graph, matched: bool) -> Graph {
    super::pass_container::rewritten::<super::device::Cpu, _>(
        g,
        super::passes::simplify::Simplify { matched },
    )
}

fn cse(g: &Graph) -> Graph {
    super::pass_container::rewritten::<super::device::Cpu, _>(g, super::passes::cse::Cse)
}

fn ty(shape: &[usize]) -> TensorType {
    TensorType::new(DType::F32, shape)
}

fn apply(g: &mut Graph, p: Primitive, inputs: &[Var]) -> Var {
    g.apply(p, inputs).unwrap()
}

fn names(g: &Graph) -> Vec<&'static str> {
    g.nodes().iter().map(|n| n.primitive.name()).collect()
}

fn matmul() -> Primitive {
    DotGeneral {
        lhs_contracting: vec![1],
        rhs_contracting: vec![0],
        lhs_batch: vec![],
        rhs_batch: vec![],
        accum_dtype: DType::F32,
        output_dtype: DType::F32,
    }
}

#[test]
fn repeated_computations_run_once() {
    let mut g = Graph::new();
    let x = g.input(ty(&[4, 8]));
    let w = g.input(ty(&[8, 16]));
    let a = apply(&mut g, matmul(), &[x, w]);

    let zero = |g: &mut Graph| {
        let z = apply(
            g,
            Full {
                shape: vec![],
                fill_value: Scalar::Float(0.0),
                dtype: DType::F32,
            },
            &[],
        );

        let b = BroadcastInDim {
            shape: vec![4, 16],
            broadcast_dimensions: vec![],
        };

        apply(g, b, &[z])
    };

    let z = zero(&mut g);
    let relu = apply(&mut g, Max, &[a, z]);
    let b = apply(&mut g, matmul(), &[x, w]);
    let y = apply(&mut g, Mul, &[relu, b]);
    let y2 = apply(&mut g, Mul, &[b, relu]);
    let z2 = zero(&mut g);
    let s = apply(&mut g, Add, &[y, y2]);
    let s = apply(&mut g, Add, &[s, z2]);
    g.set_outputs(&[s]).unwrap();
    let out = cse(&g);

    assert_eq!(
        names(&out),
        [
            "dot_general",
            "full",
            "broadcast_in_dim",
            "max",
            "mul",
            "add",
            "add"
        ],
        "{out}"
    );

    let inputs = [data(&[4, 8], 1), data(&[8, 16], 2)];

    let (e, a) = (g.run(&inputs).unwrap(), out.run(&inputs).unwrap());

    assert_eq!(e[0].to_vec::<f32>(), a[0].to_vec::<f32>());
}

#[test]
fn different_parameters_or_order_are_kept() {
    let mut g = Graph::new();
    let x = g.input(ty(&[4, 4]));
    let t = |p: Vec<usize>| Transpose { permutation: p };
    let a = apply(&mut g, t(vec![1, 0]), &[x]);
    let b = apply(&mut g, t(vec![0, 1]), &[x]);
    let c = apply(&mut g, Sub, &[a, b]);
    let d = apply(&mut g, Sub, &[b, a]);
    g.set_outputs(&[c, d]).unwrap();
    assert_eq!(names(&cse(&g)), names(&g));
}

#[test]
fn equal_collectives_are_kept() {
    let mut g = Graph::new();
    let x = g.input(ty(&[4]));

    let sum = || AllReduce {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };

    let a = apply(&mut g, sum(), &[x]);
    let b = apply(&mut g, sum(), &[x]);
    let c = apply(&mut g, Add, &[a, b]);
    g.set_outputs(&[c]).unwrap();

    assert_eq!(names(&cse(&g)), ["all_reduce", "all_reduce", "add"]);
}

fn same_values(g: &Graph, simplified: &Graph, inputs: &[crate::Tensor]) {
    let want = g.run(inputs).unwrap();
    let got = simplified.run(inputs).unwrap();

    for (w, g) in want.iter().zip(&got) {
        assert_eq!(w.to_vec::<f32>(), g.to_vec::<f32>());
    }
}

fn full(shape: &[usize], value: f64) -> Primitive {
    Full {
        shape: shape.to_vec(),
        fill_value: Scalar::Float(value),
        dtype: DType::F32,
    }
}

#[test]
fn algebraic_simplification() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2, 3]));
    let one = apply(&mut g, full(&[2, 3], 1.0), &[]);
    let zero = apply(&mut g, full(&[2, 3], 0.0), &[]);
    let a = apply(&mut g, Mul, &[x, one]);
    let a = apply(&mut g, Mul, &[one, a]);
    let a = apply(&mut g, Div, &[a, one]);
    let a = apply(&mut g, Add, &[a, zero]);
    let a = apply(&mut g, Add, &[zero, a]);
    let a = apply(&mut g, Sub, &[a, zero]);
    let a = apply(&mut g, Neg, &[a]);
    let a = apply(&mut g, Neg, &[a]);
    let p = apply(&mut g, Lt, &[a, x]);
    let a = apply(&mut g, Select, &[p, a, a]);

    let a = apply(
        &mut g,
        Cast {
            new_dtype: DType::F32,
        },
        &[a],
    );

    let r = apply(
        &mut g,
        Reshape {
            new_sizes: vec![3, 2],
        },
        &[a],
    );

    let r = apply(&mut g, Reshape { new_sizes: vec![6] }, &[r]);

    let t = apply(
        &mut g,
        Transpose {
            permutation: vec![1, 0],
        },
        &[a],
    );

    let t = apply(
        &mut g,
        Transpose {
            permutation: vec![1, 0],
        },
        &[t],
    );

    let inner = BroadcastInDim {
        shape: vec![4, 2, 3],
        broadcast_dimensions: vec![1, 2],
    };

    let b = apply(&mut g, inner, &[x]);

    let outer = BroadcastInDim {
        shape: vec![5, 4, 2, 3],
        broadcast_dimensions: vec![1, 2, 3],
    };

    let b = apply(&mut g, outer, &[b]);
    g.set_outputs(&[r, t, b]).unwrap();
    let simplified = simplified(&g, false);

    assert_eq!(
        names(&simplified),
        ["reshape", "broadcast_in_dim"],
        "{simplified}"
    );

    same_values(&g, &simplified, &[data(&[2, 3], 1)]);
}

#[test]
fn whole_updates_are_their_update() {
    let build = |rows: usize| {
        let mut g = Graph::new();
        let x = g.input(ty(&[rows, 3]));
        let zeros = apply(&mut g, full(&[4, 3], 0.0), &[]);

        let start = apply(
            &mut g,
            Full {
                shape: vec![],
                fill_value: Scalar::Int(1),
                dtype: DType::I32,
            },
            &[],
        );

        let u = apply(&mut g, DynamicUpdateSlice, &[zeros, x, start, start]);
        g.set_outputs(&[u]).unwrap();
        g
    };

    let whole = build(4);
    let folded = simplified(&whole, false);
    assert_eq!(names(&folded), Vec::<&str>::new(), "{folded}");
    same_values(&whole, &folded, &[data(&[4, 3], 1)]);

    let part = build(2);
    let kept = simplified(&part, false);
    assert!(names(&kept).contains(&"dynamic_update_slice"), "{kept}");
}

#[test]
fn transposes_of_dots_swap_their_operands() {
    let build = |read_twice: bool| {
        let mut g = Graph::new();
        let a = g.input(ty(&[4, 6]));
        let b = g.input(ty(&[6, 5]));
        let d = apply(&mut g, matmul(), &[a, b]);

        let t = apply(
            &mut g,
            Transpose {
                permutation: vec![1, 0],
            },
            &[d],
        );

        let outputs = if read_twice { vec![t, d] } else { vec![t] };
        g.set_outputs(&outputs).unwrap();
        g
    };

    let inputs = [data(&[4, 6], 1), data(&[6, 5], 2)];
    let g = build(false);
    let swapped = simplified(&g, true);
    assert_eq!(names(&swapped), ["dot_general"], "{swapped}");
    same_values(&g, &swapped, &inputs);

    assert_eq!(names(&simplified(&g, false)), ["dot_general", "transpose"]);

    let twice = simplified(&build(true), true);
    assert_eq!(names(&twice), ["dot_general", "transpose"], "{twice}");
}

#[test]
fn rounding_casts_fold_into_their_dots() {
    let build = |reshaped: bool, read_twice: bool| {
        let mut g = Graph::new();
        let a = g.input(TensorType::new(DType::BF16, &[4, 6]));
        let b = g.input(TensorType::new(DType::BF16, &[6, 5]));
        let mut d = apply(&mut g, matmul(), &[a, b]);
        let product = d;

        if reshaped {
            d = apply(
                &mut g,
                Reshape {
                    new_sizes: vec![20],
                },
                &[d],
            );
        }

        let new_dtype = DType::BF16;
        let c = apply(&mut g, Cast { new_dtype }, &[d]);
        let outputs = if read_twice {
            vec![c, product]
        } else {
            vec![c]
        };
        g.set_outputs(&outputs).unwrap();
        g
    };

    for reshaped in [false, true] {
        let g = build(reshaped, false);
        let folded = simplified(&g, true);
        let dot = &folded.nodes()[0];
        assert_eq!(folded.type_of(dot.output).dtype, DType::BF16, "{folded}");
        assert_eq!(names(&folded).len(), 1 + usize::from(reshaped), "{folded}");

        let unfolded = simplified(&g, false);
        assert!(names(&unfolded).contains(&"cast"), "{unfolded}");
    }

    let twice = simplified(&build(false, true), true);
    assert_eq!(names(&twice), ["dot_general", "cast"], "{twice}");
}

#[test]
fn rearranges_move_past_elementwise_primitives() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2, 3]));
    let y = g.input(ty(&[2, 3]));
    let two = apply(&mut g, full(&[3, 2], 2.0), &[]);

    let t = Transpose {
        permutation: vec![1, 0],
    };

    let tx = apply(&mut g, t.clone(), &[x]);
    let ty_ = apply(&mut g, t, &[y]);
    let a = apply(&mut g, Add, &[tx, ty_]);
    let a = apply(&mut g, Mul, &[a, two]);
    let a = apply(&mut g, Exp, &[a]);
    g.set_outputs(&[a]).unwrap();
    let moved = simplified(&g, true);

    assert_eq!(
        names(&moved),
        ["add", "full", "mul", "exp", "transpose"],
        "{moved}"
    );

    same_values(&g, &moved, &[data(&[2, 3], 1), data(&[2, 3], 2)]);

    assert_eq!(
        names(&simplified(&g, false)),
        ["full", "transpose", "transpose", "add", "mul", "exp"]
    );
}

#[test]
fn casts_move_past_layout_primitives() {
    let cast = |dtype| Cast { new_dtype: dtype };

    let widened = |g: &mut Graph| {
        let x = g.input(ty(&[2, 3]));
        let b = apply(g, cast(DType::BF16), &[x]);
        apply(g, cast(DType::F32), &[b])
    };

    let inputs = [data(&[2, 3], 1)];
    let mut g = Graph::new();
    let w = widened(&mut g);
    let r = apply(&mut g, Reshape { new_sizes: vec![6] }, &[w]);
    g.set_outputs(&[r]).unwrap();
    let moved = simplified(&g, true);
    assert_eq!(names(&moved), ["cast", "reshape", "cast"], "{moved}");
    same_values(&g, &moved, &inputs);
    let mut g = Graph::new();
    let y = g.input(ty(&[2, 3]));

    let t = Transpose {
        permutation: vec![1, 0],
    };

    let t = apply(&mut g, t, &[y]);

    let slice = Slice {
        start_indices: vec![0, 0],
        limit_indices: vec![2, 2],
        view: false,
    };

    let s = apply(&mut g, slice, &[t]);
    let n = apply(&mut g, cast(DType::BF16), &[s]);
    let o = apply(&mut g, cast(DType::F32), &[n]);
    g.set_outputs(&[o]).unwrap();
    let moved = simplified(&g, true);

    assert_eq!(
        names(&moved),
        ["cast", "transpose", "slice", "cast"],
        "{moved}"
    );

    same_values(&g, &moved, &inputs);

    // 1.0 is exact in bf16, so the widening cast can move past the concat; 0.1 isn't.
    for (value, want) in [
        (1.0, vec!["cast", "full", "concatenate", "cast"]),
        (0.1, vec!["cast", "cast", "full", "concatenate"]),
    ] {
        let mut g = Graph::new();
        let w = widened(&mut g);
        let c = apply(&mut g, full(&[2, 3], value), &[]);

        let cat = apply(
            &mut g,
            Concatenate {
                dimension: 0,
                in_place: false,
            },
            &[w, c],
        );

        g.set_outputs(&[cat]).unwrap();
        let moved = simplified(&g, true);
        assert_eq!(names(&moved), want, "{moved}");
        same_values(&g, &moved, &inputs);
    }
}

fn to_host_graph() -> Graph {
    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let three = apply(&mut g, full(&[2], 3.0), &[]);
    let y = apply(&mut g, Mul, &[x, three]);
    let h = apply(&mut g, ToHost, &[y]);
    let h = apply(&mut g, DeviceWait, &[h]);
    let two = apply(&mut g, full(&[2], 2.0), &[]);
    let z = apply(&mut g, Mul, &[h, two]);
    g.set_outputs(&[z]).unwrap();
    g
}

#[test]
fn host_values_run_in_a_host_stage() {
    let device = match crate::device::mps::MPS.is_available() {
        true => crate::Device::Mps(0),
        false => crate::Device::Meta(0),
    };

    let plan = super::compile(&to_host_graph(), device).unwrap();
    let staged = plan.staged().expect("a staged plan");
    let hosts: Vec<bool> = staged.stages.iter().map(|s| s.host).collect();
    assert_eq!(hosts, [false, true]);

    assert_eq!(
        staged.stages[1].inputs,
        [crate::graph_compiler::Source::ToHost(0, 0)]
    );

    if device == crate::Device::Mps(0) {
        let x = crate::Tensor::from_slice(&[1.0f32, 2.0], DType::F32).to(device);
        let out = plan.run(&[x]).unwrap();
        assert_eq!(out[0].device(), crate::Device::Cpu(0));
        assert_eq!(out[0].to_vec::<f32>(), [6.0, 12.0]);
    }
}

#[test]
fn host_stages_wait_for_copies_at_their_first_reader() {
    let device = match crate::device::mps::MPS.is_available() {
        true => crate::Device::Mps(0),
        false => crate::Device::Meta(0),
    };

    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let three = apply(&mut g, full(&[2], 3.0), &[]);
    let y = apply(&mut g, Mul, &[x, three]);
    let h = apply(&mut g, ToHost, &[y]);
    let h = apply(&mut g, DeviceWait, &[h]);

    let iota = Iota {
        dtype: DType::F32,
        shape: vec![2],
        dimension: 0,
    };

    let i = apply(&mut g, iota, &[]);
    let two = apply(&mut g, full(&[2], 2.0), &[]);
    let c = apply(&mut g, Mul, &[i, two]);
    let z = apply(&mut g, Add, &[h, c]);
    g.set_outputs(&[z]).unwrap();

    let plan = super::compile(&g, device).unwrap();
    let staged = plan.staged().expect("a staged plan");
    let host = &staged.stages[1].plan;
    let names: Vec<&str> = host.steps().iter().map(|s| s.primitive.name()).collect();
    let at = |name: &str| names.iter().position(|&n| n == name).unwrap();

    assert!(at("iota") < at("device_wait"), "{names:?}");
    assert!(at("device_wait") < at("add"), "{names:?}");

    if device == crate::Device::Mps(0) {
        let x = crate::Tensor::from_slice(&[1.0f32, 2.0], DType::F32).to(device);
        let out = plan.run(&[x]).unwrap();
        assert_eq!(out[0].to_vec::<f32>(), [3.0, 8.0]);
    }
}

#[test]
fn pair_swaps_become_swap_pairs() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2, 8]));

    let pairs = Reshape {
        new_sizes: vec![2, 4, 2],
    };

    let p = apply(&mut g, pairs, &[x]);

    let slice = |from: usize| Slice {
        start_indices: vec![0, 0, from],
        limit_indices: vec![2, 4, from + 1],
        view: false,
    };

    let odd = apply(&mut g, slice(1), &[p]);
    let even = apply(&mut g, slice(0), &[p]);

    let concat = |inputs| Concatenate {
        dimension: inputs,
        in_place: false,
    };

    let swapped = apply(&mut g, concat(2), &[odd, even]);
    let kept = apply(&mut g, concat(2), &[even, odd]);
    g.set_outputs(&[swapped, kept]).unwrap();

    let rewritten = super::passes::swap_pairs::swapped(&g).expect("a pair swap");
    let names: Vec<&str> = rewritten
        .nodes()
        .iter()
        .map(|n| n.primitive.name())
        .collect();
    assert_eq!(
        names
            .iter()
            .filter(|&&n| n == pass_name::SWAP_PAIRS)
            .count(),
        1,
        "{names:?}"
    );
    assert_eq!(
        names.iter().filter(|&&n| n == "concatenate").count(),
        1,
        "{names:?}"
    );

    let input = [data(&[2, 8], 1)];
    let (want, got) = (g.run(&input).unwrap(), rewritten.run(&input).unwrap());

    for (w, r) in want.iter().zip(&got) {
        assert_eq!(w.to_vec::<f32>(), r.to_vec::<f32>());
    }
}

#[test]
fn half_swaps_become_swap_pairs_of_half_the_width() {
    let build = |d: usize, negated: bool| {
        let mut g = Graph::new();
        let x = g.input(ty(&[3, 2, d]));

        let half = |g: &mut Graph, from: usize| {
            apply(
                g,
                Slice {
                    start_indices: vec![0, 0, from],
                    limit_indices: vec![3, 2, from + d / 2],
                    view: false,
                },
                &[x],
            )
        };

        let high = half(&mut g, d / 2);
        let high = if negated {
            apply(&mut g, Neg, &[high])
        } else {
            high
        };
        let low = half(&mut g, 0);

        let swapped = apply(
            &mut g,
            Concatenate {
                dimension: 2,
                in_place: false,
            },
            &[high, low],
        );

        g.set_outputs(&[swapped]).unwrap();
        g
    };

    for (d, negated) in [(8, false), (8, true), (128, true)] {
        let g = build(d, negated);
        let rewritten = super::passes::swap_pairs::swapped(&g).expect("a half swap");
        let names = names(&rewritten);
        assert!(
            names.contains(&pass_name::SWAP_PAIRS) && !names.contains(&"concatenate"),
            "{rewritten}"
        );
        assert!(
            rewritten
                .to_string()
                .contains(&format!("distance={}", d / 2)),
            "{rewritten}"
        );

        let input = [data(&[3, 2, d], 1)];
        let want = g.run(&input).unwrap();
        let got = rewritten.run(&input).unwrap();
        assert_eq!(want[0].to_vec::<f32>(), got[0].to_vec::<f32>());
    }

    assert!(super::passes::swap_pairs::swapped(&build(12, false)).is_none());
}

#[test]
fn values_copied_back_at_once_pass_through_a_host_stage() {
    let device = match crate::device::mps::MPS.is_available() {
        true => crate::Device::Mps(0),
        false => crate::Device::Meta(0),
    };

    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let three = apply(&mut g, full(&[2], 3.0), &[]);
    let y = apply(&mut g, Mul, &[x, three]);
    let h = apply(&mut g, ToHost, &[y]);
    let h = apply(&mut g, DeviceWait, &[h]);
    let d = apply(&mut g, ToDevice, &[h]);
    let d = apply(&mut g, DeviceWait, &[d]);
    let two = apply(&mut g, full(&[2], 2.0), &[]);
    let z = apply(&mut g, Mul, &[d, two]);
    g.set_outputs(&[z]).unwrap();
    let plan = super::compile(&g, device).unwrap();
    let staged = plan.staged().expect("a staged plan");
    let hosts: Vec<bool> = staged.stages.iter().map(|s| s.host).collect();
    assert_eq!(hosts, [false, true, false]);

    assert_eq!(
        staged.stages[2].inputs,
        [crate::graph_compiler::Source::ToDevice(1, 0)]
    );

    if device == crate::Device::Mps(0) {
        let x = crate::Tensor::from_slice(&[1.0f32, 2.0], DType::F32).to(device);
        let out = plan.run(&[x]).unwrap();
        assert_eq!(out[0].device(), crate::Device::Mps(0));
        assert_eq!(out[0].to_vec::<f32>(), [6.0, 12.0]);
    }
}

#[test]
fn programs_without_host_values_are_one_plan() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let d = apply(&mut g, ToDevice, &[x]);
    let d = apply(&mut g, DeviceWait, &[d]);
    let y = apply(&mut g, Mul, &[d, x]);
    g.set_outputs(&[y]).unwrap();
    let plan = super::compile(&g, crate::Device::Meta(0)).unwrap();
    assert!(plan.staged().is_none());
    let steps: Vec<_> = plan.steps().iter().map(|s| s.primitive.name()).collect();
    assert_eq!(steps, ["mul"]);
}

#[test]
fn staged_programs_compute_the_graphs_values() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let y = apply(&mut g, Add, &[x, x]);
    let [hx, hy] = [x, y].map(|v| {
        let copy = apply(&mut g, ToHost, &[v]);
        apply(&mut g, DeviceWait, &[copy])
    });
    let sum = apply(&mut g, Mul, &[hx, hy]);
    let back = apply(&mut g, ToDevice, &[sum]);
    let back = apply(&mut g, DeviceWait, &[back]);
    let z = apply(&mut g, Add, &[back, x]);
    g.set_outputs(&[z, hy, sum]).unwrap();

    let device = crate::Device::Cpu(0);
    let options = super::Options::default();
    let plan: Box<dyn crate::plan::Plan> = Box::new(
        super::stages::compile(&g, device, &options)
            .unwrap()
            .unwrap(),
    );
    let inputs = [data(&[2], 1)];
    let (want, got) = (g.run(&inputs).unwrap(), plan.run(&inputs).unwrap());

    for (w, r) in want.iter().zip(&got) {
        assert_eq!(w.to_vec::<f32>(), r.to_vec::<f32>());
    }
}

#[test]
fn returned_copies_are_not_waited_for() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let three = apply(&mut g, full(&[2], 3.0), &[]);
    let (y, z) = (
        apply(&mut g, Mul, &[x, three]),
        apply(&mut g, Add, &[x, three]),
    );
    let [y, z] = [y, z].map(|v| {
        let copy = apply(&mut g, ToHost, &[v]);
        apply(&mut g, DeviceWait, &[copy])
    });
    let doubled = apply(&mut g, Add, &[z, z]);
    g.set_outputs(&[y, doubled]).unwrap();

    let plan = super::compile(&g, crate::Device::Meta(0)).unwrap();
    let staged = plan.staged().expect("a staged plan");
    assert!(matches!(
        staged.outputs[0],
        crate::graph_compiler::Source::ToHost(0, _)
    ));
    let steps = staged.stages[1].plan.steps();
    let names: Vec<&str> = steps.iter().map(|s| s.primitive.name()).collect();
    assert_eq!(names, ["device_wait", "add"]);

    // With nothing on the host reading a copy there is no host stage at all.
    g.set_outputs(&[y]).unwrap();
    let plan = super::compile(&g, crate::Device::Meta(0)).unwrap();
    let hosts: Vec<bool> = plan
        .staged()
        .unwrap()
        .stages
        .iter()
        .map(|s| s.host)
        .collect();
    assert_eq!(hosts, [false]);
}

#[test]
fn copies_read_without_a_wait_raise() {
    for back in [false, true] {
        let mut g = Graph::new();
        let x = g.input(ty(&[2]));
        let h = apply(&mut g, ToHost, &[x]);
        let y = apply(&mut g, if back { ToDevice } else { Exp }, &[h]);
        g.set_outputs(&[y]).unwrap();
        let error = super::compile(&g, crate::Device::Meta(0)).unwrap_err();
        assert!(error.contains("device_wait"), "{error}");
    }
}

#[test]
fn ops_on_host_and_device_values_raise() {
    let mut g = Graph::new();
    let x = g.input(ty(&[2]));
    let h = apply(&mut g, ToHost, &[x]);
    let y = apply(&mut g, Add, &[h, x]);
    g.set_outputs(&[y]).unwrap();
    let error = super::compile(&g, crate::Device::Meta(0)).unwrap_err();

    assert!(
        error.contains("Expected all tensors to be on the same device"),
        "{error}"
    );
}

#[test]
#[cfg_attr(miri, ignore = "file I/O, which Miri isolates")]
fn a_device_runs_its_passes_in_order_and_dumps_each() {
    use super::device::Cpu;
    use super::device::DeviceModule;
    use super::pass_container::Passes;
    use super::{CompilerConfig, Options};

    let mut g = Graph::new();
    let x = g.input(ty(&[4]));
    let y = apply(&mut g, Exp, &[x]);
    let z = apply(&mut g, Exp, &[x]);
    let s = apply(&mut g, Add, &[y, z]);
    g.set_outputs(&[s]).unwrap();
    let dir = std::env::temp_dir().join(format!("lumen-passes-{}", std::process::id()));

    let options = Options {
        config: CompilerConfig {
            dump_to: Some(dir.to_string_lossy().into_owned()),
            ..CompilerConfig::default()
        },
        ..Options::default()
    };

    let mut module = DeviceModule::<Cpu>::new(&g, &options);
    Cpu::run(&mut module).unwrap();

    assert_eq!(
        names(&module.graph).iter().filter(|&&n| n == "exp").count(),
        1
    );

    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();

    files.sort();
    let steps: Vec<&str> = files.iter().map(|f| f.split_once('.').unwrap().1).collect();

    assert_eq!(
        steps,
        [
            "cpu.00.input.txt",
            "cpu.01.cse.txt",
            "cpu.02.fsdp.txt",
            "cpu.03.simplify.txt",
            "cpu.04.unsupported.txt",
            "cpu.05.row_picks.txt",
            "cpu.06.take_along_axis.txt",
            "cpu.07.fold_dot_reshapes.txt",
            "cpu.08.simplify.txt",
            "cpu.09.swap_pairs.txt",
            "cpu.10.sink_reshapes.txt",
            "cpu.11.dot_strength.txt",
            "cpu.12.split_k.txt",
            "cpu.13.canonicalize_dots.txt",
            "cpu.14.layout_assignment.txt",
            "cpu.15.place_views.txt",
            "cpu.16.alone.txt",
            "cpu.17.concats.txt"
        ]
    );

    let last = std::fs::read_to_string(dir.join(files.last().unwrap())).unwrap();
    assert_eq!(last, module.graph.to_string());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cuda_runs_the_shared_gpu_pass_container() {
    use super::Options;
    use super::device::{Cuda, DeviceModule};
    use super::pass_container::Passes;

    let mut graph = Graph::new();
    let x = graph.input(ty(&[4]));
    let exp = apply(&mut graph, Exp, &[x]);
    let square = apply(&mut graph, Mul, &[exp, exp]);
    graph.set_outputs(&[square]).unwrap();

    let options = Options::default();
    let mut module = DeviceModule::<Cuda>::new(&graph, &options);
    Cuda::run(&mut module).unwrap();

    assert!(
        module
            .graph
            .nodes()
            .iter()
            .any(|node| matches!(node.primitive, Primitive::Fusion { .. }))
    );
}

#[test]
fn attention_strides_record_only_strided_operands() {
    use super::passes::attention_forward::Strides;
    let mut g = Graph::new();
    let a = g.input(ty(&[2, 3]));
    let b = g.input(ty(&[2, 3]));
    let sum = apply(&mut g, Add, &[a, b]);
    g.set_outputs(&[sum, a]).unwrap();

    let strides = Strides::of(
        &g,
        &[vec![3, 1], vec![1, 2]],
        &[(0, vec![3, 1]), (4, vec![3, 1])],
    );

    assert_eq!(strides.inputs, [(1, vec![1, 2])].into_iter().collect());

    assert_eq!(
        strides.outputs,
        [(1, (4, vec![3, 1]))].into_iter().collect()
    );

    assert_eq!(
        Strides::of(
            &g,
            &[vec![3, 1], vec![3, 1]],
            &[(0, vec![3, 1]), (0, vec![3, 1])]
        ),
        Strides::default()
    );
}

fn row_scaled_matmul(extra_output: bool) -> Graph {
    let mut g = Graph::new();
    let x = g.input(ty(&[8, 32]));
    let r = g.input(ty(&[8]));
    let w = g.input(TensorType::new(DType::BF16, &[32, 16]));

    let spread = BroadcastInDim {
        shape: vec![8, 32],
        broadcast_dimensions: vec![0],
    };

    let r = apply(&mut g, spread, &[r]);
    let scaled = apply(&mut g, Mul, &[x, r]);
    let rounded = apply(
        &mut g,
        Cast {
            new_dtype: DType::BF16,
        },
        &[scaled],
    );

    let dot = DotGeneral {
        lhs_contracting: vec![1],
        rhs_contracting: vec![0],
        lhs_batch: vec![],
        rhs_batch: vec![],
        accum_dtype: DType::F32,
        output_dtype: DType::BF16,
    };

    let y = apply(&mut g, dot, &[rounded, w]);
    let outputs = if extra_output {
        vec![y, rounded]
    } else {
        vec![y]
    };
    g.set_outputs(&outputs).unwrap();
    g
}

#[test]
fn row_scale_moves_past_its_matmul() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    let g = row_scaled_matmul(false);
    let out = rewritten::<Triton, _>(&g, LinearReordering { tile: None });
    let nodes = out.nodes();
    let dot = nodes
        .iter()
        .position(|n| n.primitive.name() == "dot_general")
        .unwrap();

    assert_eq!(out.type_of(nodes[dot].output).dtype, DType::F32, "{out}");
    assert!(!nodes[..dot].iter().any(|n| n.primitive == Mul), "{out}");
    assert_eq!(
        names(&out)[dot + 1..],
        ["broadcast_in_dim", "mul", "cast"],
        "{out}"
    );

    let inputs = [
        data(&[8, 32], 1),
        data(&[8], 2),
        data(&[32, 16], 3).to_dtype(DType::BF16).unwrap(),
    ];

    let values = |g: &Graph| {
        g.run(&inputs).unwrap()[0]
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
    };

    let (want, got) = (values(&g), values(&out));
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));

    for (w, v) in want.iter().zip(&got) {
        assert!((w - v).abs() <= scale * 2f32.powi(-6), "{w} {v}");
    }
}

#[test]
fn row_division_moves_past_its_matmul() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    let mut g = Graph::new();
    let x = g.input(ty(&[8, 32]));
    let rms = g.input(ty(&[8, 1]));
    let w = g.input(ty(&[32, 16]));

    let spread = BroadcastInDim {
        shape: vec![8, 32],
        broadcast_dimensions: vec![0, 1],
    };

    let rms = apply(&mut g, spread, &[rms]);
    let normalized = apply(&mut g, Div, &[x, rms]);
    let y = apply(&mut g, matmul(), &[normalized, w]);
    g.set_outputs(&[y]).unwrap();
    let out = rewritten::<Triton, _>(&g, LinearReordering { tile: None });

    assert_eq!(
        names(&out),
        ["dot_general", "broadcast_in_dim", "div"],
        "{out}"
    );

    let inputs = [data(&[8, 32], 1), data(&[8, 1], 2), data(&[32, 16], 3)];
    let want = g.run(&inputs).unwrap()[0].to_vec::<f32>();
    let got = out.run(&inputs).unwrap()[0].to_vec::<f32>();

    for (w, v) in want.iter().zip(&got) {
        assert!((w - v).abs() <= 1e-4 * w.abs().max(1.0), "{w} {v}");
    }
}

#[test]
fn shared_lhs_and_column_scales_stay() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    let g = row_scaled_matmul(true);
    assert_eq!(
        names(&rewritten::<Triton, _>(&g, LinearReordering { tile: None })),
        names(&g)
    );

    let mut g = Graph::new();
    let x = g.input(ty(&[8, 32]));
    let gamma = g.input(ty(&[32]));
    let w = g.input(ty(&[32, 16]));

    let spread = BroadcastInDim {
        shape: vec![8, 32],
        broadcast_dimensions: vec![1],
    };

    let gamma = apply(&mut g, spread, &[gamma]);
    let scaled = apply(&mut g, Mul, &[x, gamma]);
    let y = apply(&mut g, matmul(), &[scaled, w]);
    g.set_outputs(&[y]).unwrap();

    assert_eq!(
        names(&rewritten::<Triton, _>(&g, LinearReordering { tile: None })),
        names(&g)
    );
}

#[test]
fn column_scale_of_the_weight_moves_past_its_matmul() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    let mut g = Graph::new();
    let x = g.input(ty(&[8, 32]));
    let q = g.input(ty(&[32, 16]));
    let s = g.input(ty(&[16]));

    let spread = BroadcastInDim {
        shape: vec![32, 16],
        broadcast_dimensions: vec![1],
    };

    let s = apply(&mut g, spread, &[s]);
    let w = apply(&mut g, Mul, &[q, s]);
    let y = apply(&mut g, matmul(), &[x, w]);
    g.set_outputs(&[y]).unwrap();
    let out = rewritten::<Triton, _>(&g, LinearReordering { tile: None });

    assert_eq!(
        names(&out),
        ["dot_general", "broadcast_in_dim", "mul"],
        "{out}"
    );

    let inputs = [data(&[8, 32], 1), data(&[32, 16], 2), data(&[16], 3)];
    let want = g.run(&inputs).unwrap()[0].to_vec::<f32>();
    let got = out.run(&inputs).unwrap()[0].to_vec::<f32>();

    for (w, v) in want.iter().zip(&got) {
        assert!((w - v).abs() <= 1e-4 * w.abs().max(1.0), "{w} {v}");
    }
}

fn broadcast_factor(g: &mut Graph, full: &[usize], kept: &[usize], keepdim: bool) -> Var {
    let sizes: Vec<usize> = match keepdim {
        true => (0..full.len())
            .map(|a| if kept.contains(&a) { full[a] } else { 1 })
            .collect(),
        false => kept.iter().map(|&a| full[a]).collect(),
    };

    let f = g.input(ty(&sizes));

    let broadcast_dimensions = match keepdim {
        true => (0..full.len()).collect(),
        false => kept.to_vec(),
    };

    let spread = BroadcastInDim {
        shape: full.to_vec(),
        broadcast_dimensions,
    };

    apply(g, spread, &[f])
}

fn factored_matmul(
    xt: bool,
    wt: bool,
    keepdim: bool,
    row: bool,
    col: bool,
) -> (Graph, Vec<Vec<usize>>) {
    let mut g = Graph::new();
    let (xs, ws) = (
        if xt { [32, 8] } else { [8, 32] },
        if wt { [16, 32] } else { [32, 16] },
    );
    let (lc, rc) = (usize::from(!xt), usize::from(wt));
    let x = g.input(ty(&xs));
    let w = g.input(ty(&ws));

    let lhs = match row {
        true => {
            let r = broadcast_factor(&mut g, &xs, &[1 - lc], keepdim);
            apply(&mut g, Mul, &[x, r])
        }
        false => x,
    };

    let rhs = match col {
        true => {
            let s = broadcast_factor(&mut g, &ws, &[1 - rc], keepdim);
            apply(&mut g, Mul, &[s, w])
        }
        false => w,
    };

    let dot = DotGeneral {
        lhs_contracting: vec![lc],
        rhs_contracting: vec![rc],
        lhs_batch: vec![],
        rhs_batch: vec![],
        accum_dtype: DType::F32,
        output_dtype: DType::F32,
    };

    let y = apply(&mut g, dot, &[lhs, rhs]);
    g.set_outputs(&[y]).unwrap();
    let shapes = g
        .inputs()
        .iter()
        .map(|&v| g.type_of(v).shape.clone())
        .collect();
    (g, shapes)
}

fn assert_reordered(g: &Graph, out: &Graph, shapes: &[Vec<usize>], moved: usize, case: &str) {
    let nodes = out.nodes();
    let dot = nodes
        .iter()
        .position(|n| n.primitive.name() == "dot_general")
        .unwrap();

    assert!(
        !nodes[..dot].iter().any(|n| n.primitive == Mul),
        "{case}: {out}"
    );
    let after = nodes[dot..].iter().filter(|n| n.primitive == Mul).count();
    assert_eq!(after, moved, "{case}: {out}");

    let inputs: Vec<_> = shapes
        .iter()
        .zip(1..)
        .map(|(s, seed)| data(s, seed))
        .collect();

    let want = g.run(&inputs).unwrap()[0].to_vec::<f32>();
    let got = out.run(&inputs).unwrap()[0].to_vec::<f32>();

    for (w, v) in want.iter().zip(&got) {
        assert!((w - v).abs() <= 1e-4 * w.abs().max(1.0), "{case}: {w} {v}");
    }
}

#[test]
fn factors_move_past_their_matmul_in_every_layout() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    for (xt, wt) in [(false, false), (false, true), (true, false), (true, true)] {
        for keepdim in [false, true] {
            for (row, col) in [(true, false), (false, true), (true, true)] {
                let case = format!("xt {xt} wt {wt} keepdim {keepdim} row {row} col {col}");
                let (g, shapes) = factored_matmul(xt, wt, keepdim, row, col);
                let out = rewritten::<Triton, _>(&g, LinearReordering { tile: None });
                let moved = usize::from(row) + usize::from(col);
                assert_reordered(&g, &out, &shapes, moved, &case);
            }
        }
    }
}

#[test]
fn contracted_axis_factors_stay_in_every_layout() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    for (xt, wt) in [(false, false), (false, true), (true, false), (true, true)] {
        for side in 0..2 {
            let mut g = Graph::new();
            let (xs, ws) = (
                if xt { [32, 8] } else { [8, 32] },
                if wt { [16, 32] } else { [32, 16] },
            );
            let (lc, rc) = (usize::from(!xt), usize::from(wt));
            let mut operands = [g.input(ty(&xs)), g.input(ty(&ws))];
            let (shape, contracted) = if side == 0 { (xs, lc) } else { (ws, rc) };
            let f = broadcast_factor(&mut g, &shape, &[contracted], false);
            operands[side] = apply(&mut g, Mul, &[operands[side], f]);

            let dot = DotGeneral {
                lhs_contracting: vec![lc],
                rhs_contracting: vec![rc],
                lhs_batch: vec![],
                rhs_batch: vec![],
                accum_dtype: DType::F32,
                output_dtype: DType::F32,
            };

            let y = apply(&mut g, dot, &operands);
            g.set_outputs(&[y]).unwrap();

            let case = format!("xt {xt} wt {wt} side {side}");
            assert_eq!(
                names(&rewritten::<Triton, _>(&g, LinearReordering { tile: None })),
                names(&g),
                "{case}"
            );
        }
    }
}

#[test]
fn batched_rows_move_past_their_matmul() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    for wt in [false, true] {
        for keepdim in [false, true] {
            let mut g = Graph::new();
            let ws = if wt { [16, 32] } else { [32, 16] };
            let rc = usize::from(wt);
            let x = g.input(ty(&[2, 4, 32]));
            let w = g.input(ty(&ws));
            let r = broadcast_factor(&mut g, &[2, 4, 32], &[0, 1], keepdim);
            let s = broadcast_factor(&mut g, &ws, &[1 - rc], keepdim);
            let lhs = apply(&mut g, Mul, &[x, r]);
            let rhs = apply(&mut g, Mul, &[w, s]);

            let dot = DotGeneral {
                lhs_contracting: vec![2],
                rhs_contracting: vec![rc],
                lhs_batch: vec![],
                rhs_batch: vec![],
                accum_dtype: DType::F32,
                output_dtype: DType::F32,
            };

            let y = apply(&mut g, dot, &[lhs, rhs]);
            g.set_outputs(&[y]).unwrap();
            let shapes: Vec<_> = g
                .inputs()
                .iter()
                .map(|&v| g.type_of(v).shape.clone())
                .collect();
            let out = rewritten::<Triton, _>(&g, LinearReordering { tile: None });
            assert_reordered(&g, &out, &shapes, 2, &format!("wt {wt} keepdim {keepdim}"));
        }
    }
}

fn norm_scaled_matmul() -> Graph {
    let mut g = Graph::new();
    let x = g.input(ty(&[8, 128]));
    let w = g.input(ty(&[128, 16]));

    let squares = apply(&mut g, Mul, &[x, x]);

    let sum = ReduceSum {
        axes: vec![1],
        accum_dtype: DType::F32,
    };

    let sum = apply(&mut g, sum, &[squares]);
    let r = apply(&mut g, Unary(crate::graph::UnaryOp::Rsqrt), &[sum]);

    let spread = BroadcastInDim {
        shape: vec![8, 128],
        broadcast_dimensions: vec![0],
    };

    let r = apply(&mut g, spread, &[r]);
    let scaled = apply(&mut g, Mul, &[x, r]);
    let y = apply(&mut g, matmul(), &[scaled, w]);
    g.set_outputs(&[y]).unwrap();
    g
}

#[test]
fn reordering_moves_only_factors_of_cross_tile_reductions() {
    use super::pass_container::rewritten;
    use super::passes::linear_reordering::LinearReordering;
    use crate::codegen::devices::triton::Triton;

    let g = norm_scaled_matmul();
    let moved = |out: &Graph| names(out).ends_with(&["dot_general", "broadcast_in_dim", "mul"]);

    assert!(
        moved(&rewritten::<Triton, _>(
            &g,
            LinearReordering { tile: Some(64) }
        )),
        "{g}"
    );
    assert_eq!(
        names(&rewritten::<Triton, _>(
            &g,
            LinearReordering { tile: Some(256) }
        )),
        names(&g)
    );
    assert!(moved(&rewritten::<Triton, _>(
        &g,
        LinearReordering { tile: None }
    )));

    let (g, _) = factored_matmul(false, false, false, true, true);
    assert_eq!(
        names(&rewritten::<Triton, _>(
            &g,
            LinearReordering { tile: Some(64) }
        )),
        names(&g)
    );
    assert_ne!(
        names(&rewritten::<Triton, _>(&g, LinearReordering { tile: None })),
        names(&g)
    );
}

#[test]
fn preserve_precision_drops_forward_round_trips() {
    use super::pass_container::rewritten;
    use super::passes::preserve_precision::PreservePrecision;

    let mut g = Graph::new();
    let x = g.input(ty(&[4]));
    let y = g.input(TensorType::new(DType::BF16, &[4]));
    let bf16 = Cast {
        new_dtype: DType::BF16,
    };
    let f32 = Cast {
        new_dtype: DType::F32,
    };

    let narrowed = apply(&mut g, bf16.clone(), &[x]);
    let trip = apply(&mut g, f32.clone(), &[narrowed]);
    let forward = apply(&mut g, Exp, &[trip]);
    let widened = apply(&mut g, f32, &[y]);
    let exact = apply(&mut g, bf16, &[widened]);

    g.set_backward(true);
    let gradient = apply(&mut g, Mul, &[trip, trip]);
    let other = apply(&mut g, Neg, &[exact]);
    g.set_backward(false);

    g.set_outputs(&[forward, gradient, other]).unwrap();
    let out = rewritten::<super::device::Cpu, _>(&g, PreservePrecision);
    let nodes = out.nodes();
    let reads = |name: &str| nodes.iter().find(|n| n.primitive.name() == name).unwrap();

    assert_eq!(reads("exp").inputs, [out.inputs()[0]], "{out}");
    let mul = reads("mul");
    assert!(mul.backward, "{out}");
    assert_eq!(out.type_of(mul.inputs[0]).dtype, DType::F32, "{out}");
    assert_ne!(mul.inputs[0], out.inputs()[0], "{out}");
    assert_eq!(reads("neg").inputs, [out.inputs()[1]], "{out}");
    assert_eq!(
        nodes
            .iter()
            .filter(|n| n.primitive.name() == "cast")
            .count(),
        2,
        "{out}"
    );
}

#[test]
fn triton_gemv_rule_follows_mps() {
    use crate::codegen::dot_general::triton::gemv;

    let dot = |rhs_contracting: usize| Primitive::DotGeneral {
        lhs_contracting: vec![1],
        rhs_contracting: vec![rhs_contracting],
        lhs_batch: vec![],
        rhs_batch: vec![],
        accum_dtype: DType::F32,
        output_dtype: DType::BF16,
    };

    let ty = |shape: &[usize]| TensorType::new(DType::BF16, shape);

    assert!(gemv(&dot(1), &ty(&[1, 2048]), &ty(&[3072, 2048])));
    assert!(gemv(&dot(1), &ty(&[8, 2048]), &ty(&[3072, 2048])));
    assert!(!gemv(&dot(1), &ty(&[16, 2048]), &ty(&[3072, 2048])));
    assert!(!gemv(&dot(0), &ty(&[1, 2048]), &ty(&[2048, 3072])));
}

#[test]
fn devices_run_the_passes_they_list() {
    use super::device::{Cpu, Cuda, Tpu, Triton};
    use super::pass_container::Passes;

    let config = super::CompilerConfig::default();

    fn names<D: Passes>(config: &super::CompilerConfig) -> Vec<&'static str> {
        D::passes(config).iter().map(|p| p.name()).collect()
    }

    assert_eq!(
        names::<Cpu>(&config),
        [
            pass_name::CSE,
            pass_name::FSDP,
            pass_name::SIMPLIFY,
            pass_name::UNSUPPORTED,
            pass_name::ROW_PICKS,
            pass_name::TAKE_ALONG_AXIS,
            pass_name::FOLD_DOT_RESHAPES,
            pass_name::SIMPLIFY,
            pass_name::SWAP_PAIRS,
            pass_name::SINK_RESHAPES,
            pass_name::DOT_STRENGTH,
            pass_name::SPLIT_K,
            pass_name::CANONICALIZE_DOTS,
            pass_name::LAYOUT_ASSIGNMENT,
            pass_name::PLACE_VIEWS,
            pass_name::ALONE,
            pass_name::CONCATS,
        ]
    );
    assert_eq!(
        names::<Cuda>(&config),
        [
            pass_name::CSE,
            pass_name::FSDP,
            pass_name::SIMPLIFY,
            pass_name::UNSUPPORTED,
            pass_name::ROW_PICKS,
            pass_name::TAKE_ALONG_AXIS,
            pass_name::CHUNKED_CROSS_ENTROPY,
            pass_name::MERGE_DOTS_BACKWARD,
            pass_name::MERGE_DOTS,
            super::passes::attention_forward::FORWARD,
            super::passes::attention_backward::BACKWARD,
            pass_name::ATTENTION_LAYOUTS,
            pass_name::LINEAR_CROSS_ENTROPY,
            pass_name::FOLD_DOT_RESHAPES,
            pass_name::SIMPLIFY,
            pass_name::SWAP_PAIRS,
            pass_name::SINK_RESHAPES,
            pass_name::DOT_STRENGTH,
            pass_name::SPLIT_K,
            pass_name::CANONICALIZE_DOTS,
            pass_name::DYNAMIC_UPDATE_SLICES,
            pass_name::NORMALIZATION_DIAMONDS,
            pass_name::GATHER_ROWS,
            pass_name::FUSE_DOTS,
            pass_name::PLACE_CONCATS,
            pass_name::FUSION,
            pass_name::DOT_ROWS,
            pass_name::LAYOUT_ASSIGNMENT,
            pass_name::PLACE_VIEWS,
            pass_name::ALONE,
            pass_name::CONCATS,
            pass_name::HORIZONTAL_FUSION,
        ]
    );

    assert_eq!(
        names::<Triton>(&config),
        [
            pass_name::CSE,
            pass_name::FSDP,
            pass_name::SIMPLIFY,
            pass_name::UNSUPPORTED,
            pass_name::ROW_PICKS,
            pass_name::TAKE_ALONG_AXIS,
            pass_name::CHUNKED_CROSS_ENTROPY,
            pass_name::MERGE_DOTS_BACKWARD,
            pass_name::MERGE_DOTS,
            super::passes::attention_forward::FORWARD,
            super::passes::attention_backward::BACKWARD,
            pass_name::ATTENTION_LAYOUTS,
            pass_name::LINEAR_CROSS_ENTROPY,
            pass_name::FOLD_DOT_RESHAPES,
            pass_name::SIMPLIFY,
            pass_name::SWAP_PAIRS,
            pass_name::SINK_RESHAPES,
            pass_name::DOT_STRENGTH,
            pass_name::SPLIT_K,
            pass_name::CANONICALIZE_DOTS,
            pass_name::DYNAMIC_UPDATE_SLICES,
            pass_name::NORMALIZATION_DIAMONDS,
            pass_name::GATHER_ROWS,
            pass_name::FUSE_DOTS,
            pass_name::PLACE_CONCATS,
            pass_name::FUSION,
            pass_name::DOT_ROWS,
            pass_name::LAYOUT_ASSIGNMENT,
            pass_name::PLACE_VIEWS,
            pass_name::ALONE,
            pass_name::CONCATS,
            pass_name::HORIZONTAL_FUSION,
        ]
    );

    assert_eq!(
        names::<Tpu>(&config),
        [
            pass_name::CSE,
            pass_name::FSDP,
            pass_name::SIMPLIFY,
            pass_name::UNSUPPORTED,
            pass_name::ROW_PICKS,
            pass_name::TAKE_ALONG_AXIS,
            pass_name::MERGE_DOTS_BACKWARD,
            super::passes::attention_forward::FORWARD,
            super::passes::attention_backward::BACKWARD,
            pass_name::ATTENTION_LAYOUTS,
            pass_name::FOLD_DOT_RESHAPES,
            pass_name::SIMPLIFY,
            pass_name::SWAP_PAIRS,
            pass_name::SINK_RESHAPES,
            pass_name::DOT_STRENGTH,
            pass_name::SPLIT_K,
            pass_name::MERGE_DOTS,
            pass_name::CANONICALIZE_DOTS,
            pass_name::DYNAMIC_UPDATE_SLICES,
            pass_name::NORMALIZATION_DIAMONDS,
            pass_name::GATHER_ROWS,
            pass_name::FUSE_DOTS,
            pass_name::PLACE_CONCATS,
            pass_name::FUSION,
            pass_name::DOT_ROWS,
            pass_name::LAYOUT_ASSIGNMENT,
            pass_name::PLACE_VIEWS,
            pass_name::ALONE,
            pass_name::CONCATS,
            pass_name::HORIZONTAL_FUSION,
        ]
    );
}

#[test]
fn overlap_prefetches_all_gather_before_compute() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[4, 8]));
    let p1 = g.input(ty(&[4, 8]));
    let x = g.input(ty(&[2, 4, 8]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let c0 = apply(&mut g, Primitive::Add, &[x, w0]);
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let c1 = apply(&mut g, Primitive::Mul, &[c0, w1]);
    g.set_outputs(&[c1]).unwrap();

    let order = super::schedule::overlap(&g);
    let scheduled = g.reordered(&order);
    let pos = |v: Var| {
        scheduled
            .nodes()
            .iter()
            .position(|n| n.output == v)
            .unwrap()
    };

    // Both AllGathers launch before c0; each DeviceWait stays right before its consumer.
    assert!(pos(g1) < pos(c0), "{scheduled}");
    assert!(pos(g0) < pos(w0) && pos(w0) < pos(c0), "{scheduled}");
    assert!(pos(c0) < pos(w1) && pos(w1) < pos(c1), "{scheduled}");
}

#[test]
fn overlap_prioritizes_earliest_collective_deps() {
    let mut g = Graph::new();
    let x = g.input(ty(&[8]));
    let y = g.input(ty(&[8]));
    // Late node appears earlier in program order but feeds the second collective.
    let late = apply(&mut g, Primitive::Neg, &[x]);
    let early = apply(&mut g, Primitive::Exp, &[y]);
    let ar = Primitive::AllReduce {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };
    let c0 = apply(&mut g, ar.clone(), &[early]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[c0]);
    let c1 = apply(&mut g, ar, &[late]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[c1]);
    g.set_outputs(&[w0, w1]).unwrap();

    let scheduled = g.reordered(&super::schedule::overlap(&g));
    let pos = |v: Var| {
        scheduled
            .nodes()
            .iter()
            .position(|n| n.output == v)
            .unwrap()
    };
    assert!(pos(early) < pos(c0) && pos(c0) < pos(late), "{scheduled}");
}

#[test]
fn fsdp_deduplicates_repeated_all_gather_chains() {
    let mut g = Graph::new();
    let p = g.input(ty(&[4, 8]));
    let x = g.input(ty(&[8, 8]));

    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let r1 = apply(
        &mut g,
        Primitive::Reshape {
            new_sizes: vec![8, 8],
        },
        &[w1],
    );
    let s1 = apply(
        &mut g,
        Primitive::Slice {
            start_indices: vec![0, 0],
            limit_indices: vec![8, 8],
            view: false,
        },
        &[r1],
    );

    let g2 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p]);
    let w2 = apply(&mut g, Primitive::DeviceWait, &[g2]);
    let r2 = apply(
        &mut g,
        Primitive::Reshape {
            new_sizes: vec![8, 8],
        },
        &[w2],
    );
    let s2 = apply(
        &mut g,
        Primitive::Slice {
            start_indices: vec![0, 0],
            limit_indices: vec![8, 8],
            view: false,
        },
        &[r2],
    );

    let y1 = apply(&mut g, Primitive::Add, &[s1, x]);
    let y2 = apply(&mut g, Primitive::Mul, &[s2, x]);
    let y = apply(&mut g, Primitive::Add, &[y1, y2]);
    g.set_outputs(&[y]).unwrap();

    let deduped = super::passes::fsdp::deduplicate_unshard_chains(&g).expect("deduplicated");

    let count = |pred: fn(&Primitive) -> bool| {
        deduped
            .nodes()
            .iter()
            .filter(|n| pred(&n.primitive))
            .count()
    };

    assert_eq!(count(|p| matches!(p, Primitive::AllGather { .. })), 1);
    assert_eq!(count(|p| matches!(p, Primitive::DeviceWait)), 1);
    assert_eq!(count(|p| matches!(p, Primitive::Reshape { .. })), 1);
    assert_eq!(count(|p| matches!(p, Primitive::Slice { .. })), 1);
}

#[test]
fn fsdp_keeps_distinct_rank_groups_and_inputs_separate() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[4, 8]));
    let p1 = g.input(ty(&[4, 8]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 2] }, &[p0]);
    let g2 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p1]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let w2 = apply(&mut g, Primitive::DeviceWait, &[g2]);
    g.set_outputs(&[w0, w1, w2]).unwrap();

    assert!(super::passes::fsdp::deduplicate_unshard_chains(&g).is_none());
}

#[test]
fn fsdp_buckets_adjacent_all_gathers() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[4, 8]));
    let p1 = g.input(ty(&[2, 6]));
    let p2 = g.input(ty(&[3, 4]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let g2 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p2]);
    let w2 = apply(&mut g, Primitive::DeviceWait, &[g2]);
    g.set_outputs(&[w0, w1, w2]).unwrap();

    let bucketed = super::passes::fsdp::bucket_collectives(
        &g,
        super::passes::fsdp::MAX_BUCKET_BYTES,
        super::passes::fsdp::MAX_BUCKET_BYTES,
    )
    .expect("bucketed");

    let count = |pred: fn(&Primitive) -> bool| {
        bucketed
            .nodes()
            .iter()
            .filter(|n| pred(&n.primitive))
            .count()
    };

    assert_eq!(count(|p| matches!(p, Primitive::AllGather { .. })), 1);
    assert_eq!(count(|p| matches!(p, Primitive::DeviceWait)), 1);
    assert_eq!(count(|p| matches!(p, Primitive::Concatenate { .. })), 1);
    assert_eq!(count(|p| matches!(p, Primitive::Slice { .. })), 3);

    let out_shapes: Vec<Vec<usize>> = bucketed
        .outputs()
        .iter()
        .map(|&v| bucketed.type_of(v).shape.clone())
        .collect();

    assert_eq!(
        out_shapes,
        vec![vec![2, 4, 8], vec![2, 2, 6], vec![2, 3, 4]]
    );
}

#[test]
fn fsdp_buckets_adjacent_reduce_scatters() {
    let mut g = Graph::new();
    let x0 = g.input(ty(&[2, 4, 8]));
    let x1 = g.input(ty(&[2, 3, 6]));

    let rs = Primitive::ReduceScatter {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };

    let r0 = apply(&mut g, rs.clone(), &[x0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[r0]);
    let r1 = apply(&mut g, rs, &[x1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[r1]);
    g.set_outputs(&[w0, w1]).unwrap();

    let bucketed = super::passes::fsdp::bucket_collectives(
        &g,
        super::passes::fsdp::MAX_BUCKET_BYTES,
        super::passes::fsdp::MAX_BUCKET_BYTES,
    )
    .expect("bucketed");

    let count = |pred: fn(&Primitive) -> bool| {
        bucketed
            .nodes()
            .iter()
            .filter(|n| pred(&n.primitive))
            .count()
    };

    assert_eq!(count(|p| matches!(p, Primitive::ReduceScatter { .. })), 1);
    assert_eq!(count(|p| matches!(p, Primitive::DeviceWait)), 1);
    assert_eq!(count(|p| matches!(p, Primitive::Concatenate { .. })), 1);
    assert_eq!(count(|p| matches!(p, Primitive::Slice { .. })), 2);

    let out_shapes: Vec<Vec<usize>> = bucketed
        .outputs()
        .iter()
        .map(|&v| bucketed.type_of(v).shape.clone())
        .collect();

    assert_eq!(out_shapes, vec![vec![4, 8], vec![3, 6]]);
}

#[test]
fn fsdp_bucket_respects_limit_and_group_and_dtype() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[16]));
    let p1 = g.input(ty(&[16]));
    let p2 = g.input(ty(&[16]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let g2 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p2]);
    let w2 = apply(&mut g, Primitive::DeviceWait, &[g2]);
    g.set_outputs(&[w0, w1, w2]).unwrap();

    // Limit fits 2 tensors (128 bytes) but not 3 (192 bytes): produces 1 bucket + 1 lone gather.
    let bucketed = super::passes::fsdp::bucket_collectives(&g, 128, 128).expect("bucketed");
    let ags = bucketed
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::AllGather { .. }))
        .count();
    assert_eq!(ags, 2);

    let mut diff_group = Graph::new();
    let a = diff_group.input(ty(&[16]));
    let b = diff_group.input(ty(&[16]));
    let ga = apply(
        &mut diff_group,
        Primitive::AllGather { ranks: vec![0, 1] },
        &[a],
    );
    let wa = apply(&mut diff_group, Primitive::DeviceWait, &[ga]);
    let gb = apply(
        &mut diff_group,
        Primitive::AllGather { ranks: vec![0, 2] },
        &[b],
    );
    let wb = apply(&mut diff_group, Primitive::DeviceWait, &[gb]);
    diff_group.set_outputs(&[wa, wb]).unwrap();
    assert!(
        super::passes::fsdp::bucket_collectives(
            &diff_group,
            super::passes::fsdp::MAX_BUCKET_BYTES,
            super::passes::fsdp::MAX_BUCKET_BYTES,
        )
        .is_none()
    );
}

#[test]
fn fsdp_does_not_bucket_across_compute() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[4, 8]));
    let p1 = g.input(ty(&[4, 8]));
    let x = g.input(ty(&[2, 4, 8]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let y = apply(&mut g, Primitive::Add, &[x, w0]);
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let out = apply(&mut g, Primitive::Mul, &[y, w1]);
    g.set_outputs(&[out]).unwrap();

    assert!(
        super::passes::fsdp::bucket_collectives(
            &g,
            super::passes::fsdp::MAX_BUCKET_BYTES,
            super::passes::fsdp::MAX_BUCKET_BYTES,
        )
        .is_none()
    );
}

#[test]
fn fsdp_hoists_narrowing_cast_before_all_gather() {
    let mut g = Graph::new();
    let p = g.input(ty(&[4, 8]));
    let x = g.input(TensorType::new(DType::BF16, &[2, 4, 8]));

    let ag = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p]);
    let w = apply(&mut g, Primitive::DeviceWait, &[ag]);
    let c = apply(
        &mut g,
        Primitive::Cast {
            new_dtype: DType::BF16,
        },
        &[w],
    );
    let y = apply(&mut g, Primitive::Add, &[x, c]);
    g.set_outputs(&[y]).unwrap();

    let out = super::passes::fsdp::reorder_casts(&g).expect("reordered");
    let cast_pos = out
        .nodes()
        .iter()
        .position(|n| matches!(n.primitive, Primitive::Cast { .. }))
        .expect("cast");
    let ag_pos = out
        .nodes()
        .iter()
        .position(|n| matches!(n.primitive, Primitive::AllGather { .. }))
        .expect("all_gather");

    assert!(cast_pos < ag_pos);
    assert_eq!(out.type_of(out.nodes()[ag_pos].output).dtype, DType::BF16);
    assert_eq!(out.type_of(out.outputs()[0]).dtype, DType::BF16);
}

#[test]
fn fsdp_hoists_cast_through_layout_ops() {
    let mut g = Graph::new();
    let p = g.input(ty(&[4, 8]));

    let ag = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p]);
    let w = apply(&mut g, Primitive::DeviceWait, &[ag]);
    let r = apply(
        &mut g,
        Primitive::Reshape {
            new_sizes: vec![8, 8],
        },
        &[w],
    );
    let t = apply(
        &mut g,
        Primitive::Transpose {
            permutation: vec![1, 0],
        },
        &[r],
    );
    let c = apply(
        &mut g,
        Primitive::Cast {
            new_dtype: DType::BF16,
        },
        &[t],
    );
    g.set_outputs(&[c]).unwrap();

    let out = super::passes::fsdp::reorder_casts(&g).expect("reordered");
    let casts = out
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::Cast { .. }))
        .count();
    let ag_node = out
        .nodes()
        .iter()
        .find(|n| matches!(n.primitive, Primitive::AllGather { .. }))
        .expect("all_gather");

    assert_eq!(casts, 1);
    assert_eq!(out.type_of(ag_node.output).dtype, DType::BF16);
    assert_eq!(out.type_of(out.outputs()[0]).dtype, DType::BF16);
    assert_eq!(out.type_of(out.outputs()[0]).shape, vec![8, 8]);
}

#[test]
fn fsdp_hoisted_casts_still_bucket() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[4, 8]));
    let p1 = g.input(ty(&[2, 6]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let c0 = apply(
        &mut g,
        Primitive::Cast {
            new_dtype: DType::BF16,
        },
        &[w0],
    );
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    let c1 = apply(
        &mut g,
        Primitive::Cast {
            new_dtype: DType::BF16,
        },
        &[w1],
    );
    g.set_outputs(&[c0, c1]).unwrap();

    let reordered = super::passes::fsdp::reorder_casts(&g).expect("reordered");
    let bucketed = super::passes::fsdp::bucket_collectives(
        &reordered,
        super::passes::fsdp::MAX_BUCKET_BYTES,
        super::passes::fsdp::MAX_BUCKET_BYTES,
    )
    .expect("bucketed");

    let ags: Vec<_> = bucketed
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::AllGather { .. }))
        .collect();

    assert_eq!(ags.len(), 1);
    assert_eq!(bucketed.type_of(ags[0].output).dtype, DType::BF16);
}

#[test]
fn fsdp_does_not_hoist_cast_when_unsafe() {
    // Mixed readers (one bf16 cast, one f32 add).
    let mut mixed = Graph::new();
    let p = mixed.input(ty(&[4, 8]));
    let x = mixed.input(ty(&[2, 4, 8]));
    let ag = apply(&mut mixed, Primitive::AllGather { ranks: vec![0, 1] }, &[p]);
    let w = apply(&mut mixed, Primitive::DeviceWait, &[ag]);
    let c = apply(
        &mut mixed,
        Primitive::Cast {
            new_dtype: DType::BF16,
        },
        &[w],
    );
    let y = apply(&mut mixed, Primitive::Add, &[x, w]);
    mixed.set_outputs(&[c, y]).unwrap();
    assert!(super::passes::fsdp::reorder_casts(&mixed).is_none());

    // Slice between wait and cast drops elements.
    let mut sliced = Graph::new();
    let p = sliced.input(ty(&[4, 8]));
    let ag = apply(
        &mut sliced,
        Primitive::AllGather { ranks: vec![0, 1] },
        &[p],
    );
    let w = apply(&mut sliced, Primitive::DeviceWait, &[ag]);
    let s = apply(
        &mut sliced,
        Primitive::Slice {
            start_indices: vec![0, 0, 0],
            limit_indices: vec![1, 4, 8],
            view: false,
        },
        &[w],
    );
    let c = apply(
        &mut sliced,
        Primitive::Cast {
            new_dtype: DType::BF16,
        },
        &[s],
    );
    sliced.set_outputs(&[c]).unwrap();
    assert!(super::passes::fsdp::reorder_casts(&sliced).is_none());

    // Widening cast into ReduceScatter must stay before ReduceScatter for exact precision.
    let mut rs = Graph::new();
    let grad = rs.input(TensorType::new(DType::BF16, &[2, 4, 8]));
    let c = apply(
        &mut rs,
        Primitive::Cast {
            new_dtype: DType::F32,
        },
        &[grad],
    );
    let r = apply(
        &mut rs,
        Primitive::ReduceScatter {
            op: crate::graph::Reduction::Sum,
            ranks: vec![0, 1],
        },
        &[c],
    );
    let w = apply(&mut rs, Primitive::DeviceWait, &[r]);
    rs.set_outputs(&[w]).unwrap();
    assert!(super::passes::fsdp::reorder_casts(&rs).is_none());
}

#[test]
fn fsdp_buckets_uneven_reduce_scatters_with_interleaved_unpad_slice() {
    let mut g = Graph::new();
    let x = g.input(ty(&[5, 3]));
    let z0 = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::F32,
            shape: vec![6, 3],
            fill_value: crate::tensor::scalar::Scalar::Float(0.0),
        },
        &[],
    );
    let idx0 = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::I32,
            shape: vec![],
            fill_value: crate::tensor::scalar::Scalar::Int(0),
        },
        &[],
    );
    let pad0 = apply(&mut g, Primitive::DynamicUpdateSlice, &[z0, x, idx0, idx0]);
    let r0_in = apply(
        &mut g,
        Primitive::Reshape {
            new_sizes: vec![2, 3, 3],
        },
        &[pad0],
    );
    let rs = Primitive::ReduceScatter {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };
    let rs0 = apply(&mut g, rs.clone(), &[r0_in]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[rs0]);
    let unpad0 = apply(
        &mut g,
        Primitive::Slice {
            start_indices: vec![0, 0],
            limit_indices: vec![2, 3],
            view: false,
        },
        &[w0],
    );

    let z1 = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::F32,
            shape: vec![6, 3],
            fill_value: crate::tensor::scalar::Scalar::Float(0.0),
        },
        &[],
    );
    let pad1 = apply(&mut g, Primitive::DynamicUpdateSlice, &[z1, x, idx0, idx0]);
    let r1_in = apply(
        &mut g,
        Primitive::Reshape {
            new_sizes: vec![2, 3, 3],
        },
        &[pad1],
    );
    let rs1 = apply(&mut g, rs, &[r1_in]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[rs1]);
    let unpad1 = apply(
        &mut g,
        Primitive::Slice {
            start_indices: vec![0, 0],
            limit_indices: vec![2, 3],
            view: false,
        },
        &[w1],
    );
    g.set_outputs(&[unpad0, unpad1]).unwrap();

    let bucketed = super::passes::fsdp::bucket_collectives(
        &g,
        super::passes::fsdp::MAX_BUCKET_BYTES,
        super::passes::fsdp::MAX_BUCKET_BYTES,
    )
    .expect("bucketed");

    let rs_count = bucketed
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::ReduceScatter { .. }))
        .count();
    assert_eq!(rs_count, 1);
    assert_eq!(bucketed.type_of(bucketed.outputs()[0]).shape, vec![2, 3]);
    assert_eq!(bucketed.type_of(bucketed.outputs()[1]).shape, vec![2, 3]);
}

#[test]
fn fsdp_buckets_uneven_all_gathers_with_interleaved_pad() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[3, 3]));
    let p1 = g.input(ty(&[2, 3]));

    let g0 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[g0]);
    let z = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::F32,
            shape: vec![3, 3],
            fill_value: crate::tensor::scalar::Scalar::Float(0.0),
        },
        &[],
    );
    let idx = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::I32,
            shape: vec![],
            fill_value: crate::tensor::scalar::Scalar::Int(0),
        },
        &[],
    );
    let pad1 = apply(&mut g, Primitive::DynamicUpdateSlice, &[z, p1, idx, idx]);
    let g1 = apply(&mut g, Primitive::AllGather { ranks: vec![0, 1] }, &[pad1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[g1]);
    g.set_outputs(&[w0, w1]).unwrap();

    let bucketed = super::passes::fsdp::bucket_collectives(
        &g,
        super::passes::fsdp::MAX_BUCKET_BYTES,
        super::passes::fsdp::MAX_BUCKET_BYTES,
    )
    .expect("bucketed");

    let ag_count = bucketed
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::AllGather { .. }))
        .count();
    assert_eq!(ag_count, 1);
    assert_eq!(bucketed.type_of(bucketed.outputs()[0]).shape, vec![2, 3, 3]);
    assert_eq!(bucketed.type_of(bucketed.outputs()[1]).shape, vec![2, 3, 3]);
}

#[test]
fn fsdp_buckets_adjacent_all_reduces_with_scaling() {
    let mut g = Graph::new();
    let g0 = g.input(ty(&[4, 8]));
    let g1 = g.input(ty(&[3, 5]));
    let ar = Primitive::AllReduce {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };
    let two = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::F32,
            shape: vec![],
            fill_value: crate::tensor::scalar::Scalar::Float(2.0),
        },
        &[],
    );

    let r0 = apply(&mut g, ar.clone(), &[g0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[r0]);
    let b0 = apply(
        &mut g,
        Primitive::BroadcastInDim {
            shape: vec![4, 8],
            broadcast_dimensions: vec![],
        },
        &[two],
    );
    let s0 = apply(&mut g, Primitive::Div, &[w0, b0]);

    let r1 = apply(&mut g, ar, &[g1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[r1]);
    let b1 = apply(
        &mut g,
        Primitive::BroadcastInDim {
            shape: vec![3, 5],
            broadcast_dimensions: vec![],
        },
        &[two],
    );
    let s1 = apply(&mut g, Primitive::Div, &[w1, b1]);
    g.set_outputs(&[s0, s1]).unwrap();

    let bucketed = super::passes::fsdp::bucket_collectives(
        &g,
        super::passes::fsdp::MAX_BUCKET_BYTES,
        super::passes::fsdp::MAX_BUCKET_BYTES,
    )
    .expect("bucketed");

    let ar_count = bucketed
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::AllReduce { .. }))
        .count();
    assert_eq!(ar_count, 1);
    assert_eq!(bucketed.type_of(bucketed.outputs()[0]).shape, vec![4, 8]);
    assert_eq!(bucketed.type_of(bucketed.outputs()[1]).shape, vec![3, 5]);
}

#[test]
fn fsdp_first_bucket_uses_smaller_cap() {
    let mut g = Graph::new();
    let p0 = g.input(ty(&[32])); // 128 B > first cap (64 B)
    let p1 = g.input(ty(&[16])); // 64 B
    let p2 = g.input(ty(&[16])); // 64 B
    let ar = Primitive::AllReduce {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };

    let r0 = apply(&mut g, ar.clone(), &[p0]);
    let w0 = apply(&mut g, Primitive::DeviceWait, &[r0]);
    let r1 = apply(&mut g, ar.clone(), &[p1]);
    let w1 = apply(&mut g, Primitive::DeviceWait, &[r1]);
    let r2 = apply(&mut g, ar, &[p2]);
    let w2 = apply(&mut g, Primitive::DeviceWait, &[r2]);
    g.set_outputs(&[w0, w1, w2]).unwrap();

    let bucketed = super::passes::fsdp::bucket_collectives(&g, 64, 128).expect("bucketed");
    let ar_shapes: Vec<Vec<usize>> = bucketed
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::AllReduce { .. }))
        .map(|n| bucketed.type_of(n.output).shape.clone())
        .collect();
    assert_eq!(ar_shapes, vec![vec![32], vec![32]]);
}

#[test]
fn fsdp_orders_all_reduces_by_producer_position() {
    let mut g = Graph::new();
    let x = g.input(ty(&[16]));
    let y = g.input(ty(&[16]));
    let early = apply(&mut g, Primitive::Add, &[x, x]);
    let late = apply(&mut g, Primitive::Mul, &[early, y]);
    let two = apply(
        &mut g,
        Primitive::Full {
            dtype: DType::F32,
            shape: vec![],
            fill_value: crate::tensor::scalar::Scalar::Float(2.0),
        },
        &[],
    );
    let ar = Primitive::AllReduce {
        op: crate::graph::Reduction::Sum,
        ranks: vec![0, 1],
    };

    let r_late = apply(&mut g, ar.clone(), &[late]);
    let w_late = apply(&mut g, Primitive::DeviceWait, &[r_late]);
    let b_late = apply(
        &mut g,
        Primitive::BroadcastInDim {
            shape: vec![16],
            broadcast_dimensions: vec![],
        },
        &[two],
    );
    let s_late = apply(&mut g, Primitive::Div, &[w_late, b_late]);

    let r_early = apply(&mut g, ar, &[early]);
    let w_early = apply(&mut g, Primitive::DeviceWait, &[r_early]);
    let b_early = apply(
        &mut g,
        Primitive::BroadcastInDim {
            shape: vec![16],
            broadcast_dimensions: vec![],
        },
        &[two],
    );
    let s_early = apply(&mut g, Primitive::Div, &[w_early, b_early]);
    g.set_outputs(&[s_late, s_early]).unwrap();

    let ordered = super::passes::fsdp::order_all_reduces(&g).expect("reordered");
    let ar_inputs: Vec<Primitive> = ordered
        .nodes()
        .iter()
        .filter(|n| matches!(n.primitive, Primitive::AllReduce { .. }))
        .map(|n| {
            let src = n.inputs[0];
            ordered
                .nodes()
                .iter()
                .find(|m| m.output == src)
                .unwrap()
                .primitive
                .clone()
        })
        .collect();
    assert_eq!(ar_inputs, vec![Primitive::Add, Primitive::Mul]);
}

#[test]
fn cuda_canonicalize_dots_keeps_rank2_and_rank3_zero_copy() {
    use crate::graph_compiler::pass_container::rewritten;
    use crate::graph_compiler::passes::canonicalize_dots::CanonicalizeDots;

    // Rank-2 transposed and rank-3 with non-leading batch stay untouched.
    let mut g = Graph::new();
    let a = g.input(ty(&[8, 4]));
    let b = g.input(ty(&[6, 8]));
    let y0 = apply(
        &mut g,
        Primitive::DotGeneral {
            lhs_contracting: vec![0],
            rhs_contracting: vec![1],
            lhs_batch: vec![],
            rhs_batch: vec![],
            accum_dtype: DType::F32,
            output_dtype: DType::F32,
        },
        &[a, b],
    );
    let c = g.input(ty(&[4, 2, 8]));
    let d = g.input(ty(&[8, 2, 6]));
    let y1 = apply(
        &mut g,
        Primitive::DotGeneral {
            lhs_contracting: vec![2],
            rhs_contracting: vec![0],
            lhs_batch: vec![1],
            rhs_batch: vec![1],
            accum_dtype: DType::F32,
            output_dtype: DType::F32,
        },
        &[c, d],
    );
    g.set_outputs(&[y0, y1]).unwrap();

    let out = rewritten::<crate::codegen::devices::cuda::Cuda, _>(
        &g,
        CanonicalizeDots::of::<crate::codegen::devices::cuda::Cuda>(),
    );
    assert_eq!(
        out.nodes()
            .iter()
            .map(|n| n.primitive.name())
            .collect::<Vec<_>>(),
        vec!["dot_general", "dot_general"]
    );
}

#[test]
fn cuda_canonicalize_dots_flattens_rank4_multi_k_and_mismatched_rank() {
    use crate::graph_compiler::pass_container::rewritten;
    use crate::graph_compiler::passes::canonicalize_dots::CanonicalizeDots;

    let run = |g: &Graph, inputs: &[crate::Tensor]| {
        let out = rewritten::<crate::codegen::devices::cuda::Cuda, _>(
            g,
            CanonicalizeDots::of::<crate::codegen::devices::cuda::Cuda>(),
        );
        let want = g.run(inputs).unwrap();
        let got = out.run(inputs).unwrap();
        assert_eq!(got[0].shape(), want[0].shape());
        assert_eq!(got[0].to_vec::<f32>(), want[0].to_vec::<f32>());
        out
    };

    let t = |shape: &[usize], seed: u32| {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as u32 + seed) % 7) as f32 * 0.25)
            .collect();
        crate::Tensor::from_slice(&data, DType::F32).reshape(shape)
    };

    // Rank-4 split-batch dot: [2, 3, 4, 5] x [2, 6, 4, 5] -> [2, 4, 3, 6].
    let mut g4 = Graph::new();
    let q = g4.input(ty(&[2, 3, 4, 5]));
    let k = g4.input(ty(&[2, 6, 4, 5]));
    let y = apply(
        &mut g4,
        Primitive::DotGeneral {
            lhs_contracting: vec![3],
            rhs_contracting: vec![3],
            lhs_batch: vec![0, 2],
            rhs_batch: vec![0, 2],
            accum_dtype: DType::F32,
            output_dtype: DType::F32,
        },
        &[q, k],
    );
    g4.set_outputs(&[y]).unwrap();
    let out4 = run(&g4, &[t(&[2, 3, 4, 5], 1), t(&[2, 6, 4, 5], 3)]);
    let dot4 = out4
        .nodes()
        .iter()
        .find(|n| matches!(n.primitive, Primitive::DotGeneral { .. }))
        .unwrap();
    assert_eq!(out4.type_of(dot4.output).shape, vec![8, 3, 6]);

    // Multi-contracting dot: [4, 2, 3] x [2, 3, 5] -> [4, 5].
    let mut gk = Graph::new();
    let a = gk.input(ty(&[4, 2, 3]));
    let b = gk.input(ty(&[2, 3, 5]));
    let y = apply(
        &mut gk,
        Primitive::DotGeneral {
            lhs_contracting: vec![1, 2],
            rhs_contracting: vec![0, 1],
            lhs_batch: vec![],
            rhs_batch: vec![],
            accum_dtype: DType::F32,
            output_dtype: DType::F32,
        },
        &[a, b],
    );
    gk.set_outputs(&[y]).unwrap();
    let outk = run(&gk, &[t(&[4, 2, 3], 2), t(&[2, 3, 5], 5)]);
    assert!(
        !outk
            .nodes()
            .iter()
            .any(|n| matches!(n.primitive, Primitive::Transpose { .. }))
    );

    // Mismatched-rank dot: [2, 4, 5] x [5, 3] -> [2, 4, 3].
    let mut gm = Graph::new();
    let a = gm.input(ty(&[2, 4, 5]));
    let b = gm.input(ty(&[5, 3]));
    let y = apply(
        &mut gm,
        Primitive::DotGeneral {
            lhs_contracting: vec![2],
            rhs_contracting: vec![0],
            lhs_batch: vec![],
            rhs_batch: vec![],
            accum_dtype: DType::F32,
            output_dtype: DType::F32,
        },
        &[a, b],
    );
    gm.set_outputs(&[y]).unwrap();
    let outm = run(&gm, &[t(&[2, 4, 5], 0), t(&[5, 3], 4)]);
    let dotm = outm
        .nodes()
        .iter()
        .find(|n| matches!(n.primitive, Primitive::DotGeneral { .. }))
        .unwrap();
    assert_eq!(outm.type_of(dotm.output).shape, vec![8, 3]);
}
