use super::{inverse, simplified, through};
use crate::DType;
use crate::graph::{Primitive, TensorType};

fn heads() -> Vec<Primitive> {
    vec![
        Primitive::Transpose {
            permutation: vec![0, 2, 1, 3],
        },
        Primitive::Reshape {
            new_sizes: vec![64, 640],
        },
    ]
}

#[test]
fn a_round_trip_simplifies_to_nothing() {
    let t = TensorType::new(DType::BF16, &[2, 5, 32, 128]);
    let back = inverse(&t, &heads());
    let to = through(&t, &heads());

    assert_eq!(to.shape, [64, 640]);
    assert_eq!(through(&to, &back).shape, t.shape);
    assert!(simplified(&t, &[heads(), back].concat()).is_empty());
}

#[test]
fn steps_merge_and_compose() {
    let t = TensorType::new(DType::F32, &[4, 6]);
    let reshape = |s: &[usize]| Primitive::Reshape {
        new_sizes: s.to_vec(),
    };
    let swap = Primitive::Transpose {
        permutation: vec![1, 0],
    };

    assert_eq!(
        simplified(&t, &[reshape(&[24]), reshape(&[6, 4])]),
        [reshape(&[6, 4])]
    );
    assert!(simplified(&t, &[swap.clone(), swap.clone()]).is_empty());
    assert!(simplified(&t, &[reshape(&[4, 6])]).is_empty());
}
