use super::{Device, DeviceBackend};

#[test]
fn every_device_has_a_backend() {
    for device in [
        Device::Cpu(0),
        Device::Mps(0),
        Device::Cuda(0),
        Device::Meta(0),
    ] {
        assert!(
            device.to_string().starts_with(device.backend().name()),
            "{device}"
        );
    }

    for device in [Device::Cpu(0), Device::Meta(0)] {
        assert_eq!(device.backend().device_count(), 1);
        assert!(device.check().is_ok());
    }

    assert_eq!(
        Device::Mps(0).backend().is_available(),
        Device::Mps(0).check().is_ok()
    );

    let count = super::cuda::CUDA.device_count();
    let err = Device::Cuda(count).check().unwrap_err();

    assert!(
        err.contains(&format!("CUDA device {count} is not available")),
        "{err}"
    );

    assert!(super::cpu::Cpu.check(1).is_err());
}

#[test]
fn cpu_is_always_available() {
    assert!(Device::Cpu(0).allocator().is_ok());
    let t = crate::Tensor::zeros(&[2], Device::Cpu(0));
    assert_eq!(t.device(), Device::Cpu(0));
    assert_eq!(
        crate::Storage::new(8, crate::allocator::ALIGNMENT, Device::Cpu(0)).device(),
        Device::Cpu(0)
    );
}

#[test]
fn cuda_availability_matches_the_device_count() {
    assert_eq!(
        super::cuda::CUDA.is_available(),
        super::cuda::CUDA.device_count() > 0
    );

    assert!(
        Device::Cuda(super::cuda::CUDA.device_count())
            .allocator()
            .is_err()
    );
}

#[test]
fn tpu_availability_matches_the_device_count() {
    let tpu: &dyn DeviceBackend = super::tpu::TPU;
    assert_eq!(tpu.is_available(), tpu.device_count() > 0);
    let missing = Device::Tpu(tpu.device_count()).allocator().err();
    assert!(missing.is_some_and(|e| e.starts_with("TPU device")));
}

#[cfg(lumen_mps_linked)]
#[test]
fn reports_mps_device() {
    assert_eq!(
        crate::Storage::new(8, crate::allocator::ALIGNMENT, Device::Mps(0)).device(),
        Device::Mps(0)
    );
}

#[cfg(lumen_cuda_linked)]
#[test]
fn reports_cuda_devices() {
    let last = super::cuda::CUDA.device_count() - 1;

    assert_eq!(
        crate::Storage::new(8, crate::allocator::ALIGNMENT, Device::Cuda(last)).device(),
        Device::Cuda(last)
    );
}

#[cfg(lumen_tpu_linked)]
#[test]
fn reports_tpu_devices() {
    let _one = super::tpu::tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let last = super::tpu::TPU.device_count() - 1;

    assert_eq!(
        crate::Storage::new(8, crate::allocator::ALIGNMENT, Device::Tpu(last)).device(),
        Device::Tpu(last)
    );

    assert_eq!(Device::of_type("tpu", 1), Some(Device::Tpu(1)));
    assert_eq!(Device::Tpu(1).to_string(), "tpu:1");
}

mod tpu_layout {
    use crate::DType;
    use crate::device::tpu::layout::Layout;

    #[test]
    fn the_layouts_mosaic_reads() {
        let attr = |dtype, shape: &[usize]| Layout::new(dtype, shape).unwrap().mosaic();
        assert_eq!(attr(DType::F32, &[16, 256]), "#tpu.tiled<(8,128),[2,1]>");

        assert_eq!(
            attr(DType::BF16, &[32, 256]),
            "#tpu.tiled<(16,128)(2,1),[2,1]>"
        );

        assert_eq!(attr(DType::F32, &[4, 4]), "#tpu.tiled<(8,128),[1,1]>");
        assert_eq!(attr(DType::I32, &[9, 129]), "#tpu.tiled<(8,128),[2,1]>");

        assert_eq!(
            attr(DType::I8, &[32, 128]),
            "#tpu.tiled<(32,128)(4,1),[1,1]>"
        );

        assert_eq!(
            attr(DType::F32, &[3, 16, 256]),
            "#tpu.tiled<(8,128),[4,2,1]>"
        );

        assert_eq!(attr(DType::F32, &[8]), "#tpu.tiled<(128),[1]>");
        assert_eq!(attr(DType::BF16, &[8]), "#tpu.tiled<(256)(128)(2,1),[1]>");

        assert_eq!(
            attr(DType::I4, &[64, 128]),
            "#tpu.tiled<(64,128)(8,1),[1,1]>"
        );
    }

    #[test]
    fn tensors_take_whole_tiles() {
        let bytes = |dtype, shape: &[usize]| Layout::new(dtype, shape).unwrap().bytes();
        assert_eq!(bytes(DType::F32, &[4, 4]), 8 * 128 * 4);
        assert_eq!(bytes(DType::BF16, &[16, 256]), 16 * 256 * 2);
        assert_eq!(bytes(DType::I32, &[9, 129]), 16 * 256 * 4);
        assert_eq!(bytes(DType::Bool, &[2, 3]), 8 * 128 * 4);
        assert_eq!(bytes(DType::F32, &[8]), 512);
        assert_eq!(bytes(DType::F32, &[]), 512);
        assert_eq!(bytes(DType::I4, &[2, 3]), 64 * 128 / 2);
        assert_eq!(bytes(DType::U2, &[3000]), 1024);
        assert!(Layout::new(DType::F64, &[2, 2]).is_err());
    }

    #[test]
    fn tiles_round_trip() {
        for (dtype, shape) in [
            (DType::F32, vec![16, 256]),
            (DType::BF16, vec![3, 33, 130]),
            (DType::I8, vec![5, 7]),
            (DType::Bool, vec![2, 9]),
            (DType::F32, vec![1000]),
            (DType::I4, vec![70, 129]),
            (DType::U2, vec![3, 5]),
            (DType::F8E5M2, vec![33, 2]),
            (DType::BF16, vec![300]),
        ] {
            let layout = Layout::new(dtype, &shape).unwrap();
            let numel: usize = shape.iter().product();

            let host: Vec<u8> = (0..numel * dtype.size_of())
                .map(|i| match dtype {
                    DType::Bool => (i % 3 == 0) as u8,
                    d if d.bits() < 8 => (i * 7 + 1) as u8 & ((1 << d.bits()) - 1),
                    _ => (i * 7 + 1) as u8,
                })
                .collect();

            let memory = layout.tile(&host);
            assert_eq!(memory.len(), layout.bytes());
            let mut back = vec![0u8; host.len()];
            layout.untile(&memory, &mut back);
            assert_eq!(back, host, "{dtype}{shape:?}");
        }
    }

    #[test]
    fn a_bfloat16_word_holds_two_rows_of_a_column() {
        let layout = Layout::new(DType::BF16, &[16, 128]).unwrap();
        let host: Vec<u8> = (0..16 * 128u16).flat_map(|v| v.to_le_bytes()).collect();
        let memory = layout.tile(&host);

        let at = |word: usize, half: usize| {
            u16::from_le_bytes([memory[word * 4 + half * 2], memory[word * 4 + half * 2 + 1]])
        };

        assert_eq!(at(0, 0), 0);
        assert_eq!(at(0, 1), 128);
        assert_eq!(at(1, 0), 1);
        assert_eq!(at(128 + 5, 1), 3 * 128 + 5);
    }
}

mod tpu_chip {
    use crate::device::tpu::chip::Chip;

    #[test]
    fn a_v6e_is_measured() {
        let chip = Chip::of("TPU v6 lite");
        assert_eq!(chip.sparse_core, Some([2, 16]));
        assert_eq!(
            (chip.scoped_vmem(), chip.gemm_vmem()),
            (100 << 20, 88 << 20)
        );
    }

    #[cfg(lumen_tpu_linked)]
    #[test]
    fn the_attached_tpu_has_properties() {
        let p = crate::device::tpu::chip::properties(0).unwrap();
        assert!(p.name.starts_with("TPU"), "{p:?}");
        assert!(p.total_memory > p.vmem, "{p:?}");
        assert_eq!((p.lanes, p.sublanes), (128, 8));
        assert!(crate::device::tpu::chip::properties(1 << 20).is_err());
    }

    #[test]
    fn an_unmeasured_tpu_is_planned_conservatively() {
        let chip = Chip::of("TPU v7");
        assert_eq!((chip.vmem, chip.sparse_core), (64 << 20, None));
        assert!(chip.gemm_vmem() > 0);
    }
}
