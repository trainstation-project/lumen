use std::sync::RwLock;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Chip {
    pub(crate) kind: &'static str,
    pub(crate) vmem: usize,
    pub(crate) sparse_core: Option<[usize; 2]>,
    pub(crate) bytes_per_us: f64,
    pub(crate) launch_us: f64,
    pub(crate) lanes: usize,
    pub(crate) sublanes: usize,
    /// Matrices at most this many tiles wide align to whole tile rows (libtpu, measured).
    pub(crate) aligned_columns: usize,
}

/// Carried VMEM window budget outside scoped VMEM (two may be live at once).
#[allow(dead_code)]
pub(crate) const CARRIED_BYTES: usize = 12 << 20;

impl Chip {
    /// Only v6e is measured; other TPUs use conservative defaults (half VMEM, no SparseCore).
    pub(crate) fn of(kind: &'static str) -> Chip {
        let v6e = Chip {
            kind,
            vmem: 128 << 20,
            sparse_core: Some([2, 16]),
            // Measured on a v6e with float32-to-bfloat16 casts of 0.05 to 50 MB: about 1.4 µs plus bytes at 1.0 to
            // 1.45 TB/s (narrow tensors at the low end).
            bytes_per_us: 1.2e6,
            launch_us: 1.4,
            lanes: 128,
            sublanes: 8,
            aligned_columns: 40,
        };

        match kind {
            "TPU v6 lite" => v6e,
            _ => Chip {
                vmem: 64 << 20,
                sparse_core: None,
                ..v6e
            },
        }
    }

    /// Leaves room for two carried windows and 4 MiB.
    #[allow(dead_code)]
    pub(crate) fn scoped_vmem(&self) -> usize {
        self.vmem - 2 * CARRIED_BYTES - (4 << 20)
    }

    /// Leaves 12 MiB of scoped VMEM for the rest of the kernel.
    #[allow(dead_code)]
    pub(crate) fn gemm_vmem(&self) -> usize {
        self.scoped_vmem() - (12 << 20)
    }
}

static CHIP: RwLock<Option<Chip>> = RwLock::new(None);

pub(crate) fn chip() -> Chip {
    if let Some(chip) = *CHIP.read().unwrap_or_else(|e| e.into_inner()) {
        return chip;
    }

    // Asking which TPU is attached opens it, which only using it should: until then plan for the default, unkept.
    if !super::Tpu.opened() {
        return Chip::of("TPU v6 lite");
    }

    let chip = Chip::of(super::super::tpu_backend::kind_of(0).unwrap_or("TPU v6 lite"));
    *CHIP.write().unwrap_or_else(|e| e.into_inner()) = Some(chip);
    chip
}

pub fn kind() -> &'static str {
    chip().kind
}

/// Overrides the planned TPU kind (`None`: attached); already-compiled kernels keep their sizes.
pub fn set_kind(kind: Option<&str>) {
    let kind = kind.map(|k| &*Box::leak(k.to_owned().into_boxed_str()));
    *CHIP.write().unwrap_or_else(|e| e.into_inner()) = kind.map(Chip::of);
}

#[derive(Clone, Debug)]
pub struct Properties {
    pub name: &'static str,
    pub total_memory: usize,
    pub vmem: usize,
    pub sparse_core: [usize; 2],
    pub lanes: usize,
    pub sublanes: usize,
}

pub fn properties(index: usize) -> Result<Properties, String> {
    let name = super::super::tpu_backend::kind_of(index)
        .ok_or_else(|| format!("TPU device {index} is not available"))?;
    let chip = Chip::of(name);

    let total_memory = super::memory(index)?.1;

    Ok(Properties {
        name,
        total_memory,
        vmem: chip.vmem,
        sparse_core: chip.sparse_core.unwrap_or([0, 0]),
        lanes: chip.lanes,
        sublanes: chip.sublanes,
    })
}
