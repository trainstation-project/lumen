//! The TPU generation lumen plans kernels for, and the hardware numbers that differ between generations: VMEM,
//! SparseCores, and the HBM bandwidth and launch cost the cost model uses. The tile (`layout`) is the same on all.

use std::sync::RwLock;

/// A TPU generation's numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Chip {
    /// PJRT's name for it (`PJRT_DeviceDescription_Kind`), as `"TPU v6 lite"`.
    pub(crate) kind: &'static str,
    /// VMEM bytes of a TensorCore.
    pub(crate) vmem: usize,
    /// SparseCore `(cores, subcores)`, if it has SparseCores.
    pub(crate) sparse_core: Option<[usize; 2]>,
    /// Bytes of HBM traffic a microsecond moves, as measured (below the peak).
    pub(crate) bytes_per_us: f64,
    /// Microseconds a kernel launch costs before it moves any bytes.
    pub(crate) launch_us: f64,
    /// The tile: 32-bit lanes and sublanes of a vector register.
    pub(crate) lanes: usize,
    pub(crate) sublanes: usize,
    /// Matrices at most this many tiles wide are aligned to whole tile rows (libtpu's layouts, as measured).
    pub(crate) aligned_columns: usize,
}

/// Bytes a VMEM window carried from one kernel to the next may take: it lives outside both kernels' scoped VMEM,
/// and a kernel may hold one handed in and one it hands on.
#[cfg_attr(not(lumen_tpu_linked), allow(dead_code))]
pub(crate) const CARRIED_BYTES: usize = 12 << 20;

impl Chip {
    /// The numbers of the TPU PJRT calls `kind`. Only a v6e's are measured; any other TPU gets conservative ones,
    /// half a v6e's VMEM and no SparseCore, until measured.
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

    /// Scoped VMEM each TensorCore kernel gets: all of it but room for two carried windows and 4 MiB.
    #[cfg_attr(not(lumen_tpu_linked), allow(dead_code))]
    pub(crate) fn scoped_vmem(&self) -> usize {
        self.vmem - 2 * CARRIED_BYTES - (4 << 20)
    }

    /// VMEM a GEMM's blocks may take: its scoped VMEM but 12 MiB for the rest of the kernel.
    #[cfg_attr(not(lumen_tpu_linked), allow(dead_code))]
    pub(crate) fn gemm_vmem(&self) -> usize {
        self.scoped_vmem() - (12 << 20)
    }
}

/// The chip set by `set_kind`, or found on first use.
static CHIP: RwLock<Option<Chip>> = RwLock::new(None);

/// The chip lumen plans for: the kind `set_kind` gave, else the attached TPU's once it is open, else a v6e (planning
/// without one).
pub(crate) fn chip() -> Chip {
    if let Some(chip) = *CHIP.read().unwrap_or_else(|e| e.into_inner()) {
        return chip;
    }

    // Asking which TPU is attached opens it, which only using it should: until then plan for the default, unkept.
    if !super::Tpu.opened() {
        return Chip::of("TPU v6 lite");
    }

    let chip = Chip::of(kind_of(0).unwrap_or("TPU v6 lite"));
    *CHIP.write().unwrap_or_else(|e| e.into_inner()) = Some(chip);
    chip
}

/// PJRT's name for the TPU lumen plans for.
pub fn kind() -> &'static str {
    chip().kind
}

/// Plans for the TPU PJRT calls `kind` (`None`: the attached one); kernels compiled before keep their sizes.
pub fn set_kind(kind: Option<&str>) {
    let kind = kind.map(|k| &*Box::leak(k.to_owned().into_boxed_str()));
    *CHIP.write().unwrap_or_else(|e| e.into_inner()) = kind.map(Chip::of);
}

/// PJRT's name for TPU `index`, if it is attached.
#[cfg_attr(not(lumen_tpu_linked), allow(unused_variables))]
fn kind_of(index: usize) -> Option<&'static str> {
    #[cfg(lumen_tpu_linked)]
    {
        unsafe extern "C" {
            fn lumen_tpu_kind(index: i32, dst: *mut std::ffi::c_char, size: usize) -> i32;
        }

        let mut kind = [0u8; 64];

        if unsafe { lumen_tpu_kind(index as i32, kind.as_mut_ptr().cast(), kind.len()) } == 0 {
            let kind = std::ffi::CStr::from_bytes_until_nul(&kind)
                .ok()?
                .to_str()
                .ok()?;
            return Some(Box::leak(kind.to_owned().into_boxed_str()));
        }
    }

    None
}

/// What a TPU is (`lumen.tpu.get_device_properties`): its name, HBM and its generation's numbers.
#[derive(Clone, Debug)]
pub struct Properties {
    /// PJRT's name for it, as `"TPU v6 lite"`.
    pub name: &'static str,
    /// HBM bytes.
    pub total_memory: usize,
    /// VMEM bytes of a TensorCore.
    pub vmem: usize,
    /// SparseCore `(cores, subcores)`; `(0, 0)` without SparseCores.
    pub sparse_core: [usize; 2],
    /// The tile every TPU shares: its 32-bit lanes and sublanes.
    pub lanes: usize,
    pub sublanes: usize,
}

/// The properties of attached TPU `index`.
pub fn properties(index: usize) -> Result<Properties, String> {
    let name = kind_of(index).ok_or_else(|| format!("TPU device {index} is not available"))?;
    let chip = Chip::of(name);

    #[cfg(lumen_tpu_linked)]
    let total_memory = super::memory(index)?.1;
    #[cfg(not(lumen_tpu_linked))]
    let total_memory = 0;

    Ok(Properties {
        name,
        total_memory,
        vmem: chip.vmem,
        sparse_core: chip.sparse_core.unwrap_or([0, 0]),
        lanes: chip.lanes,
        sublanes: chip.sublanes,
    })
}
