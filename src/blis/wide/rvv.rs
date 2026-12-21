use core::{arch::asm, ffi::{c_int, c_ulong}};

extern "C" {
    fn getauxval(kind: c_ulong) -> c_ulong;
    fn prctl(option: c_int, ...) -> c_int;
}

pub(super) fn available() -> bool {
    const AT_HWCAP: c_ulong = 16;
    const ISA_V: c_ulong = 1 << (b'V' - b'A');
    // SAFETY: getauxval reads the Linux auxiliary vector without a pointer argument.
    unsafe { getauxval(AT_HWCAP) & ISA_V != 0 }
}

pub(super) fn thread_enabled() -> bool {
    const GET_CONTROL: c_int = 70;
    const CURRENT_MASK: c_int = 3;
    const ENABLED: c_int = 2;
    // SAFETY: this Linux prctl query takes no pointers and does not change policy.
    let control = unsafe { prctl(GET_CONTROL, 0 as c_ulong, 0 as c_ulong, 0 as c_ulong, 0 as c_ulong) };
    control >= 0 && control & CURRENT_MASK == ENABLED
}

// Stable RVV intrinsics/target features are unavailable, and LLVM's
// mul_add loop scalarizes even with V enabled. LMUL=4 covers the full
// tile height on any standard V implementation (VLEN >= 128).
macro_rules! kernel {
    (fn $name:ident, $t:ty, $mr:literal, $set:literal, $load:literal, $scalar:literal, $store:literal) => {
        /// Safety: RVV 1.0 enabled on this thread, readable k*MR and k*4 panels,
        /// and writable MR*4 output.
        #[inline(never)]
        pub(super) unsafe fn $name(k: usize, a: *const $t, b: *const $t, out: *mut $t) {
            // SAFETY: vsetivli caps the active lanes at MR. Each row of packed
            // A and B is live, and the four disjoint stores fit in out.
            unsafe {
                asm!(
                    ".option push",
                    ".option arch, +v",
                    $set,
                    "vmv.v.i v0, 0",
                    "vmv.v.i v4, 0",
                    "vmv.v.i v8, 0",
                    "vmv.v.i v12, 0",
                    "beqz {k}, 3f",
                    "2:",
                    $load,
                    concat!($scalar, " ft0, 0({b})"),
                    concat!($scalar, " ft1, {s1}({b})"),
                    concat!($scalar, " ft2, {s2}({b})"),
                    concat!($scalar, " ft3, {s3}({b})"),
                    "vfmacc.vf v0, ft0, v16",
                    "vfmacc.vf v4, ft1, v16",
                    "vfmacc.vf v8, ft2, v16",
                    "vfmacc.vf v12, ft3, v16",
                    "addi {a}, {a}, 64",
                    "addi {b}, {b}, {step}",
                    "addi {k}, {k}, -1",
                    "bnez {k}, 2b",
                    "3:",
                    concat!($store, " v0, ({out})"),
                    "addi {out}, {out}, 64",
                    concat!($store, " v4, ({out})"),
                    "addi {out}, {out}, 64",
                    concat!($store, " v8, ({out})"),
                    "addi {out}, {out}, 64",
                    concat!($store, " v12, ({out})"),
                    ".option pop",
                    a = inout(reg) a => _, b = inout(reg) b => _,
                    k = inout(reg) k => _, out = inout(reg) out => _,
                    s1 = const size_of::<$t>(), s2 = const 2 * size_of::<$t>(),
                    s3 = const 3 * size_of::<$t>(), step = const 4 * size_of::<$t>(),
                    out("ft0") _, out("ft1") _, out("ft2") _, out("ft3") _,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    options(nostack)
                );
            }
        }
    };
}

kernel!(fn bismuth_ukr_f64_8x4, f64, 8, "vsetivli zero, 8, e64, m4, ta, ma", "vle64.v v16, ({a})", "fld", "vse64.v");
kernel!(fn bismuth_ukr_f32_16x4, f32, 16, "vsetivli zero, 16, e32, m4, ta, ma", "vle32.v v16, ({a})", "flw", "vse32.v");
