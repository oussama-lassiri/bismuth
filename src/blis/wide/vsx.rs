use core::arch::asm;

pub(super) fn available() -> bool {
    extern "C" {
        fn getauxval(kind: core::ffi::c_ulong) -> core::ffi::c_ulong;
    }
    const AT_HWCAP: core::ffi::c_ulong = 16;
    const PPC_FEATURE_HAS_VSX: core::ffi::c_ulong = 0x80;
    // SAFETY: getauxval reads the Linux auxiliary vector without a pointer argument.
    unsafe { getauxval(AT_HWCAP) & PPC_FEATURE_HAS_VSX != 0 }
}

// VSX intrinsics are unstable and the equivalent mul_add loop scalarizes.
// VSRs 32..47 are the four column accumulators; 48..51 hold A. VSR 0
// holds the B broadcast or pair, and 1 is the current B broadcast.
macro_rules! kernel {
    (fn $name:ident, $t:ty, $($b:literal),+ $(,)?) => {
        /// Safety: VSX, readable k*MR and k*4 panels, and writable MR*4 output.
        #[inline(never)]
        pub(super) unsafe fn $name(k: usize, a: *const $t, b: *const $t, out: *mut $t) {
            // SAFETY: the panel layouts supply four 16-byte A loads and four
            // B scalars per step. The output holds sixteen 16-byte stores.
            // VSX indexed accesses need no 16-byte alignment.
            unsafe {
                asm!(
                    ".irp d,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47",
                    "xxlxor \\d, \\d, \\d",
                    ".endr",
                    "cmpdi {k}, 0",
                    "beq 3f",
                    "mtctr {k}",
                    "2:",
                    "lxvd2x 48, 0, {a}",
                    "lxvd2x 49, {a}, {x16}",
                    "lxvd2x 50, {a}, {x32}",
                    "lxvd2x 51, {a}, {x48}",
                    "addi {a}, {a}, 64",
                    "# {x8} {x24}",
                    $($b,)+
                    "addi {b}, {b}, {b_step}",
                    "bdnz 2b",
                    "3:",
                    ".irp d,32,36,40,44",
                    "stxvd2x \\d, 0, {dst}",
                    "stxvd2x \\d+1, {dst}, {x16}",
                    "stxvd2x \\d+2, {dst}, {x32}",
                    "stxvd2x \\d+3, {dst}, {x48}",
                    "addi {dst}, {dst}, 64",
                    ".endr",
                    a = inout(reg_nonzero) a => _, b = inout(reg_nonzero) b => _,
                    dst = inout(reg_nonzero) out => _, k = in(reg) k,
                    x16 = in(reg) 16usize, x32 = in(reg) 32usize, x48 = in(reg) 48usize,
                    x8 = in(reg) 8usize, x24 = in(reg) 24usize,
                    b_step = const 4 * size_of::<$t>(),
                    out("ctr") _, out("cr0") _, out("f0") _, out("f1") _,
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

kernel!(fn bismuth_ukr_f64_8x4, f64,
    "lxvdsx 1, 0, {b}",
    ".irp r,0,1,2,3", "xvmaddadp 32+\\r, 48+\\r, 1", ".endr",
    "lxvdsx 1, {b}, {x8}",
    ".irp r,0,1,2,3", "xvmaddadp 36+\\r, 48+\\r, 1", ".endr",
    "lxvdsx 1, {b}, {x16}",
    ".irp r,0,1,2,3", "xvmaddadp 40+\\r, 48+\\r, 1", ".endr",
    "lxvdsx 1, {b}, {x24}",
    ".irp r,0,1,2,3", "xvmaddadp 44+\\r, 48+\\r, 1", ".endr",
);

kernel!(fn bismuth_ukr_f32_16x4, f32,
    // lxvw4x loads the four little-endian words in memory order.
    "lxvw4x 0, 0, {b}",
    "xxspltw 1, 0, 0",
    ".irp r,0,1,2,3", "xvmaddasp 32+\\r, 48+\\r, 1", ".endr",
    "xxspltw 1, 0, 1",
    ".irp r,0,1,2,3", "xvmaddasp 36+\\r, 48+\\r, 1", ".endr",
    "xxspltw 1, 0, 2",
    ".irp r,0,1,2,3", "xvmaddasp 40+\\r, 48+\\r, 1", ".endr",
    "xxspltw 1, 0, 3",
    ".irp r,0,1,2,3", "xvmaddasp 44+\\r, 48+\\r, 1", ".endr",
);
