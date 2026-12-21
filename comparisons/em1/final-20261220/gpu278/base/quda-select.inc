#include "options.inc"
enum class Rival { MG, BiCGStab, GCR };
static void configure(Rival rival, double m) {
    inv_multigrid = rival == Rival::MG;
    if (inv_multigrid) {
        setQudaDefaultMgTestParams();
        mg_levels = opt.levels;
        for (int i = 0; i < mg_levels; ++i) {
            nvec[i] = i == 0 ? opt.vectors : 32;
            for (int d = 0; d < 4; ++d)
                geo_block_size[i][d] = i == 0 ? (d == 0 ? opt.block : 4)
                                              : (d == 0 || d == 3 ? 2 : 1);
            if (i == 0) {
                nu_pre[i] = opt.pre;
                nu_post[i] = opt.post;
            } else {
                coarse_solver_tol[i] = opt.coarse_pct / 100.;
                mg_dslash_use_mma[i] = opt.mma >= 1;
                mg_transfer_use_mma[i-1] = opt.mma >= 2;
                mg_collapse_mrhs[i] = opt.mma == 3;
            }
        }
    }
    mass = m;
    kappa = -1.;
    check(std::getenv("CSW") != nullptr, "CSW not set");
    clover_csw = std::stod(std::getenv("CSW"));
    clover_coeff = 0.;
    dslash_type = QUDA_CLOVER_WILSON_DSLASH;
    fermion_t_boundary = QUDA_ANTI_PERIODIC_T;
    inv_type = rival == Rival::BiCGStab ? QUDA_BICGSTAB_INVERTER : QUDA_GCR_INVERTER;
    precon_type = QUDA_INVALID_INVERTER;
    matpc_type = QUDA_MATPC_EVEN_EVEN;
    solve_type = QUDA_DIRECT_PC_SOLVE;
    solution_type = QUDA_MAT_SOLUTION;
    gcrNkrylov = opt.restart;
    reliable_delta = 0.1;
    tol = 1e-10;
    tol_hq = 0.;
    prec = QUDA_DOUBLE_PRECISION;

    prec_sloppy = prec_refinement_sloppy = static_cast<QudaPrecision>(opt.precision);
    prec_precondition = static_cast<QudaPrecision>(opt.precondition);
    link_recon = QUDA_RECONSTRUCT_NO;
    link_recon_sloppy = link_recon_precondition = static_cast<QudaReconstructType>(opt.recon);
    setQudaPrecisions();
    if (inv_multigrid)
        setQudaMgSolveTypes();
}
static QudaInvertParam make_solver(Rival rival, int width) {
    auto solve = newQudaInvertParam();
    if (rival == Rival::MG) {
        setMultigridInvertParam(solve);
        // Caller must build, attach and destroy the hierarchy.
    } else {
        setInvertParam(solve);
        solve.inv_type_precondition = QUDA_INVALID_INVERTER;
        solve.preconditioner = nullptr;
    }
    solve.gamma_basis = QUDA_OPENQCD_GAMMA_BASIS;
    solve.mass_normalization = QUDA_MASS_NORMALIZATION;
    solve.compute_clover = 1;
    solve.compute_clover_inverse = 1;
    solve.maxiter = 1500;
    solve.compute_true_res = QUDA_BOOLEAN_TRUE;
    solve.num_src = solve.num_src_per_sub_partition = width;
    solve.use_init_guess = QUDA_USE_INIT_GUESS_NO;
    return solve;
}
