enum class Rival { MG, BiCGStab, GCR };
static void configure(Rival rival, double m) {
    inv_multigrid = rival == Rival::MG;
    if (inv_multigrid) {
        setQudaDefaultMgTestParams();
        mg_levels = 2;
    }
    mass = m;
    kappa = -1.;
    clover_csw = 1.769;
    clover_coeff = 0.;
    dslash_type = QUDA_CLOVER_WILSON_DSLASH;
    fermion_t_boundary = QUDA_ANTI_PERIODIC_T;
    inv_type = rival == Rival::BiCGStab ? QUDA_BICGSTAB_INVERTER : QUDA_GCR_INVERTER;
    precon_type = QUDA_INVALID_INVERTER;
    matpc_type = QUDA_MATPC_EVEN_EVEN;
    solve_type = QUDA_DIRECT_PC_SOLVE;
    solution_type = QUDA_MAT_SOLUTION;
    gcrNkrylov = 8;
    reliable_delta = 0.1;
    tol = 1e-10;
    tol_hq = 0.;
    prec = QUDA_DOUBLE_PRECISION;
    
    const char *arm = std::getenv("CHARM_QUDA");
    check(arm && ((rival == Rival::MG && m == -0.33 && string(arm) == "SINGLE") || (rival == Rival::BiCGStab && m == 0.15)) &&
          (string(arm) == "SINGLE" || string(arm) == "HALF"), "invalid Charm precision arm");
    prec_sloppy = prec_refinement_sloppy =
        string(arm) == "HALF" ? QUDA_HALF_PRECISION : QUDA_SINGLE_PRECISION;
    prec_precondition = QUDA_HALF_PRECISION;
    link_recon = QUDA_RECONSTRUCT_NO;
    link_recon_sloppy = link_recon_precondition = QUDA_RECONSTRUCT_12;
    setQudaPrecisions();
    if (inv_multigrid)
        setQudaMgSolveTypes();
}
static QudaInvertParam make_solver(Rival rival, int width) {
    auto solve = newQudaInvertParam();
    if (rival == Rival::MG) {
        setMultigridInvertParam(solve);
        // Caller must build, attach and destroy the two-level hierarchy.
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
