// Rebuild from the original full sources if training or application fails.
// CUDA failures are fatal. No such retry earns a benchmark result.
if (rc == 1 || rc == -3) {
    ctx->bypass = true;
    ++ctx->plan.retries;
    ++mode_changes;
    rc = solve_full_dev_locked(ctx, 16, 4, 1e-10, 1500, worst, mv, rst, inner);
    ctx->bypass = false;
}
++ctx->plan.tiles;
