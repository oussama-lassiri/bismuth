if (replaying && restarts == 1 && ctx->plan.weights.empty()) {
    auto begin = std::chrono::steady_clock::now();
    int lane = int(std::max_element(bn, bn + 16) - bn);
    if (!learn(ctx, lane)) {
        rc = 1;
        goto cleanup;
    }
    ctx->plan.lane = lane;
    ctx->plan.train_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}
if (replaying && (max_rel > 100. || restarts > 64)) {
    rc = 1;
    goto cleanup;
}
