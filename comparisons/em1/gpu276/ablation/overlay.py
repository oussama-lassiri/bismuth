"""Generate a private diagnostic engine. Never patch the scored engines."""
from pathlib import Path

dest = Path("ab-bin")
src = Path("replay-src")


def edit(path, *replacements):
    text = path.read_text()
    for before, after in replacements:
        if text.count(before) != 1:
            raise ValueError(f"{path}: anchor changed: {before}")
        text = text.replace(before, after)
    (dest / path.name).write_text(text)


edit(src / "state.cuh", ("struct Replay {", """
struct Replay {
    bool gmres=false;
    int forced = -1, cap = 0, iterations = 0;
    double norms[16]{};
    struct Group {
        int offset, count;
        double rel[16];
    };
    std::vector<Group> trace;
    void refresh(const double *rn2, const double *bn) {
        for (int j=0; j<16; ++j) trace.back().rel[j]=std::sqrt(rn2[j])/bn[j];
    }"""))
edit(src / "teacher.inc", ("    if (!learn", """
    std::copy_n(bn,16,ctx->plan.norms);
    if (ctx->plan.forced >= 0) lane=ctx->plan.forced;
    if (!learn"""))
edit(src / "train.cuh",
     ("static bool learn(", '#include "arnoldi.cuh"\nstatic bool learn('),
     ("    List A, B, O;", '#include "arnoldi.inc"\n    List A, B, O;'),
     ("A.push_back(al);", "++ctx->plan.iterations; A.push_back(al);"))
edit(src / "cycle.inc",
     ("    int need =", "    if (plan.cap) span=plan.cap;\n    int need ="),
     ("    cursor += count;", "    plan.trace.push_back({cursor,count,{}});\n    cursor += count;"))
# The first refresh is the initial defect, not the result of a group.
refresh = "CK_CLEAN(launch_f64()); CK_CLEAN(launch_sub_n2(rn2));"
edit(Path("bin/replay/clean.inc"), *[
    (prefix + refresh, prefix + refresh + " if (replaying) ctx->plan.refresh(rn2,bn);")
    for prefix in ("if (restarts > 1) { ", "if (updated) { ")])
# No Duet rescue: a failed experiment must never borrow a timing or residual.
(dest / "entry.inc").write_text("++ctx->plan.tiles;\n")
