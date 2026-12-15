"""Generate a diagnostic CUDA source variant. Never use these logs for speed rankings."""
from pathlib import Path
import sys,shutil,hashlib
source,out=map(Path,sys.argv[1:])
sha=hashlib.sha256(source.read_bytes()).hexdigest()
prefetch='48a3d1e5dca485edbae3ab9b72a1f1e93ddc88de25fd8fa0d5f2483d430bc5ab'
if sha==prefetch:
    for name,digest in [
        ('schedule.hpp','f4a6a9f83331ae3a9d46bc2e5f86c226fec623085bf0556c75b66e91ddb3f74e'),
        ('projection_group.hpp','49edab2016084921431aad420ae9883f328cf7504d80260d39ef99fadca6113e')]:
        if hashlib.sha256((source.parent/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('mismatched prefetch header '+name)
if sha not in {
    prefetch,
    '0f20523143696c3f530155bb2a7612f143421fbb08e59b376b6564e38fe3e2f9',
    '71bafe95aef8d8871d1115ca6d229cd2ab83aa92036e4f113cbc6dfe749691df'}:
    raise ValueError('unknown CUDA source revision')
out.mkdir()
for name in ['schedule.hpp','projection_group.hpp']:
    file=source.parent/name
    if file.exists():shutil.copyfile(file,out/name)
s=source.read_text()
a=s.index('static int solve_full_dev_locked(')
b=s.index('\n}',a)
solver=s[a:b]
needle='        bad = bad || !std::isfinite(rel);'
assert solver.count(needle)==1
solver=solver.replace(needle,'''        std::fprintf(stderr, "RHS local=%d rel=%.17g\\n", r, rel);
'''+needle)
s=s[:a]+solver+s[b:]
a=s.index('int dirac_gpu_distill_slice(')
b=s.index('\n}',a)
stage=s[a:b]
old='        if ((rk = solve_full_dev_locked(ctx, b_cur, prec_mode, tol, max_iters, &mr, nullptr, nullptr, nullptr))'
assert stage.count(old)==1
stage=stage.replace(old,'''        int audit_mv=-1, audit_restarts=-1;
        if ((rk = solve_full_dev_locked(ctx, b_cur, prec_mode, tol, max_iters, &mr, &audit_mv, &audit_restarts, nullptr))''')
needle='        worst = worst_of(worst, mr);'
assert stage.count(needle)==1
stage=stage.replace(needle,'''        std::fprintf(stderr, "BATCH source=%d base=%d width=%d rc=%d max=%.17g matvecs=%d restarts=%d\\n",
                     t_src,r0,b_cur,rk,mr,audit_mv,audit_restarts);
'''+needle)
(out/'dirac_gpu.cu').write_text(s[:a]+stage+s[b:])
