"""One private working directory per experiment. No scheduler calls."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from analyze import analyze, plan, require, validate


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def command(row, smoke):
    env = os.environ.copy()
    diag = row['phase'] == 'diagnostic'
    t = 16 if diag else 8*(int(row['block'])+1)
    if smoke:
        env['QUDA_ENABLE_TUNING'] = '0'
    else:
        env['QUDA_ENABLE_TUNING'] = '1'
    if row['solver'] == 'Poly8':
        kind = 'timed' if diag else 'clean'
        cmd = ['bin/bench_openblas_'+kind]
        env['EXPECT_ENGINE'] = str(Path('bin/lib'+kind+'.so').resolve())
    else:
        env['EXPECT_ENGINE'] = str(Path(env['QUDA_BUILD'], 'lib/libquda.so').resolve())
        cmd = ['mpirun', '-np', '1']
        if not smoke or env.get('LOCAL_MPICH') != '1':
            cmd += ['--bind-to', 'none']
        cmd += ['env', 'LD_LIBRARY_PATH='+env['LD_LIBRARY_PATH'], 'bin/paired_quda']
    return cmd + ['0x526600' if smoke else row['field'], '8' if smoke else '24',
                  '0.15' if row['mass'] == 'charm' else '-0.33', row['batch_id'],
                  str(t//4 if smoke else t), row['solver'], row['width'], row['memory'],
                  row['pack']], env


def run(phase):
    smoke = phase == 'smoke'
    todo = (plan('rank')[:14]+plan('diagnostic')[:4] if smoke else plan(phase))
    folder = Path(phase)
    folder.mkdir()
    cache = folder/'tuning'
    cache.mkdir()
    os.environ['QUDA_RESOURCE_PATH'] = str(cache.resolve())
    hashes = {f: checksum(f) for f in (['0x526600'] if smoke else {r['field'] for r in todo})}
    require(len(set(hashes.values())) == len(hashes), 'duplicate fields')
    previous, seen, costs = {}, set(), {}
    deadline = int(os.environ.get('SLURM_JOB_END_TIME', '0'))
    path = folder/'visits.jsonl'
    with path.open('x') as stream, (folder/'first.csv').open('x') as first:
        print('batch,position,method,width,first_arm,cold_cache,setup_ms,mg_setup_ms,'
              'first_elapsed_ms,process_s,verify_ms_scored', file=first, flush=True)
        for i, row in enumerate(todo):
            if deadline and time.time()+300 >= deadline:
                raise RuntimeError('five-minute reserve: INCOMPLETE')
            batch, pos, method = row['batch_id'], row['order'], row['solver']
            label = batch+'-'+pos+'-'+method+'-'+row['width']
            arm = row['mass'], method, row['width']
            cold = method != 'Poly8' and not any(k[1] != 'Poly8' for k in seen)
            log = folder/(label+'.log')
            cmd, env = command(row, smoke)
            print('START', phase, i+1, '/', len(todo), label, 'cold_cache', cold, flush=True)
            t = time.monotonic()
            with log.open('x') as out:
                proc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
            wall = time.monotonic()-t
            lines = log.read_text(errors='replace').splitlines()
            if proc.returncode or lines.count('VISIT COMPLETE') != 1:
                print('\n'.join(lines[-20:]))
                raise RuntimeError(str(log)+' failed, exit '+str(proc.returncode))
            samples = [json.loads(s[9:]) for s in lines if s.startswith('DELIVERY ')]
            validate(row, samples, previous, smoke)
            copies = [s for s in lines if s.startswith('COPY ')]
            require(len(copies) == int(row['phase'] == 'diagnostic'), 'copy control')
            item = dict(row=row, samples=samples, field_sha=hashes['0x526600' if smoke else row['field']],
                        process_s=wall, cold_cache=cold, first_arm=arm not in seen,
                        copy=copies, job=os.environ.get('SLURM_JOB_ID'), device=os.getenv('DEVICE'))
            print(json.dumps(item, allow_nan=False), file=stream, flush=True)
            warm, score = samples[:2]
            print(batch, pos, method, arm[2], int(arm not in seen), int(cold),
                  warm['setup_ms'], warm.get('mg_setup_ms', ''), warm['elapsed_ms'], wall,
                  score['verify_ms'], sep=',', file=first, flush=True)
            print('CHECKED', label, 'workers', score['workers'], 'verify_ms', score['verify_ms'],
                  'process_s', round(wall, 3), 'first_ms', warm['elapsed_ms'],
                  'max_error', max(score['cpu']), flush=True)
            seen.add(arm)
            # Replace cold warmup cost with the fresh delivery for a lower estimate.
            costs[arm] = (max(0, wall+(score['delivery_ms']-warm['delivery_ms'])/1000), wall)
            if not smoke and (i+1 == len(todo) or todo[i+1]['batch_id'] != batch):
                keys = [(r['mass'], r['solver'], r['width']) for r in todo[i+1:]]
                if all(k in costs for k in keys):
                    print('BUDGET', batch, 'remaining_s_warmup_adjusted_and_raw',
                          [round(sum(costs[k][j] for k in keys)) for j in (0, 1)],
                          'available_s', round(deadline-time.time()-300) if deadline else None,
                          'setup (including any tuning) retained in estimates', flush=True)
    if smoke:
        print('SMOKE PASS', len(todo), 'visits, both masses, nine QUDA Charm arms, 16 workers')
    else:
        analyze(path, phase)


if __name__ == '__main__':
    phase = sys.argv[1]
    require(phase in ('smoke', 'diagnostic', 'rank'), 'unknown phase')
    try:
        run(phase)
    except Exception:
        print('INCOMPLETE', phase, flush=True)
        raise
