"""One engine per process. Never include a solution or input in the return bundle."""
import csv
import os
from pathlib import Path
import subprocess as sp
import numpy as np
from build import sha


def reading(cpus):
    vals = []
    for c in cpus:
        root = Path('/sys/devices/system/cpu')/f'cpu{c}'
        for key in ('cpufreq/scaling_cur_freq','thermal_throttle/core_throttle_count'):
            try:
                vals.append(int((root/key).read_text()))
            except (OSError,ValueError):
                vals.append(None)
    def aggregate(numbers, fn):
        return fn(numbers) if None not in numbers else 'NA'
    return aggregate(vals[::2],min),aggregate(vals[1::2],sum)


def trials(log, folder, engines, case, job, cpus, passes):
    name,head,tail,want,digests = job
    if not np.isfinite(want).all():
        raise ValueError('nonfinite reference')
    print(f'{name}, {len(cpus)} CPU(s), {len(engines)*passes} processes', flush=True)
    env = dict(os.environ)
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','BLIS_NUM_THREADS',
              'OMP_THREAD_LIMIT','GOTO_NUM_THREADS'):
        env[k] = str(len(cpus))
    env.update(OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', MKL_INTERFACE_LAYER='LP64')
    mask = ','.join(map(str,cpus))
    for rd in range(passes):
        rot = (rd//2)%len(engines)
        order = engines[rot:]+engines[:rot]
        for pos,tag in enumerate(order[::(-1)**rd]):
            out = folder/'result.bin'
            exe = folder/tag/case/'bench_openblas'
            before = reading(cpus)
            rows = sp.check_output(['taskset','-c',mask,exe,*head,out,*tail],env=env,text=True).splitlines()
            after = reading(cpus)
            got = np.fromfile(out,'<c16')
            digest = sha(out)
            out.unlink()
            if got.shape!=want.shape or not np.isfinite(got).all():
                raise RuntimeError('invalid result')
            err = abs(got-want)
            rel = np.divide(err,abs(want),out=np.where(err==0,np.longdouble(0),np.longdouble('inf')),
                            where=want!=0)
            failed = np.flatnonzero(rel>1e-12)
            if case!='projection':
                rows = rows[1:]
            if len(rows)!=4:
                raise RuntimeError('missing timings')
            for i,parts in enumerate(csv.reader(rows)):
                it,ms,rss = parts if case=='projection' else (parts[1],parts[2],parts[4])
                if int(it)!=i or not 0<float(ms)<float('inf') or int(rss)<=0:
                    raise RuntimeError('invalid timing')
                log.writerow([name,mask,rd,pos,tag,i,ms,rss,parts[3] if case!='projection' else 'NA',
                              len(want),max(err),max(rel),len(failed),'+'.join(map(str,failed)),digest,
                              '+'.join(digests),*before,*after])


HEADER = ('case cpus pass slot engine iteration ms peak_kib scratch_bytes entries max_abs max_rel '
          'failed failed_indices output_sha256 input_sha256 min_khz_before throttle_before '
          'min_khz_after throttle_after').split()
