"""Audit screening against new exact failures. Never change locked values."""
import numpy as np
from pathlib import Path
import csv,sys
from fractions import Fraction
from finalscore import load,errors
import exact
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('case,index,mask,screen_ratio,alt_available,rational_re,rational_im,locked_floor,locked_must_fail,alternate_rel,alternate_bad,extended_rel'.split(','))
out=csv.writer(open('digit-common.csv','w'),lineterminator='\n')
out.writerow('case,index,engine,exact_relative,strict_fail'.split(','))
for p in sorted(Path('new-alt').glob('*.log')):
    case=p.stem
    root,=Path(case).glob('s3_nev*')
    n=exact.math.isqrt((root/'F_single.bin').stat().st_size//16)
    lines=p.read_text().splitlines()
    def rows(tag):
        items=[x[len(tag)+1:].split(',') for x in lines if x.startswith(tag+' ')]
        return {int(i):values for t,i,*values in items if t=='0'}
    probes,masks,alts=map(rows,('PROBE','MASK','ALTERNATE'))
    assert len(probes)==len(masks)==441
    previous=np.fromfile(p.with_suffix('.bin'),'<c16')
    reference=load(case,0)
    assert previous.tobytes()==Path(f'digit-fresh/{case}.0.dig6.bin').read_bytes()
    bad=set(np.flatnonzero(abs(previous-reference)>np.longdouble('1e-12')*abs(reference)))
    for i in sorted(bad|set(alts)):
        target=exact.trace(exact.project(root,n,24,'single',False,i%21),exact.project(root,n,16,'single',True,i//21))
        mask=int(masks[i][0])
        value=(previous[i].real,previous[i].imag)
        floor=sum((Fraction(float(value[k]))-target[k])**2 for k in (0,1) if mask&(1<<k))
        alt=exact.errors(alts[i],target) if i in alts else ('-','-')
        approx=[np.longdouble(str(v.numerator))/np.longdouble(str(v.denominator)) for v in target]
        ref=reference[i]
        diff=np.hypot(ref.real-approx[0],ref.imag-approx[1])/abs(ref)
        w.writerow([case,i,mask,probes[i][0],i in alts,*target,float(floor/exact.norm(target))**.5,
                    floor*10**24>exact.norm(target),*alt,diff])
        for path in sorted(Path('digit-fresh').glob(f'{case}.0.*.bin')):
            z=np.fromfile(path,'<c16')[i]
            assert path.read_bytes()==Path(str(path).replace('.0.','.1.')).read_bytes()
            out.writerow([case,i,path.name.split('.')[2],*exact.errors((z.real,z.imag),target)])
        sys.stdout.flush()
