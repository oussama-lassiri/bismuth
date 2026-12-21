"""Recompute the independent teacher/span screen from raw groups; no selection."""
import itertools
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

TEACHERS = {-1: 'norm', 0: 'LapH0', 7: 'LapH7', 8: 'random0'}
ARMS = list(itertools.product(TEACHERS, (0, 20, 40, 80))) + [(-2,40)]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def vector(text):
    v = json.loads(text)
    require(len(v) == 16 and all(math.isfinite(x) and x >= 0 for x in v), 'bad lane')
    return v


def parse(path, n, mass, spin, engine, hashes):
    raw = path.read_text().splitlines()
    require(raw[-1] == 'END PROBE' and len([s for s in raw if s.startswith('LOADED ')]) == 2,
            f'incomplete {path}')
    suffix = "ab-bin" if engine == "probe" else "bin/" + engine
    require(raw[0].endswith("/" + suffix + "/lib269_clean.so"), "wrong library")
    lines = iter(s for s in raw if not s.startswith('LOADED '))
    arms = ARMS if engine == 'probe' else [(-1, 0)]
    if spin == 1:
        arms = arms[::-1]
    if spin == 2 and engine == 'probe':
        arms = arms[7:] + arms[:7]
    results = {}
    for forced, cap in arms:
        key = (forced, cap)
        tiles = []
        prev = None
        for tile in (0, 1):
            tag, digest = next(lines).rsplit(' ', 1)
            require(tag == f'TILE {n} {mass} {spin} {engine} {forced} {cap} {tile}', 'schedule')
            require(re.fullmatch('[a-f0-9]{64}', digest) and
                    hashes.setdefault((spin,tile),digest) == digest, 'source mismatch')
            line = next(lines)
            groups = []
            if engine == 'probe':
                label, lane, it, length, residual, train, number, norms = line.split()
                lane, it, length = map(int,(lane,it,length))
                require(label == 'PLAN' and int(number) == tile+1, 'plan index')
                norms = vector(norms)
                line = next(lines)
                while line.startswith('GROUP '):
                    _, pos, count, values = line.split()
                    groups.append((int(pos), int(count), values))
                    line = next(lines)
                if line in ('REJECT rc=1 changes=0','REJECT rc=-3 changes=0'):
                    print('REJECTED',path,key,tile,line)
                    tiles = []
                    break
                expected = norms.index(max(norms)) if forced == -1 else max(forced,0)
                require(min(norms)>0 and lane == expected and 0 < it <= 384 and length == (it if forced == -2 else 2*it)
                        and 0 <= float(residual) <= 3.1e-11 and 0 < float(train) < math.inf,
                        'teacher or degree')
                plan = (lane,it,residual,train,norms)
                require(not tile or plan == prev, 'plan retrained on transfer')
                prev = plan
            elif engine == 'replay':
                require(line.startswith('LEARNED '),'missing stock plan')
                p = dict(item.split('=') for item in line.split()[1:])
                require(int(p['tiles']) == tile+1 and int(p['retries']) == 0 and
                        0 <= float(p['residual']) <= 3.1e-11, 'stock retry/residual')
                line = next(lines)
            require(line.startswith('VERIFY workers=16 ') and ' errors=' in line,'verification')
            checked = vector(line.split(' errors=')[1])
            result = next(lines)
            require(result.startswith('RESULT '),'missing result')
            row = json.loads(result[7:])
            require(row['workers'] == 16 and row['cpu'] == checked and max(checked) <= 1e-10
                    and 0 <= row['worst'] <= 1e-10 and
                    all(0 < row[k] < math.inf for k in ('mv','rst','inner','api','verify_ms')),
                    'invalid solution/clock')
            if engine == 'probe':
                cursor = 0
                limit = cap or min(80, max(8, math.ceil(length/(4 if length<80 else 5))))
                require(0 < len(groups) == row['rst']-1 <= 64 and
                        sum(g[1]-1 for g in groups)==row['mv'], 'shift accounting')
                previous = 1.
                growth = 0
                first = None
                for pos, count, values in groups:
                    require(pos == cursor and 0<count<=min(length-cursor,limit), 'group range')
                    rel = vector(values)
                    cursor = (pos+count)%length
                    growth += max(rel)>previous
                    previous = max(rel)
                    if not cursor and first is None:
                        first = [max(rel[:4]),max(rel[8:])]
                require(previous <= 4e-11, 'missing terminal defect')
                row.update(lane=lane, degree=length, train=float(train), first=first,
                           grew=growth, groups=len(groups))
            tiles.append(row)
        results[key] = tiles
    require(list(lines) == ['END PROBE'], 'trailing rows')
    return results


def report(root, n=24, rounds=3):
    mode_lines = (root/'modes.log').read_text().splitlines()
    require(len(mode_lines)==3, 'missing modes')
    for time, line in zip((n,2*n-1),mode_lines[1:]):
        tag,t,k,err,orth,*values = line.split()
        eig = list(map(float,values))
        require(tag=='MODES' and int(t)==time and 0<int(k)<=512 and 0<=float(err)<=1e-9
                and 0<=float(orth)<=1e-10 and len(eig)==8 and all(0<=v<=12 for v in eig)
                and eig==sorted(eig),'uncertified modes')
    hashes = {}
    all_rows = []
    for mass in ('light','charm'):
        def load(engine):
            return [parse(root/f'{mass}-{i}-{engine}.log',n,mass,i,engine,hashes)
                    for i in range(rounds)]
        duet, stock, probe = map(load,('duet','replay','probe'))
        for engine, data in zip(('Duet','stock'),(duet,stock)):
            rows = [r[(-1,0)] for r in data]
            all_rows.extend(itertools.chain.from_iterable(rows))
            print('CONTROL',mass,engine,'train_tile_K',[p[0]['mv'] for p in rows],
                  'transfer_K',[p[1]['mv'] for p in rows])
        for key in ARMS:
            name = ('GMRES-LapH0' if key[0]==-2 else TEACHERS[key[0]]) + '/' + str(key[1] or 'auto')
            pairs = [p[key] for p in probe]
            all_rows.extend(itertools.chain.from_iterable(pairs))
            if not all(pairs):
                print('ABLATION',mass,name,'INVALID incomplete pair(s)')
                continue
            train, transfer = zip(*pairs)
            def ratio(metric, tile):
                return median(p[tile][metric]/d[(-1,0)][tile][metric]
                              for p,d in zip(pairs,duet))
            def med(col, data=transfer):
                return median(r[col] for r in data)
            api = ratio('api',1)
            two_tile = median((a['api']+b['api']) / sum(x['api'] for x in d[(-1,0)])
                              for (a,b),d in zip(pairs,duet))
            # Never substitute the end of a partial pass for the end of a full pass.
            first = ['NA','NA']
            if all(p['first'] for p in transfer):
                first = [f'{median(p["first"][i] for p in transfer):.3g}' for i in (0,1)]
            print('ABLATION',mass,name,'lanes',','.join(str(r['lane']) for r in train),
                  'degree',med('degree'),'degree/DuetK',f'{ratio_degree(train,duet):.4f}',
                  'train_ms',round(med('train'),3),'transfer_K',med('mv'),'refresh',med('groups'),
                  'grew',med('grew'),'pass1_L0-3/random',*first,
                  'K/Duet',round(ratio('mv',1),4),'first_api/Duet',round(ratio('api',0),4),
                  'transfer_inner/Duet',round(ratio('inner',1),4),
                  'both_api/Duet',round(two_tile,4),'transfer_api/Duet',round(api,4),'le90',api<=.90,'le85',api<=.85)
    require(len(set(hashes.values()))==2*rounds,'repeated sources')
    print('ABLATION completed_pairs',len(all_rows)//2,'of',38*rounds,
          'max_CPU',max(max(r['cpu']) for r in all_rows),'diagnostic only')


def ratio_degree(train,duet):
    return median(r['degree']/d[(-1,0)][0]['mv'] for r,d in zip(train,duet))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        report(Path("ab-results"))
    else:
        report(Path(sys.argv[1]), *map(int,sys.argv[2:]))
