"""Mutation tests on a real successful run, in a disposable copy."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
import sys
import tempfile

from report import report


def check(root, n, rounds):
    def run():
        with redirect_stdout(io.StringIO()) as out:
            report(root,n,rounds)
        return out.getvalue()

    assert 'INVALID' not in run()
    path = root/'light-0-probe.log'
    original = path.read_text().splitlines()
    for prefix, mutate in [
        ('GROUP ',lambda s: ''),
        ('GROUP ',lambda s: s.replace('GROUP 0 ', 'GROUP 1 ')),
        ('GROUP ',lambda s: s.replace('[','[NaN,',1).rsplit(',',1)[0]+']'),
        ('PLAN ',lambda s: 'PLAN 8 ' + s.split(' ',2)[2] if s.split()[1]!='8'
                   else 'PLAN 0 ' + s.split(' ',2)[2]),
        ('TILE ',lambda s: s.rsplit(' ',1)[0] + ' ' + '0'*64),
        ('RESULT ',lambda s: s.replace('"mv":','"mv":9')),
        ('RESULT ',lambda s: s.replace('"worst":','"worst":0.001,"old":')),
        ('RESULT ',lambda s: s.replace('"cpu":[','"cpu":[NaN,')),
        ('END PROBE',lambda s: '')]:
        lines = original.copy()
        idx = next(i for i,s in enumerate(lines) if s.startswith(prefix))
        lines[idx] = mutate(lines[idx])
        path.write_text('\n'.join(filter(bool,lines))+'\n')
        try:
            run()
        except (ValueError, StopIteration):
            continue
        raise AssertionError(f'accepted corrupted {prefix}')
    print('PASS 9 negative evidence checks')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)/'copy'
        shutil.copytree(sys.argv[1],dest)
        check(dest,int(sys.argv[2]),int(sys.argv[3]))
