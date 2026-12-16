"""Run on a v5 four-worker quick smoke return. Mutates only a private copy."""
import csv
import json
import shutil
import sys
import tempfile
import numpy as np
from pathlib import Path
from review import BUILD_SOURCES, SOURCE_IDS, compare_errors, load_reference, provenance_pending, read, review, sha


def test(path):
    assert provenance_pending({'source':'supplied, provenance requires review'})
    assert not provenance_pending({'source':'generated control'})
    meta = read(path)[0]
    assert meta['case']=='smoke' and meta['quick'] and len(meta['affinity'])==4 and 'ob' in meta['libs']
    try:
        review([path])
    except SystemExit as err:
        assert err.code in (1,2), err.code
    else:
        raise AssertionError('unresolved quick return exited successfully')
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)/'return'
        shutil.copytree(path,folder)
        metadata = folder/'metadata.json'
        shutil.copyfile(path.parent/'reference.csv',folder.parent/'reference.csv')
        for raw in path.parent.glob('[0-9]*.*.bin'):
            shutil.copyfile(raw,folder.parent/raw.name)
        assert read(folder)[6]

        def reject(file, alter, why):
            p = folder/file
            original = p.read_bytes()
            try:
                p.write_text(alter(original.decode()))
                try:
                    read(folder)
                except ValueError as err:
                    if why not in str(err):
                        raise
                    print('rejected', why)
                else:
                    raise AssertionError('accepted '+why)
            finally:
                p.write_bytes(original)

        want = (np.arange(441,dtype=np.longdouble)+np.longdouble('0.1')).astype(np.clongdouble)
        want += np.clongdouble('0.2j')
        got = want.astype(np.complex128)
        absolute = np.abs(got.astype(np.clongdouble)-want)
        relative = absolute/np.abs(want)
        error_path = folder/'replay.errors.csv'
        np.savetxt(error_path,np.column_stack([absolute,relative]),delimiter=',',
                   header='absolute,relative',comments='')
        compare_errors(error_path,got,want)
        original = error_path.read_text()
        try:
            rows = original.splitlines()
            fields = rows[1].split(',')
            fields[0] = str(float(fields[0])+1)
            rows[1] = ','.join(fields)
            error_path.write_text('\n'.join(rows)+'\n')
            try:
                compare_errors(error_path,got,want)
            except ValueError as err:
                assert 'error evidence mismatch' in str(err), err
                print('rejected error evidence mismatch')
            else:
                raise AssertionError('accepted forged error evidence')
        finally:
            error_path.unlink()

        reference = folder.parent/'reference.csv'
        reference.rename(folder.parent/'saved.csv')
        fmt = lambda x: np.format_float_scientific(
            x,precision=36,unique=False,trim='k')
        with reference.open('x') as out:
            print('real,imag',file=out)
            for z in want:
                print(fmt(z.real)+','+fmt(z.imag),file=out)
        loaded = load_reference(folder,{'reference_sha256':sha(reference)},1)
        assert np.array_equal(loaded,want.reshape(1,441))
        try:
            load_reference(folder,{'reference_sha256':'0'*64},1)
        except ValueError as err:
            assert 'reference digest mismatch' in str(err), err
            print('rejected reference digest mismatch')
        else:
            raise AssertionError('accepted forged reference digest')
        reference.unlink()
        (folder.parent/'saved.csv').rename(reference)

        capture = folder.parent/'0.stream.bin'
        saved=capture.read_bytes()
        capture.write_bytes(b'forged output')
        try:
            try:
                read(folder)
            except ValueError as err:
                assert 'capture digest mismatch' in str(err), err
                print('rejected capture digest mismatch')
            else:
                raise AssertionError('accepted forged raw capture')
        finally:
            capture.write_bytes(saved)

        for file, before, after, why in [
            ('metadata.json','ed741822','aaaaaaaa','integrated revision mismatch'),
            ('0.integrated.log',SOURCE_IDS['integrated'],'0'*64,'binary/source identity mismatch'),
            ('0.stream.log','engine=bismuth','engine=ob-outer','log cell mismatch'),
            ('0.stream.log','pool_threads=4','pool_threads=3','worker budget mismatch'),
            ('0.ob-inner.log','vendor_threads=4','vendor_threads=1','vendor budget mismatch'),
            ('0.stream.log','tables=1','tables=6','log tables mismatch'),
            ('0.stream.log','reps=1','reps=5','log sample count'),
            ('metadata.json','F_single.bin','F_other.bin','missing input digest'),
            ('metadata.json','a56c9e7f','00000000','draft revision mismatch'),
            ('metadata.json','build/profile/','build/prior/','invalid binary record'),
            ('metadata.json','generated control','unspecified','source label mismatch'),
            ('metadata.json','release: 1.100.1','release: 1.100.2','compiler identity mismatch'),
            ('0.stream.log',SOURCE_IDS['stream'],'0'*64,'binary/source identity mismatch')
        ]:
            reject(file,lambda s:s.replace(before,after),why)
        def wrong_source_identity(s):
            data=json.loads(s)
            data['source_ids']['stream']='0'*64
            return json.dumps(data,indent=2)
        reject('metadata.json',wrong_source_identity,'source identity manifest mismatch')
        def wrong_build_sources(s):
            data=json.loads(s)
            data['build_sources']='0'*64
            return json.dumps(data,indent=2)
        reject('metadata.json',wrong_build_sources,'build source manifest mismatch')
        reject('0.stream.log',lambda s:s+'\n'+s,'duplicate driver result')
        for key, new, why in [
            ('median_ms','0.001','log timing mismatch'), ('peak_mib','0.01','log peak mismatch'),
            ('process_sec','0.000001','invalid first call'), ('worst','441','worst entry mismatch'),
            ('max_rel','1','maximum error mismatch'), ('max_abs','1','maximum error mismatch')
        ]:
            def edit(s):
                rows=list(csv.reader(s.splitlines()))
                rows[1][rows[0].index(key)]=new
                return ''.join(','.join(row)+'\n' for row in rows)
            reject('results.csv',edit,why)
        def overlap(s):
            rows=[json.loads(line) for line in s.splitlines()]
            rows[1][3]['time']=rows[0][3]['time']
            return ''.join(json.dumps(row)+'\n' for row in rows)
        reject('telemetry.jsonl',overlap,'overlapping processes')

        def telemetry_edit(field,value):
            def edit(s):
                rows=[json.loads(line) for line in s.splitlines()]
                rows[0][3][field]=value
                return ''.join(json.dumps(row)+'\n' for row in rows)
            return edit
        reject('telemetry.jsonl',telemetry_edit('load',[-1.0,0.0,0.0]),'invalid load telemetry')
        reject('telemetry.jsonl',telemetry_edit('thermal',{'cpu':42.5}),'invalid thermal telemetry')
        reject('telemetry.jsonl',telemetry_edit('throttle',{'cpu':-1}),'invalid throttle telemetry')
        reject('telemetry.jsonl',telemetry_edit('extra',{}),'invalid telemetry fields')
        def wrong_assessment(s):
            rows=list(csv.reader(s.splitlines()))
            j=rows[0].index('throttle')
            rows[1][j]='increased' if rows[1][j]=='unchanged' else 'unchanged'
            return ''.join(','.join(row)+'\n' for row in rows)
        reject('results.csv',wrong_assessment,'throttle assessment mismatch')


if __name__=='__main__':
    test(Path(sys.argv[1]))

