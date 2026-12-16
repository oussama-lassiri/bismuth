"""Reconstruct the offline kit from a full local clone with the pinned refs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from review import SOURCE_IDS, BUILD_SOURCES


def build(repo, dest):
    base = Path(__file__).resolve().parent
    expected = (base/'BUILD_SOURCES.sha256').read_bytes()
    if hashlib.sha256(expected).hexdigest() != BUILD_SOURCES:
        raise ValueError('Wrong source manifest')
    revs = json.loads((base/'revisions.json').read_text())
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        kit = Path(temp)/'kit'
        kit.mkdir()
        for line in (base/'SHA256SUMS').read_text().splitlines():
            digest,name = line.split('  ')
            path = Path(name)
            if len(path.parts)==1:
                data = (base/path).read_bytes()
            else:
                tag = path.parts[0]
                src = path.relative_to(tag)
                data = subprocess.check_output(['git','-C',str(repo),'show',revs[tag]+':'+str(src)])
                if str(src)=='src/lib.rs':
                    data += f'\n#[doc(hidden)]\npub const BUW_SOURCE_ID: &str = "{SOURCE_IDS[tag]}";\n'.encode()
            if hashlib.sha256(data).hexdigest()!=digest:
                raise ValueError('Source mismatch '+name)
            target = kit/path
            target.parent.mkdir(exist_ok=True,parents=True)
            target.write_bytes(data)
        (kit/'SHA256SUMS').write_bytes((base/'SHA256SUMS').read_bytes())
        if dest.exists():
            raise FileExistsError(dest)
        kit.rename(dest)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
