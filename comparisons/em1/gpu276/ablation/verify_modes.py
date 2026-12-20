"""Optional local independent 16x8^3 check. NumPy only; not used by the Slurm kit."""
from pathlib import Path
import numpy as np


def main():
    n = 8
    shape = (2*n, n, n, n)
    with open('0x526600','rb') as f:
        assert tuple(np.fromfile(f,'<i4',4)) == shape
        f.seek(24)
        raw = np.fromfile(f,'<c16').reshape(-1,4,2,3,3)
    odd = np.indices(shape).sum(axis=0)%2 == 1
    links = np.zeros((*shape,3,3,3),complex)
    for mu in range(3):
        U = links[...,mu,:,:]
        U[odd] = raw[:,mu+1,0]
        backward = np.zeros_like(U)
        backward[odd] = raw[:,mu+1,1]
        U += np.roll(backward,-1,axis=mu+1)
    Q = np.fromfile('ab-bin/modes8','<c16').reshape(2,8,-1)
    lines = Path('ab-bin/modes8.log').read_text().splitlines()
    for i,t in enumerate((n,2*n-1)):
        vol = n**3
        ids = np.arange(vol).reshape(n,n,n)
        D = np.zeros((vol,3,vol,3),complex)
        for mu in range(3):
            D[ids,:,np.roll(ids,-1,axis=mu),:] = links[t,...,mu,:,:]
        D = D.reshape(3*vol,3*vol)
        L = 6*np.eye(3*vol) - D - D.T.conj()
        eig = np.linalg.eigvalsh(L)[:8]
        expected = np.array(lines[i+1].split()[5:],float)
        err = np.linalg.norm(L @ Q[i].T - eig*Q[i].T,axis=0).max()
        print('DENSE', t, 'eigenvalue_error', max(abs(eig-expected)), 'mode_error',err)
        assert err < 1e-9 and max(abs(eig-expected)) < 1e-10


if __name__ == '__main__':
    main()
