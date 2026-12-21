#!/usr/bin/env python3
"""Verify LAPACKE indefinite factor/solve drivers in row and column layouts."""
from abi_level3 import ct, itertools, np, Path, sys, load, ptr


def call(lib, name, row, upper, n, a, lda, piv, b=None, nrhs=0, ldb=1, work=None, lwork=0):
    func = getattr(lib, "LAPACKE_" + name)
    func.restype = ct.c_int
    args = [ct.c_int(101 if row else 102), ct.c_char(b"U" if upper else b"L"), ct.c_int(n)]
    if "trf" not in name:
        args.append(ct.c_int(nrhs))
    args += [ptr(a), ct.c_int(lda), ptr(piv)]
    if "trf" not in name:
        args += [ptr(b), ct.c_int(ldb)]
    if name.endswith("_work") and "trs" not in name:
        args += [ptr(work), ct.c_int(lwork)]
    return func(*args)


def stored(full, row, positive_padding, ld):
    n, m = full.shape
    storage = np.full((n, ld) if row else (ld, m), np.nan, dtype=full.dtype, order="C" if row else "F")
    storage[:n,:m] = full
    if positive_padding:
        assert np.isnan(storage[:,m:] if row else storage[n:]).all()
    return storage


def test(prefix, dtype, row, upper, low):
    n, lda, ldb, nrhs = 5, 8, 8, 2
    p = prefix + ("sy" if prefix in "sd" else "he")
    suffix = "_work" if low else ""
    h = np.diag(np.array([0,2,4,8,0], dtype=dtype))
    h[0,-1] = 2 if prefix in "sd" else 2-1j
    h[-1,0] = h[0,-1].conj()
    x = np.arange(n*nrhs, dtype=dtype).reshape(n,nrhs)
    if prefix in "cz":
        x += 2j
    a = stored(h, row, True, lda)
    b = stored(h @ x, row, True, ldb)
    inactive = np.ones(a.shape,bool)
    active = np.triu_indices(n) if upper else np.tril_indices(n)
    inactive[active] = False
    a[inactive] = np.nan
    for lib in (bismuth, reference):
        for driver in (False, True):
            af, bf = a.copy(order="K"), b.copy(order="K")
            if prefix in "cz" and lib is bismuth:
                af.imag[np.arange(n),np.arange(n)] = np.nan
            piv = np.zeros(n, dtype=np.int32)
            job = p + ("sv" if driver else "trf") + suffix
            if low:
                work = np.full(1, np.nan, dtype=dtype)
                assert call(lib,job,row,upper,n,None,lda,None,nrhs=nrhs,ldb=ldb,work=work,lwork=-1) == 0
                work = np.zeros(int(work[0].real), dtype=dtype)
            else:
                work = np.zeros(0,dtype=dtype)
            info = call(lib,job,row,upper,n,af,lda,piv,bf,nrhs,ldb,work,work.size)
            assert info == 0, (job,row,upper,info)
            assert (piv < 0).sum() == 2 and np.isnan(af[inactive]).all()
            if not driver:
                assert call(lib,p+"trs"+suffix,row,upper,n,af,lda,piv,bf,nrhs,ldb) == 0
            np.testing.assert_allclose(bf[:n,:nrhs], x, rtol=2e-6, atol=2e-6)
            np.testing.assert_array_equal(bf[:,nrhs:] if row else bf[n:], b[:,nrhs:] if row else b[n:])


def errors():
    a = np.eye(2, dtype=np.float64)
    piv = np.zeros(2,dtype=np.int32)
    work = np.zeros(1,dtype=np.float64)
    assert call(bismuth,"dsytrf",True,True,2,a,1,piv) == -5
    assert call(bismuth,"dsytrf_work",True,True,2,a,2,piv,work=work,lwork=0) == -8
    a[0,1] = np.nan
    assert call(bismuth,"dsytrf",True,True,2,a,2,piv) == -4
    a[0,1] = 0
    b = np.ones((2,2),dtype=np.float64)
    b[1,0] = np.nan
    assert call(bismuth,"dsysv",True,True,2,a,2,piv,b,2,2) == -8
    assert not piv.any()


if __name__ == "__main__":
    bismuth = load(sys.argv[1])
    reference = load(sys.argv[2] if len(sys.argv) > 2 else Path.home() / ".local/opt/openblas-0.3.34-lapack/lib/libopenblas.so")
    assert bismuth._handle != reference._handle and reference.openblas_get_config
    for prefix, dtype in zip("sdcz", (np.float32, np.float64, np.complex64, np.complex128)):
        for row, upper, low in itertools.product((False,True),repeat=3):
            test(prefix,np.dtype(dtype),row,upper,low)
    errors()
    print("LAPACKE indefinite factor and solve variants match OpenBLAS for both layouts")
