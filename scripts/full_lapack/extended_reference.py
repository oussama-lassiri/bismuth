"""Adapt the pinned OpenBLAS fixed-form BLAS reference sources."""

import re


def adapt_reference(code, original, name, promote):
    code = re.sub(rf"\b{original}\b", name, code, flags=re.IGNORECASE)
    # Normalize inconsistent routine names in XERBLA calls, not transposition flags.
    code = re.sub(r"(CALL\s+XERBLA\s*\(\s*)'[^']+'",
                  rf"\1'{name.upper():<6}'", code, flags=re.IGNORECASE)
    if promote:
        # GNU Fortran promotes REAL*8/COMPLEX*16 and the specific double
        # intrinsics (DBLE, DCMPLX, DIMAG, DCONJG, etc.). Keep the casts
        # explicit: changing DBLE or DCMPLX to a default-kind cast loses bits.
        code = re.sub(r"\bDCABS1\b", "qcabs1", code, flags=re.IGNORECASE)
    if name == "qgemv":
        # The reference computes INFO but omits the error exit.
        needle = "      IF( ( M.EQ.0 )"
        code = code.replace(needle, "      IF( INFO.NE.0 )THEN\n"
                            "         CALL XERBLA( 'QGEMV ', INFO )\n"
                            "         RETURN\n      END IF\n" + needle, 1)
    if name == "xqrot":
        # A legacy one-element dummy array is indexed up to N.
        code = code.replace("zx(1),zy(1),ztemp", "zx(*),zy(*),ztemp")
    if name == "qrotmg":
        # Multiplicative rescaling cannot bring an infinite value into range.
        code = code.replace("IF(.NOT. DD1 .GE. GAMSQ) GO TO 160",
                            "IF(DD1.GT.HUGE(DD1).OR..NOT.(DD1.GE.GAMSQ)) GO TO 160")
        code = code.replace("IF(.NOT. DABS(DD2) .GE. GAMSQ) GO TO 220",
                            "IF(DABS(DD2).GT.HUGE(DD2).OR..NOT.(DABS(DD2).GE.GAMSQ)) GO TO 220")
    if name in {"qgemm", "qgemv", "qgbmv", "qtrmm", "qtrmv", "qtrsm", "qtrsv",
                "qtbmv", "qtbsv", "qtpmv", "qtpsv", "xgemm", "xgemm3m"}:
        # OpenBLAS also accepts R (conjugate without transpose). For real
        # operands it is identical to N. Complex GEMM needs both flags.
        code = re.sub(r"LSAME\(\s*(TRAN[ASB]*|TR[AB])\s*,\s*'N'\s*\)",
                      r"(LSAME(\1,'N').OR.LSAME(\1,'R'))", code)
    if name in {"xgemm", "xgemm3m"}:
        code = re.sub(r"LSAME\((TR\w+),'C'\)",
                      r"(LSAME(\1,'C').OR.LSAME(\1,'R'))", code)
        # Only these subscripts occur on the no-transpose paths.
        code = code.replace("A(I,L)", "MERGE(DCONJG(A(I,L)),A(I,L),CONJA)")
        code = code.replace("B(L,J)", "MERGE(DCONJG(B(L,J)),B(L,J),CONJB)")
    return code
