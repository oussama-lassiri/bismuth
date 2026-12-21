# Checks of the "Quartet / L2 slab / Q8 / Duet-MG" proposal (19 December 2026)

| Check | How | Result |
|---|---|---|
| Quartet against Duet | `quartet.py`: exact-arithmetic polynomials on full Arnoldi data of the real operator (`H/`, `../engine/H/`), 3 LapH columns per case | table reproduces for its synthetic ellipses; on the real operator the best Quartet found gains 2.2% (Charm), 2.5% (Light), 6.3% (Em1); GMRES bound in the same file |
| Auto-fit from 12-16 Arnoldi steps | same script | far worse than fixed weights on Em1 and Charm, diverges on Light |
| a = 2.625 on Em1 | GPU, em1-t38, tile 0 | converges: 170 K (a = 2.3: 142 K); a = 2.9: 351 K |
| 8-bit inner spinors | `duet-q8.cuh` = released `duet.cuh` with 32767 levels cut to 127, values still stored as halves | Em1 145 K / 5 corrections (16 bit: 150 / 4); Light 383, 369 / 7 (389, 373 / 5); Charm 43 / 5 (48, 45 / 4, 3). Convergence only: no speed was measured |
| Arithmetic floor on the A100 | FP instructions per site and lane from `cuobjdump`, 6912 lanes at 1.41 GHz | old 2.26 ms per K, new 1.59; measured old 2.75 |
| Memory floor at 1350 GB/s | bytes per kernel from source | old 1.48 ms per K, new 1.26 |
