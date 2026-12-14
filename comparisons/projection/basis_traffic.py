"""Model H2D basis bytes for a fixed resident subset. No GPU timing or allocation."""
from dataclasses import dataclass


MIB = 1 << 20


@dataclass(frozen=True)
class Slice:
    spatial: int
    times: int
    modes: int
    rhs: int
    batch: int

    def plan(self, extra_bytes):
        """extra_bytes excludes the solver, active staging buffers and safety margin."""
        if min(self.spatial,self.times,self.modes,self.rhs,self.batch) <= 0 or extra_bytes < 0:
            raise ValueError('invalid workload or extra capacity')
        panel = 3*self.spatial**3*self.modes*16
        groups = (self.rhs+self.batch-1)//self.batch
        keep = min(self.times,extra_bytes//panel)
        copies = keep + groups*(self.times-keep)
        return keep,keep*panel,copies,copies*panel


if __name__ == '__main__':
    case = Slice(24,48,200,800,16)
    assert case.plan(0)[-1] == 318_504_960_000
    assert case.plan(8*1024*MIB)[-1] == 6_370_099_200
    assert Slice(2,3,1,5,2).plan(384) == (1,384,7,2688)
    print('extra_MiB,resident,bytes_reserved,copies,basis_H2D_bytes')
    for budget in (0,512,1024,2048,3072,6144):
        print(budget,*case.plan(budget*MIB),sep=',')
