#!/usr/bin/env python3
"""Generate a quda_laph (develop e74c74b) input XML for one roster entry.

Everything not listed here is left at quda_laph's code defaults (see QLAPH.md).
Solver profiles (all: CUDAPrecision double, CUDASloppyPrecision from --sloppy):
  bicgstab   BICGSTAB, ReliableDelta --delta (quda_laph default 0.01)
  gcr        GCR, NKrylov --nkrylov (default 16 in quda_laph; we pass it), RestartDelta --delta
  mg         GCR_MULTIGRID, 2 levels, production-style E250/J250 settings:
             NKrylov 24, L0 null space S(=24), 500 setup iterations, L0 coarse 0.25/50,
             pre/post smoothing 0/8, coarsest 0.1/50, RunVerify false
  mg-defl    mg + TRLMDeflation on the coarsest level (--defl-nvec vectors, tol 1e-6,
             200 restarts, Chebyshev 16, cutoff 0.1, as in the E250/J250 inputs)
Eigenvectors: --evstub STUB reads STUB_level.k files (e.g. from basis_to_qlaph.py);
--compute-ev N computes them first with SMEAR_GAUGE_FIELD + SMEAR_QUARK_FIELD (stout
--stout-iter/--stout-rho, TRLM-3D) and, if --evstub is also given, writes them there.
"""
import argparse, os, re, sys


def gauge_block(a, indent):
    p = ' ' * indent
    return (f'{p}<GaugeConfigurationInfo>\n'
            f'{p}   <EnsembleName>{a.ensemble}</EnsembleName>\n'
            f'{p}   <FileFormat>CERN</FileFormat>\n'
            f'{p}   <ConfigType>WilsonImproved</ConfigType>\n'
            f'{p}   <FileName>{a.gauge}</FileName>\n'
            f'{p}   <ConfigNumber>{a.cfg}</ConfigNumber>\n'
            f'{p}   <MarkovChainNumber>{a.chain}</MarkovChainNumber>\n'
            f'{p}   <FermionTimeBC>{a.timebc}</FermionTimeBC>\n'
            f'{p}</GaugeConfigurationInfo>\n')


def smear_blocks(a, indent):
    p = ' ' * indent
    return (f'{p}<GluonStoutSmearingInfo>\n'
            f'{p}   <LinkIterations>{a.stout_iter}</LinkIterations>\n'
            f'{p}   <LinkStapleWeight>{a.stout_rho}</LinkStapleWeight>\n'
            f'{p}</GluonStoutSmearingInfo>\n'
            f'{p}<QuarkLaphSmearingInfo>\n'
            f'{p}   <LaphSigmaCutoff>{a.sigma}</LaphSigmaCutoff>\n'
            f'{p}   <NumberLaphEigvecs>{a.nev}</NumberLaphEigvecs>\n'
            f'{p}</QuarkLaphSmearingInfo>\n')


def inverter(a):
    p = ' ' * 9
    if a.solver == 'bicgstab':
        return (f'{p}<InverterInfo>\n{p}   <Name>BICGSTAB</Name>\n'
                f'{p}   <Tolerance>{a.tol}</Tolerance>\n{p}   <MaxIterations>{a.maxiter}</MaxIterations>\n'
                f'{p}   <ReliableDelta>{a.delta}</ReliableDelta>\n{p}</InverterInfo>\n')
    if a.solver == 'gcr':
        return (f'{p}<InverterInfo>\n{p}   <Name>GCR</Name>\n'
                f'{p}   <Tolerance>{a.tol}</Tolerance>\n{p}   <MaxIterations>{a.maxiter}</MaxIterations>\n'
                f'{p}   <NKrylov>{a.nkrylov}</NKrylov>\n{p}   <RestartDelta>{a.delta}</RestartDelta>\n'
                f'{p}</InverterInfo>\n')
    defl = ''
    if a.solver == 'mg-defl':
        defl = (f'{p}         <TRLMDeflation>\n'
                f'{p}            <NumVectors>{a.defl_nvec}</NumVectors>\n'
                f'{p}            <Tolerance>1.0e-06</Tolerance>\n'
                f'{p}            <MaxIterations>200</MaxIterations>\n'
                f'{p}            <ChebyshevOrder>16</ChebyshevOrder>\n'
                f'{p}            <CutoffEigenvalue>0.1</CutoffEigenvalue>\n'
                f'{p}         </TRLMDeflation>\n')
    return (f'{p}<InverterInfo>\n{p}   <Name>GCR_MULTIGRID</Name>\n'
            f'{p}   <Tolerance>{a.tol}</Tolerance>\n{p}   <MaxIterations>{a.maxiter}</MaxIterations>\n'
            f'{p}   <NKrylov>{a.nkrylov}</NKrylov>\n'
            + (f'{p}   <RestartDelta>{a.delta}</RestartDelta>\n' if a.delta_given else '') +
            f'{p}   <MGPreconditioner>\n'
            f'{p}      <NumLevels>2</NumLevels>\n'
            f'{p}      <Level0>\n'
            f'{p}         <XYZTBlockExtents>{a.block}</XYZTBlockExtents>\n'
            f'{p}         <NullSpaceDim>{a.nullspace}</NullSpaceDim>\n'
            f'{p}         <NullSpaceSolveSteps>500</NullSpaceSolveSteps>\n'
            f'{p}         <CoarseSolverTolerance>0.25</CoarseSolverTolerance>\n'
            f'{p}         <CoarseSolverMaxIterations>50</CoarseSolverMaxIterations>\n'
            f'{p}         <NumPreSmooth>0</NumPreSmooth>\n'
            f'{p}         <NumPostSmooth>{a.post}</NumPostSmooth>\n'
            f'{p}      </Level0>\n'
            f'{p}      <Level1>\n'
            f'{p}         <CoarseSolverTolerance>0.1</CoarseSolverTolerance>\n'
            f'{p}         <CoarseSolverMaxIterations>50</CoarseSolverMaxIterations>\n'
            + defl +
            f'{p}      </Level1>\n'
            f'{p}      <LoadNullVectors>false</LoadNullVectors>\n'
            f'{p}      <GenerateAllLevels>true</GenerateAllLevels>\n'
            f'{p}      <PreOrthoNullVectors>true</PreOrthoNullVectors>\n'
            f'{p}      <PostOrthoNullVectors>true</PostOrthoNullVectors>\n'
            f'{p}      <RunVerify>false</RunVerify>\n'
            f'{p}   </MGPreconditioner>\n{p}</InverterInfo>\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dims', required=True, help='"NX NY NZ NT", e.g. "24 24 24 48"')
    ap.add_argument('--gauge', required=True, help='openQCD/CERN file; basename must be <ens>r<chain>n<cfg>')
    ap.add_argument('--kappa', type=float); ap.add_argument('--mass', type=float)
    ap.add_argument('--csw', type=float, required=True)
    ap.add_argument('--timebc', default='antiperiodic', choices=['antiperiodic', 'periodic'])
    ap.add_argument('--nev', type=int, required=True)
    ap.add_argument('--evstub', default='')
    ap.add_argument('--compute-ev', action='store_true')
    ap.add_argument('--ev-only', action='store_true', help='with --compute-ev: no perambulator task')
    ap.add_argument('--stout-iter', type=int, default=0); ap.add_argument('--stout-rho', default='0.0')
    ap.add_argument('--sigma', default='1.0')
    ap.add_argument('--ev-krylov', type=int, default=0); ap.add_argument('--ev-cheb', type=int, default=8)
    ap.add_argument('--ev-maxeig', default='15.0'); ap.add_argument('--ev-cutoff', default='0.5')
    ap.add_argument('--out', required=True, help='perambulator FileNameStub')
    ap.add_argument('--tsrc', required=True, help='comma separated source times')
    ap.add_argument('--evmin', type=int, default=0); ap.add_argument('--evmax', type=int)
    ap.add_argument('--solver', required=True, choices=['bicgstab', 'gcr', 'mg', 'mg-defl'])
    ap.add_argument('--tol', default='1.0e-10'); ap.add_argument('--maxiter', type=int)
    ap.add_argument('--sloppy', default='single', choices=['single', 'double', 'half'], help='half needs patches-optional/0101 (NOT upstream)')
    ap.add_argument('--nkrylov', type=int); ap.add_argument('--delta')
    ap.add_argument('--block', default='4 6 6 6'); ap.add_argument('--nullspace', default='S')
    ap.add_argument('--post', type=int, default=8); ap.add_argument('--defl-nvec', type=int, default=128)
    ap.add_argument('--batch', type=int, default=32, help='NumSinksBeforeProject (= RHS per invertMultiSrcQuda)')
    ap.add_argument('--proj-batch', type=int, help='NumSinksInProjectBatch (default = batch)')
    ap.add_argument('--eig-batch', type=int, help='NumEigsInProjectBatch (default = batch)')
    ap.add_argument('--multisrc', default='yes', choices=['yes', 'no'])
    ap.add_argument('--extra-check', action='store_true', help='<ExtraSolutionChecks/>: MatQuda re-check')
    ap.add_argument('--gflops', action='store_true', help='<ReportGflops/>')
    ap.add_argument('--verbosity', default='low')
    a = ap.parse_args()

    base = os.path.basename(a.gauge)
    m = re.fullmatch(r'([^rn/]*)r(\d+)n(\d+)', base)
    if not m:
        sys.exit(f'gauge basename {base!r} must look like ENSr001n7 (no r/n in ENS)')
    a.ensemble, a.chain, a.cfg = m.group(1), int(m.group(2)), int(m.group(3))
    if (a.kappa is None) == (a.mass is None):
        sys.exit('give exactly one of --kappa / --mass')
    if a.solver == 'mg' or a.solver == 'mg-defl':
        if a.sloppy != 'single':
            sys.exit('quda_laph GCR_MULTIGRID requires single sloppy precision')
    a.delta_given = a.delta is not None
    defaults = {'bicgstab': (6000, None, '0.01'), 'gcr': (5000, 16, '1.0e-4'),
                'mg': (2000, 24, '1.0e-4'), 'mg-defl': (2000, 24, '1.0e-4')}[a.solver]
    a.maxiter = a.maxiter or defaults[0]
    a.nkrylov = a.nkrylov or defaults[1]
    a.delta = a.delta or defaults[2]
    a.evmax = a.nev - 1 if a.evmax is None else a.evmax
    pb = a.proj_batch or a.batch
    eb = a.eig_batch or min(a.batch, a.nev)
    action = f'<Kappa>{a.kappa!r}</Kappa>' if a.kappa is not None else f'<Mass>{a.mass!r}</Mass>'

    x = ['<QudaLaph>\n', '   <EchoXML/>\n',
         f'   <LatticeLayoutInfo><XYZTExtents>{a.dims}</XYZTExtents></LatticeLayoutInfo>\n',
         '   <QudaInfo>\n      <CPUPrecision>double</CPUPrecision>\n'
         '      <CUDAPrecision>double</CUDAPrecision>\n'
         f'      <CUDASloppyPrecision>{a.sloppy}</CUDASloppyPrecision>\n   </QudaInfo>\n',
         f'   <Verbosity>{a.verbosity}</Verbosity>\n']
    if a.compute_ev:
        x.append('   <Task>\n      <Name>SMEAR_GAUGE_FIELD</Name>\n' + gauge_block(a, 6) +
                 smear_blocks(a, 6).split('      <QuarkLaphSmearingInfo>')[0] + '   </Task>\n')
        kry = a.ev_krylov or max(2 * a.nev, a.nev + 32)
        x.append('   <Task>\n      <Name>SMEAR_QUARK_FIELD</Name>\n' + gauge_block(a, 6) + smear_blocks(a, 6) +
                 (f'      <SmearedQuarkFileStub>{a.evstub}</SmearedQuarkFileStub>\n' if a.evstub else '') +
                 '      <LaphEigenSolverInfo>\n'
                 '         <ResidualTolerance>1.0e-12</ResidualTolerance>\n'
                 '         <MaxIterations>200</MaxIterations>\n'
                 f'         <KrylovDimension>{kry}</KrylovDimension>\n'
                 f'         <ChebyshevOrder>{a.ev_cheb}</ChebyshevOrder>\n'
                 f'         <MaxEigenvalue>{a.ev_maxeig}</MaxEigenvalue>\n'
                 f'         <CutoffEigenvalue>{a.ev_cutoff}</CutoffEigenvalue>\n'
                 '      </LaphEigenSolverInfo>\n      <PrintEigenvalues/>\n   </Task>\n')
    if a.ev_only:
        x.append('</QudaLaph>\n'); sys.stdout.write(''.join(x)); return
    x.append('   <Task>\n      <Name>LAPH_QUARK_PERAMBULATORS</Name>\n      <QuarkPerambulatorInfo>\n' +
             gauge_block(a, 9) + smear_blocks(a, 9) +
             (f'         <SmearedQuarkFileStub>{a.evstub}</SmearedQuarkFileStub>\n'
              if a.evstub and not a.compute_ev else '') +
             '         <QuarkActionInfo>\n            <Name>WILSON_CLOVER</Name>\n'
             f'            <Flavor>c</Flavor>\n            {action}\n'
             f'            <clovCoeff>{a.csw!r}</clovCoeff>\n            <TimeBC>{a.timebc}</TimeBC>\n'
             '         </QuarkActionInfo>\n'
             f'         <FileListInfo>\n            <FileNameStub>{a.out}</FileNameStub>\n'
             '            <MinFileNumber>0</MinFileNumber>\n            <MaxFileNumber>9999</MaxFileNumber>\n'
             '         </FileListInfo>\n' + inverter(a) +
             ('         <ExtraSolutionChecks/>\n' if a.extra_check else '') +
             '      </QuarkPerambulatorInfo>\n      <ComputationSet>\n'
             f'         <UseMultiSrcInverter>{a.multisrc}</UseMultiSrcInverter>\n'
             f'         <NumSinksBeforeProject>{a.batch}</NumSinksBeforeProject>\n'
             f'         <NumSinksInProjectBatch>{pb}</NumSinksInProjectBatch>\n'
             f'         <NumEigsInProjectBatch>{eb}</NumEigsInProjectBatch>\n' +
             ''.join(f'         <Computation>\n            <SourceTime>{int(t)}</SourceTime>\n'
                     f'            <SourceLaphEigvecIndexMin>{a.evmin}</SourceLaphEigvecIndexMin>\n'
                     f'            <SourceLaphEigvecIndexMax>{a.evmax}</SourceLaphEigvecIndexMax>\n'
                     '         </Computation>\n' for t in a.tsrc.split(',')) +
             '      </ComputationSet>\n' + ('      <ReportGflops/>\n' if a.gflops else '') +
             '   </Task>\n')
    x.append('</QudaLaph>\n')
    sys.stdout.write(''.join(x))


if __name__ == '__main__':
    main()
