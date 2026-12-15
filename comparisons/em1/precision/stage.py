"""Stage a fresh BUW v3 comparison driver retaining all existing engines."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

EXPECTED = "fab17b3cd381b59d14b902d550ea657430e39a7d81c87552ea278c269fa58488"


def stage(driver, output):
    raw = driver.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Expected the BUW CPU v3/v3.1 bench_openblas.rs file")
    src = raw.decode("utf8")
    first = src.index('        "bismuth" => {', src.index('fn stage_tables('))
    last = src.index('        e if e.starts_with("blis-")', first)
    arm = src[first:last]
    variant = arm.replace('"bismuth" =>', '"compensated" =>')
    variant = variant.replace('            let mut work = Vec::new();\n', '')
    variant = variant.replace('meson_correlators(n, &vw.0, &vw.1, &j.f, &j.r, &mut work, o);',
                              'compensated::table(n, &vw.0, &vw.1, &j.f, &j.r, o);')
    variant = variant.replace('pool_threads=', 'variant=compensated threads=')
    if variant.count('compensated::table(') != 1 or 'meson_correlators' in variant:
        raise ValueError("Unexpected table arm")
    src = src[:last] + variant + src[last:]
    src = src.replace('use bismuth::complex::{meson_correlators',
                      'mod compensated;\nuse bismuth::complex::{meson_correlators', 1)
    output.mkdir()
    for module in ['compensated.rs', 'quarters.rs', 'strips.rs']:
        copyfile(Path(__file__).with_name(module), output / module)
    (output / 'bench_openblas.rs').write_text(src, encoding='utf8')
    print(sha256(src.encode()).hexdigest(), output / 'bench_openblas.rs')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('driver', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    stage(args.driver, args.output)
