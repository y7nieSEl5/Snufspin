"""Prepare a separate diagnostic binary. Never edit the frozen checkout or checkpoint."""
import shutil
import sys
from pathlib import Path

dest = Path(sys.argv[1])
shutil.copytree('rust/shot-model', dest, ignore=shutil.ignore_patterns('target'))


def replace(file, text, value):
    p = dest/'src'/file
    source = p.read_text()
    if source.count(text) != 1:
        raise ValueError(f'Unexpected source in {p}')
    p.write_text(source.replace(text, value))


for file in ('stage2_inference.rs', 'two_arc_ode.rs'):
    replace(file, '.clamp(0.07, 0.15)', '''.clamp(0.07, 0.15)
        .max(std::env::var("ORACLE_GAP").ok().and_then(|s| s.parse().ok()).unwrap_or(0.0))''')
replace('two_arc_ode.rs', 'let (seed, bounds) = problem.seed_and_bounds(&case.seed);',
        '''let (seed, mut bounds) = problem.seed_and_bounds(&case.seed);
    if std::env::var_os("ORACLE_LOCK").is_some() {
        bounds[0] = (seed[0], seed[0]);
    }''')
replace('two_arc_ode.rs','    for arc in [&incoming, &outgoing] {',
        '''    let in_ok = incoming.iter().filter(|p| p.residual_px <= 8.0).count();
    let out_ok = outgoing.iter().filter(|p| p.residual_px <= 8.0).count();
    eprintln!("ARCS {} {} {} {} {}", case.id, in_ok, incoming.len(), out_ok, outgoing.len());
    for arc in [&incoming, &outgoing] {''')
