"""Runs the check programs one after the other and writes what they print to output/<name>.txt.
Usage: python run_all.py [name ...]     without names: all of them. Run it from this directory."""
import glob, os, subprocess, sys, time
MODULES = {'run_all', 'clifford16', 'albert_algebra', 'cayley_harmonics'}      # nothing to run on their own
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)
names = [a[:-3] if a.endswith('.py') else a for a in sys.argv[1:]] or \
        sorted((os.path.basename(p)[:-3] for p in glob.glob('*.py')), key=str.lower)
failed = []
for name in names:
    if name in MODULES:
        continue
    start = time.time()
    r = subprocess.run([sys.executable, '-B', '-X', 'utf8', name + '.py'], capture_output=True, text=True, encoding='utf-8')
    with open('output/' + name + '.txt', 'w', encoding='utf-8', newline='\n') as f:
        f.write(r.stdout)
        if r.returncode:
            f.write(r.stderr)
    failed += [name] if r.returncode else []
    print('%-30s %s  %6.1f s' % (name, 'ok    ' if r.returncode == 0 else 'FAILED', time.time() - start), flush=True)
print('failed:', failed if failed else 'none')
