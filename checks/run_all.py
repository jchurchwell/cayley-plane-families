"""Runs the check programs one after the other and compares what they print with the published text in output/<name>.txt.
Usage: python run_all.py [name ...]     without names: all of them. Run it from this directory.

ok         the program ended without an error, and its text and its tables in data/ agree with the published ones
DIFFERENT  it ended without an error, but a word, a number or a table is not the published one
FAILED     it stopped with an error

The new text goes to rerun/<name>.txt. A table that differs goes to rerun/ as well, and the published one is put back into data/.
Numbers agree if they are equal to a relative 1e-5 or if both are smaller than 1e-9 (rounding errors). Whole numbers must be equal.
For search_quartic_limit it is 1e-4: the minimum found by its search depends in the sixth digit on the number of processor cores in use."""
import glob, os, re, subprocess, sys, time
MODULES = {'run_all', 'clifford16', 'albert_algebra', 'cayley_harmonics'}      # nothing to run on their own
# Not compared: elapsed seconds, and one number that depends on the basis which the linear algebra library happens to choose
SKIP = {'check_scalar_tower': r'(?m)time +\d+ s$', 'search_quartic_limit': r'(?m) \d+s$', 'check_product': r'largest trace +\S+'}
TOLERANCE = {'search_quartic_limit': 1e-4}
NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def read(path):
    with open(path, encoding='utf-8', newline='') as f:
        return f.read().replace('\r\n', '\n')


def write(path, text):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def close(a, b, tolerance):
    if a == b:
        return True
    if re.fullmatch(r'[-+]?\d+', a) and re.fullmatch(r'[-+]?\d+', b):
        return int(a) == int(b)
    a, b = float(a), float(b)
    size = max(abs(a), abs(b))
    return size < 1e-9 or abs(a - b) <= tolerance*size


def difference(new, old, tolerance=1e-5):
    """None if the texts agree, else the first line that does not"""
    new, old = new.rstrip('\n').split('\n'), old.rstrip('\n').split('\n')
    for n, (a, b) in enumerate(zip(new, old), 1):
        words = [''.join(NUMBER.sub('#', s).split()) for s in (a, b)]
        if words[0] != words[1] or not all(close(x, y, tolerance) for x, y in zip(NUMBER.findall(a), NUMBER.findall(b))):
            return 'line %d\n      now       %s\n      published %s' % (n, a.strip()[:200], b.strip()[:200])
    return None if len(new) == len(old) else '%d lines, published %d' % (len(new), len(old))


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs('rerun', exist_ok=True)
    names = [a[:-3] if a.endswith('.py') else a for a in sys.argv[1:]] or \
        sorted((os.path.basename(p)[:-3] for p in glob.glob('*.py')), key=str.lower)
    names = [n for n in names if n not in MODULES]
    tables = {p: read(p) for p in glob.glob('data/*.csv')}
    original = {p: open(p, 'rb').read() for p in tables}
    result = {'ok': [], 'DIFFERENT': [], 'FAILED': []}
    for name in names:
        start, found = time.time(), []
        r = subprocess.run([sys.executable, '-B', '-X', 'utf8', name + '.py'], capture_output=True, text=True, encoding='utf-8')
        write('rerun/' + name + '.txt', r.stdout + (r.stderr if r.returncode else ''))
        if not r.returncode:
            published = 'output/' + name + '.txt'
            if os.path.exists(published):
                skip = SKIP.get(name, r'(?!)')
                d = difference(re.sub(skip, '', r.stdout), re.sub(skip, '', read(published)), TOLERANCE.get(name, 1e-5))
                found += ['text, ' + d] if d else []
            else:
                found.append('there is no published text ' + published)
        for path in sorted(tables):
            new = read(path) if os.path.exists(path) else ''
            d = difference(new, tables[path])
            if d and not r.returncode:
                write('rerun/' + os.path.basename(path), new)
                found.append('table ' + os.path.basename(path) + ', ' + d)
            with open(path, 'wb') as f:      # the published table, byte for byte
                f.write(original[path])
        state = 'FAILED' if r.returncode else 'DIFFERENT' if found else 'ok'
        result[state].append(name)
        print('%-30s %-9s  %6.1f s' % (name, state, time.time() - start), flush=True)
        for d in found:
            print('   ' + d, flush=True)
    print('ok: %d of %d' % (len(result['ok']), len(names)))
    print('different:', result['DIFFERENT'] or 'none')
    print('failed:', result['FAILED'] or 'none')
    return 1 if result['DIFFERENT'] or result['FAILED'] else 0


if __name__ == '__main__':
    sys.exit(main())
