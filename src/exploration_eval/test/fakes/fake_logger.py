"""Stands in for metrics_logger: writes status.json with sim time advancing
FAKE_SPEED sim s per 0.1 s; robots finish at sim t=FAKE_FINISH and get home at
FAKE_HOME (or never). Writes a final summary.json on SIGINT.
t0 (first motion) = sim t=FAKE_T0; robots listed in FAKE_NEVER_HOME never get home."""
import json, os, signal, sys, time
run_dir = sys.argv[1].split(':=', 1)[-1]
robots = sys.argv[2].split(',')
speed = float(os.environ.get('FAKE_SPEED', '2.0'))
finish = float(os.environ.get('FAKE_FINISH', '20'))
home = float(os.environ.get('FAKE_HOME', '30'))
freeze = float(os.environ.get('FAKE_FREEZE', '1e9'))
t0 = float(os.environ.get('FAKE_T0', '2'))
never_home = set(filter(None, os.environ.get('FAKE_NEVER_HOME', '').split(',')))
os.makedirs(run_dir, exist_ok=True)
t = 100.0
def done(*a):
    json.dump({'status': 'final', 'coverage': {'final': 0.99, 't90': 10.0}, 'health': {'rtf_min': float(os.environ.get('FAKE_RTF', '0.95')), 'clock_stalls': 0},
               'per_robot': {r: {'goals': {'aborted': 1}} for r in robots}}, open(os.path.join(run_dir, 'summary.json'), 'w'))
    sys.exit(0)
signal.signal(signal.SIGINT, done)
t_start = None
while True:
    if t - 100.0 < freeze:
        t += speed
    rel = t - 100.0
    st = {'t': t, 't0': 100.0 + t0 if rel >= t0 else None, 'coverage': min(1.0, rel / finish), 'robots': robots,
          'finished': robots if rel >= finish else [], 'all_finished': rel >= finish,
          'home': [r for r in robots if r not in never_home] if rel >= home else []}
    json.dump(st, open(os.path.join(run_dir, 'status.json.tmp'), 'w'))
    os.replace(os.path.join(run_dir, 'status.json.tmp'), os.path.join(run_dir, 'status.json'))
    time.sleep(0.1)
