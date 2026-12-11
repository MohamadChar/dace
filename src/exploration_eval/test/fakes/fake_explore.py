"""Stands in for one robot's exploration launch. FAKE_EXPLORE_MODE=crash exits after 1 s."""
import os, signal, sys, time
signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
print('exploring', sys.argv[1:], flush=True)
if os.environ.get('FAKE_EXPLORE_MODE') == 'crash':
    time.sleep(1.0)
    sys.exit(1)
while True:
    time.sleep(0.1)
