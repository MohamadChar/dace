"""Stands in for the simulation launch: prints Nav2's ready line once per robot,
then runs until SIGINT. FAKE_SIM_MODE=crash exits early; =child also starts a
child process that ignores SIGINT (like a stuck Gazebo server).
FAKE_SIM_FAIL_ONCE=<file>: if the file does not exist yet, create it and behave
like FAKE_SIM_MODE=nonav (a start-up failure that happens only once)."""
import os, signal, subprocess, sys, time
import re
names = re.findall(r"name: '(\w+)'", sys.argv[1])
n = len(names)
mode = os.environ.get('FAKE_SIM_MODE', 'ok')
once = os.environ.get('FAKE_SIM_FAIL_ONCE')
if once and not os.path.exists(once):
    open(once, 'w').close()
    os.environ['FAKE_SIM_MODE'] = 'nonav'
if mode == 'child':
    subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(300)'])
for r in names:     # zone managers come up first and print the same message
    print(f'[INFO] [1.0] [{r}.lifecycle_manager_keepout_zone]: Managed nodes are active', flush=True)
    print(f'[INFO] [1.0] [{r}.lifecycle_manager_speed_zone]: Managed nodes are active', flush=True)
time.sleep(1.5)
for r in names:
    if os.environ.get('FAKE_SIM_MODE') == 'nonav' and r == names[-1]:
        continue          # this robot's Nav2 never becomes active
    print(f'[component_container_isolated-7] [INFO] [1791217616.449554252] [{r}.lifecycle_manager_navigation]: '
          f'\x1b[34m\x1b[1mManaged nodes are active\x1b[0m\x1b[0m', flush=True)
if mode == 'crash':
    time.sleep(1.0)
    sys.exit(3)
signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
while True:
    time.sleep(0.1)
