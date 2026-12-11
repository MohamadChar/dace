"""Stands in for rmw_zenohd: listens on the TCP port given as argument until SIGINT/SIGTERM."""
import signal
import socket
import sys
import time

port = int(sys.argv[1])
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(('127.0.0.1', port))
srv.listen(16)
srv.settimeout(0.1)
signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
print(f'fake router listening on {port}', flush=True)
while True:
    try:
        conn, _ = srv.accept()
        conn.close()
    except socket.timeout:
        pass
    time.sleep(0.01)
