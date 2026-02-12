#!/usr/bin/env -S python3 -u
"""Send a UDP knock to an ESP32 and pipe the returning PCM stream to stdout.

Usage:
    ./mic-listen.py <esp-ip> | aplay -f S24_LE -r 8000 -c 1 -t raw
"""

import socket
import sys

PORT = 7778

if len(sys.argv) < 2:
    print(f"usage: {sys.argv[0]} <esp-ip>", file=sys.stderr)
    sys.exit(1)

host = sys.argv[1]
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.sendto(b"knock", (host, PORT))

print(f"knocked {host}:{PORT}, listening...", file=sys.stderr)

packets = 0
while True:
    data, _ = sock.recvfrom(4096)
    sys.stdout.buffer.write(data)
    packets += 1
    if packets % 125 == 0:  # ~once per second at 8kHz/64samples
        print(f"\r{packets} packets received", end="", file=sys.stderr)
