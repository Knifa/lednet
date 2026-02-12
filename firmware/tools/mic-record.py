#!/usr/bin/env -S python3 -u
"""Capture mic stream from ESP32 to a raw file.

Usage:
    ./mic-record.py <esp-ip> <output.raw>

Records S24_LE (int32) samples at 8kHz mono.
Press Ctrl+C to stop recording.
"""

import socket
import sys
import time

PORT = 7778

if len(sys.argv) < 3:
    print(f"usage: {sys.argv[0]} <esp-ip> <output.raw>", file=sys.stderr)
    sys.exit(1)

host = sys.argv[1]
output = sys.argv[2]

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.sendto(b"knock", (host, PORT))
print(f"knocked {host}:{PORT}, recording to {output}...", file=sys.stderr)

start = time.monotonic()
total_bytes = 0

try:
    with open(output, "wb") as f:
        while True:
            data, _ = sock.recvfrom(4096)
            f.write(data)
            total_bytes += len(data)
            elapsed = time.monotonic() - start
            samples = total_bytes // 4
            print(f"\r{elapsed:.1f}s  {samples} samples  {samples / 8000:.1f}s audio",
                  end="", file=sys.stderr)
except KeyboardInterrupt:
    elapsed = time.monotonic() - start
    samples = total_bytes // 4
    print(f"\n\nRecorded {samples} samples ({samples / 8000:.1f}s) in {elapsed:.1f}s",
          file=sys.stderr)
