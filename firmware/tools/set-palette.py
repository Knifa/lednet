#!/usr/bin/env python3
import json
import sys
import urllib.error
import urllib.request

HOSTNAMES = [
    "lednet-8856a6615974",
    "lednet-aca704af5c48",
    "lednet-aca704afb710",
    "lednet-aca704af6410",
    "lednet-e83dc18c37a0",
    "lednet-10b41d1c0364",
    "lednet-aca704aee0d0",
    "lednet-aca704aee0d0",
    "lednet-8856a661674c",
    "lednet-8856a660980c",
    "lednet-aca704af71b4",
    "lednet-8856a65f9cd4",
    "lednet-e83dc18c3df8",
]

PAYLOAD = {
    "palette": [
        # {"rgb": [256, 0, 0]},
        # {"rgb": [256, 256, 256]},
        # {"rgb": [0, 255, 0]},
        # {"rgb": [256, 256, 256]},
        # {"rgb": [0, 0, 255]},
        # {"rgb": [256, 256, 256]},
        {"rgb": [256, 255, 0]},
        {"rgb": [1, 1, 1]},
        {"rgb": [0, 255, 255]},
        {"rgb": [1, 1, 1]},
        {"rgb": [255, 0, 255]},
        {"rgb": [1, 1, 1]},
    ],
    "speed": 10000,
    "scale": 1,
    "reverse": False,
}


def send_palette(hostname: str) -> bool:
    url = f"http://{hostname}/api/palette"
    body = json.dumps(PAYLOAD).encode()
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"  {hostname}: {resp.status} OK")
            return True
    except urllib.error.HTTPError as e:
        print(f"  {hostname}: HTTP {e.code} - {e.read().decode(errors='replace')}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"  {hostname}: error - {e}", file=sys.stderr)
        return False


failures = 0
for hostname in HOSTNAMES:
    if not send_palette(hostname):
        failures += 1

if failures:
    sys.exit(1)
