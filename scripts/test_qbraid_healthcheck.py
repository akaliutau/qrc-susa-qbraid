#!/usr/bin/env python3
"""Standalone version of the qBraid Bell health check used by the CLI."""
from __future__ import annotations

import argparse
import json

from qrc.qbraid_tools import bell_healthcheck, list_qbraid_devices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="qbraid:qbraid:sim:qir-sv")
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--program-format", choices=["qiskit", "qasm3"], default="qiskit")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        print(json.dumps(list_qbraid_devices(limit=20), indent=2, sort_keys=True))
        return
    print(
        json.dumps(
            bell_healthcheck(
                device_id=args.device,
                shots=args.shots,
                program_format=args.program_format,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()


