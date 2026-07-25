from __future__ import annotations

import argparse
import json
from pathlib import Path

from .collect import collect_results
from .config import RunConfig
from .models import list_models
from .runner import run_experiment


def _measurement_steps(value: str) -> str | list[int]:
    lowered = value.strip().lower()
    if lowered in {"last", "all"}:
        return lowered
    try:
        steps = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "measurement steps must be 'last', 'all', or comma-separated integers"
        ) from exc
    if not steps:
        raise argparse.ArgumentTypeError("measurement steps cannot be empty")
    return steps


def _float_sequence(value: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("sequence must be comma-separated numbers") from exc
    if not values:
        raise argparse.ArgumentTypeError("sequence cannot be empty")
    return values


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qrc-run")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run one model on one outer fold")
    run.add_argument("--config", required=True, help="Path to run JSON")
    run.add_argument("--model", choices=list_models())
    run.add_argument("--fold", type=int)
    run.add_argument("--run-id")
    run.add_argument("--output-root")
    run.add_argument("--verbose", action="store_true")

    collect = sub.add_parser("collect", help="Collect result.json files into one CSV")
    collect.add_argument("--runs-dir", required=True)
    collect.add_argument("--out", required=True)

    devices = sub.add_parser("qbraid-devices", help="List qBraid Runtime devices")
    devices.add_argument("--type", choices=["SIMULATOR", "QPU"])
    devices.add_argument("--status", choices=["ONLINE", "OFFLINE"])
    devices.add_argument("--limit", type=int)

    bell = sub.add_parser("qbraid-healthcheck", help="Run/preflight a Bell circuit")
    bell.add_argument("--device", required=True, help="qBraid resource name (QRN)")
    bell.add_argument("--shots", type=int, default=1000)
    bell.add_argument("--program-format", choices=["qiskit", "qasm3"], default="qiskit")
    bell.add_argument("--preflight", action="store_true")
    bell.add_argument("--runtime-options-json")
    bell.add_argument("--run-kwargs-json")

    reservoir = sub.add_parser(
        "qbraid-reservoir-healthcheck",
        help="Generate one open/ring QRC feature bundle through qBraid",
    )
    reservoir.add_argument("--device", required=True)
    reservoir.add_argument("--shots", type=int, default=1000)
    reservoir.add_argument("--sequence", type=_float_sequence, default=[-0.4, 0.1, 0.7])
    reservoir.add_argument("--qubits", type=int, default=3)
    reservoir.add_argument(
        "--control", choices=["full", "symmetric", "unitary", "no_coupling"], default="unitary"
    )
    reservoir.add_argument(
        "--channel-mapping",
        choices=["unitary_only", "reset_dilation"],
        default="unitary_only",
    )
    reservoir.add_argument("--allow-reset", action="store_true")
    reservoir.add_argument("--program-format", choices=["qiskit", "qasm3"], default="qiskit")
    reservoir.add_argument("--batch-size", type=int, default=20)
    reservoir.add_argument("--measurement-steps", type=_measurement_steps, default="last")
    reservoir.add_argument("--runtime-options-json")
    reservoir.add_argument("--run-kwargs-json")

    sub.add_parser("list-models", help="List registered models")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "list-models":
        for name in list_models():
            print(name)
        return
    if args.command == "collect":
        frame = collect_results(args.runs_dir)
        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        print(out)
        return
    if args.command == "qbraid-devices":
        from .qbraid_tools import list_qbraid_devices

        rows = list_qbraid_devices(
            device_type=args.type,
            status=args.status,
            limit=args.limit,
        )
        print(json.dumps(rows, indent=2, sort_keys=True))
        return
    if args.command == "qbraid-healthcheck":
        from .qbraid_tools import bell_healthcheck
        from .quantum.qbraid_client import parse_json_object

        run_kwargs = parse_json_object(args.run_kwargs_json, name="run kwargs")
        if args.preflight:
            run_kwargs["preflight"] = True
        payload = bell_healthcheck(
            device_id=args.device,
            shots=args.shots,
            program_format=args.program_format,
            runtime_options=parse_json_object(
                args.runtime_options_json, name="runtime options"
            ),
            run_kwargs=run_kwargs,
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if args.command == "qbraid-reservoir-healthcheck":
        from .qbraid_tools import reservoir_healthcheck
        from .quantum.qbraid_client import parse_json_object

        payload = reservoir_healthcheck(
            device_id=args.device,
            shots=args.shots,
            sequence=args.sequence,
            q=args.qubits,
            control=args.control,
            channel_mapping=args.channel_mapping,
            allow_reset=args.allow_reset,
            program_format=args.program_format,
            batch_size=args.batch_size,
            measurement_steps=args.measurement_steps,
            runtime_options=parse_json_object(
                args.runtime_options_json, name="runtime options"
            ),
            run_kwargs=parse_json_object(args.run_kwargs_json, name="run kwargs"),
        )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    config = RunConfig.from_json(args.config).with_overrides(
        model=args.model,
        fold=args.fold,
        run_id=args.run_id,
        output_root=args.output_root,
    )
    run_dir = run_experiment(config, verbose=args.verbose)
    print(run_dir)


if __name__ == "__main__":
    main()


