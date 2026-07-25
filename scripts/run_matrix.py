#!/usr/bin/env python3
"""Run a symbol × model × fold experiment matrix through ``qrc-run``.

Paths, symbols, models, folds, concurrency, and config overrides are supplied
on the command line. The runner command and run-ID convention are intentionally
fixed to keep the launcher small and predictable.
"""

from __future__ import annotations

import argparse
import copy
import json
import shlex
import shutil
import subprocess
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

REQUIRED_DATASET_FILES = (
    "manifest.json",
    "supervised_windows.npz",
    "features_daily.csv",
)
RUNNER_COMMAND = ("qrc-run",)
RUN_ID_TEMPLATE = "{symbol_lower}-{model}-fold{fold}"


@dataclass(frozen=True)
class Arguments:
    data_root: Path
    base_config: Path
    output_root: Path
    symbols: tuple[str, ...]
    models: tuple[str, ...]
    folds: tuple[int, ...]
    workers: int
    overrides: tuple[tuple[str, Any], ...]
    remove_incomplete: bool
    dry_run: bool
    verbose: bool


@dataclass(frozen=True)
class Group:
    symbol: str
    dataset_dir: Path
    fold: int

    @property
    def name(self) -> str:
        return f"{self.symbol}-fold{self.fold}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--symbols",
        required=True,
        help="Comma-separated symbols, e.g. NVDA,SPY,QQQ.",
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated model names, in execution order.",
    )
    parser.add_argument(
        "--folds",
        required=True,
        help="Comma-separated positive fold numbers, e.g. 1,2,3.",
    )
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help=(
            "Override a base-config value using a dotted path. VALUE is parsed "
            "as JSON when possible; otherwise it is treated as a string. Repeatable."
        ),
    )
    parser.add_argument(
        "--remove-incomplete",
        action="store_true",
        help="Delete an existing non-completed run directory before rerunning it.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def _unique(values: Iterable[Any], *, name: str) -> tuple[Any, ...]:
    result: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {name}: {value!r}")
        seen.add(value)
        result.append(value)
    return tuple(result)


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _parse_override(raw: str) -> tuple[str, Any]:
    path, separator, value = raw.partition("=")
    path = path.strip()
    if not separator or not path:
        raise argparse.ArgumentTypeError(
            f"Invalid --set {raw!r}; expected dotted.path=value"
        )
    if any(not part for part in path.split(".")):
        raise argparse.ArgumentTypeError(f"Invalid dotted path: {path!r}")
    return path, _parse_value(value.strip())


def _comma_list(raw: str, *, name: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in raw.split(","))
    if not values or any(not value for value in values):
        raise ValueError(f"--{name} must be a non-empty comma-separated list")
    return values


def parse_args(argv: Sequence[str] | None = None) -> Arguments:
    namespace = _parser().parse_args(argv)

    if namespace.workers < 1:
        raise SystemExit("--workers must be at least 1")

    try:
        overrides = tuple(_parse_override(item) for item in namespace.overrides)
        symbols = _unique(
            (symbol.upper() for symbol in _comma_list(namespace.symbols, name="symbols")),
            name="symbol",
        )
        models = _unique(
            _comma_list(namespace.models, name="models"),
            name="model",
        )
        folds = _unique(
            (int(value) for value in _comma_list(namespace.folds, name="folds")),
            name="fold",
        )
    except (ValueError, argparse.ArgumentTypeError) as exc:
        raise SystemExit(str(exc)) from exc

    if any(fold < 1 for fold in folds):
        raise SystemExit("Every --folds value must be at least 1")

    return Arguments(
        data_root=namespace.data_root.expanduser().resolve(),
        base_config=namespace.base_config.expanduser().resolve(),
        output_root=namespace.output_root.expanduser().resolve(),
        symbols=symbols,
        models=models,
        folds=folds,
        workers=namespace.workers,
        overrides=overrides,
        remove_incomplete=namespace.remove_incomplete,
        dry_run=namespace.dry_run,
        verbose=namespace.verbose,
    )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _manifest_symbol(manifest: dict[str, Any]) -> str:
    return str(
        manifest.get("source", {}).get("symbol")
        or manifest.get("spec", {}).get("symbol")
        or ""
    ).strip().upper()


def discover_datasets(root: Path, symbols: Sequence[str]) -> dict[str, Path]:
    if not root.is_dir():
        raise NotADirectoryError(f"Data root does not exist or is not a directory: {root}")

    requested = set(symbols)
    found: dict[str, Path] = {}

    for manifest_path in sorted(root.rglob("manifest.json")):
        directory = manifest_path.parent
        if not all((directory / filename).is_file() for filename in REQUIRED_DATASET_FILES):
            continue

        manifest = _read_json(manifest_path)
        symbol = _manifest_symbol(manifest)
        if symbol not in requested:
            continue
        if symbol in found:
            raise RuntimeError(
                f"Multiple valid datasets found for {symbol}: {found[symbol]} and {directory}"
            )
        found[symbol] = directory.resolve()

    missing = [symbol for symbol in symbols if symbol not in found]
    if missing:
        raise FileNotFoundError(
            "No valid dataset found for: " + ", ".join(missing)
        )
    return found


def _set_dotted(config: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cursor: dict[str, Any] = config
    for part in parts[:-1]:
        current = cursor.get(part)
        if current is None:
            current = {}
            cursor[part] = current
        if not isinstance(current, dict):
            raise ValueError(
                f"Cannot set {path!r}: {part!r} already contains a non-object value"
            )
        cursor = current
    cursor[parts[-1]] = value


def apply_overrides(
    base_config: dict[str, Any], overrides: Sequence[tuple[str, Any]]
) -> dict[str, Any]:
    config = copy.deepcopy(base_config)
    for path, value in overrides:
        _set_dotted(config, path, value)
    return config


def completed(run_dir: Path) -> bool:
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        return False
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("status") == "completed"


def make_run_id(*, symbol: str, model: str, fold: int) -> str:
    run_id = RUN_ID_TEMPLATE.format(
        symbol=symbol,
        symbol_lower=symbol.lower(),
        model=model,
        fold=fold,
    )
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError(
            f"Run ID must be one non-empty path component, observed {run_id!r}"
        )
    return run_id


def prepare_run_directory(
    run_dir: Path, *, remove_incomplete: bool, dry_run: bool
) -> str:
    if completed(run_dir):
        return "skip"
    if not run_dir.exists():
        return "run"
    if not remove_incomplete:
        raise RuntimeError(
            f"Run directory exists but is not completed: {run_dir}. "
            "Use --remove-incomplete to replace it."
        )
    if not dry_run:
        if run_dir.is_dir():
            shutil.rmtree(run_dir)
        else:
            run_dir.unlink()
    return "run"


def write_run_config(
    path: Path,
    *,
    base_config: dict[str, Any],
    dataset_dir: Path,
    output_root: Path,
) -> None:
    config = copy.deepcopy(base_config)
    config["dataset_dir"] = str(dataset_dir)
    config["output_root"] = str(output_root)
    path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")


def build_command(
    *,
    config_path: Path,
    model: str,
    fold: int,
    run_id: str,
    output_root: Path,
    verbose: bool,
) -> list[str]:
    command = [
        *RUNNER_COMMAND,
        "run",
        "--config", str(config_path), "--model", model, "--fold", str(fold), "--run-id", run_id, "--output-root", str(output_root),
    ]
    if verbose:
        command.append("--verbose")
    return command


def execute_group(
    group: Group,
    *,
    args: Arguments,
    base_config: dict[str, Any],
    temp_dir: Path,
) -> list[str]:
    successful: list[str] = []

    # Models are deliberately sequential inside a symbol/fold group so models
    # with identical quantum settings can reuse the same feature cache safely.
    for model in args.models:
        run_id = make_run_id(
            symbol=group.symbol,
            model=model,
            fold=group.fold,
        )
        run_dir = args.output_root / run_id
        action = prepare_run_directory(
            run_dir,
            remove_incomplete=args.remove_incomplete,
            dry_run=args.dry_run,
        )
        if action == "skip":
            print(f"SKIP {run_id}", flush=True)
            successful.append(run_id)
            continue

        config_path = temp_dir / f"{run_id}.json"
        write_run_config(
            config_path,
            base_config=base_config,
            dataset_dir=group.dataset_dir,
            output_root=args.output_root,
        )
        command = build_command(
            config_path=config_path,
            model=model,
            fold=group.fold,
            run_id=run_id,
            output_root=args.output_root,
            verbose=args.verbose,
        )

        if args.dry_run:
            print(
                f"DRY-RUN {run_id}: " + shlex.join(command),
                flush=True,
            )
            successful.append(run_id)
            continue

        print(f"RUN {run_id}", flush=True)
        subprocess.run(command, check=True)
        successful.append(run_id)

    return successful


def _cancel_pending(futures: Iterable[Future[list[str]]]) -> None:
    for future in futures:
        future.cancel()


def run_matrix(args: Arguments) -> None:
    base_config = apply_overrides(_read_json(args.base_config), args.overrides)
    datasets = discover_datasets(args.data_root, args.symbols)
    args.output_root.mkdir(parents=True, exist_ok=True)

    groups = [
        Group(symbol=symbol, dataset_dir=datasets[symbol], fold=fold)
        for symbol in args.symbols
        for fold in args.folds
    ]

    run_ids = [
        make_run_id(
            symbol=group.symbol,
            model=model,
            fold=group.fold,
        )
        for group in groups
        for model in args.models
    ]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError(
            "The fixed run-ID convention produces duplicate IDs for the requested matrix"
        )

    failures: list[tuple[str, Exception]] = []
    with tempfile.TemporaryDirectory(prefix="qrc-matrix-") as temporary:
        temp_dir = Path(temporary)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    execute_group,
                    group,
                    args=args,
                    base_config=base_config,
                    temp_dir=temp_dir,
                ): group
                for group in groups
            }
            for future in as_completed(futures):
                group = futures[future]
                try:
                    runs = future.result()
                    print(f"DONE {group.name} runs={len(runs)}", flush=True)
                except Exception as exc:
                    failures.append((group.name, exc))
                    print(f"FAILED {group.name}: {exc}", flush=True)

            if failures:
                _cancel_pending(futures)

    if failures:
        details = "; ".join(f"{name}: {exc}" for name, exc in failures)
        raise SystemExit(f"Failed groups ({len(failures)}): {details}")


def main(argv: Sequence[str] | None = None) -> None:
    try:
        run_matrix(parse_args(argv))
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()


