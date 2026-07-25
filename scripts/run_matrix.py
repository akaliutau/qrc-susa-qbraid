#!/usr/bin/env python3
"""Run a symbol × model × fold experiment matrix through ``qrc-run``.

The launcher keeps normal output compact: successful child-process stdout is
discarded, while failures include a bounded tail of stderr. An overall progress
bar reports completion, status counts, elapsed time, and estimated time
remaining.
"""

from __future__ import annotations

import argparse
import copy
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Iterable, Sequence, TextIO

REQUIRED_DATASET_FILES = (
    "manifest.json",
    "supervised_windows.npz",
    "features_daily.csv",
)
RUNNER_COMMAND = ("qrc-run",)
RUN_ID_TEMPLATE = "{symbol_lower}-{model}-fold{fold}"
ERROR_LOG_MAX_BYTES = 64 * 1024
DEFAULT_PROGRESS_WIDTH = 24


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


@dataclass(frozen=True)
class RunFailure:
    group_name: str
    run_id: str
    command: tuple[str, ...] | None
    message: str
    output_tail: str = ""
    output_label: str = "captured output"
    output_truncated: bool = False


class RunCommandError(RuntimeError):
    def __init__(
        self,
        *,
        returncode: int,
        command: Sequence[str],
        output_tail: str,
        output_label: str,
        output_truncated: bool,
    ) -> None:
        super().__init__(f"qrc-run exited with status {returncode}")
        self.returncode = returncode
        self.command = tuple(command)
        self.output_tail = output_tail
        self.output_label = output_label
        self.output_truncated = output_truncated


@dataclass(frozen=True)
class GroupResult:
    failures: tuple[RunFailure, ...]


class ProgressBar:
    """Thread-safe, single-line progress reporting for the whole matrix."""

    def __init__(self, total: int, *, stream: TextIO = sys.stderr) -> None:
        if total < 1:
            raise ValueError("Progress total must be positive")
        self.total = total
        self.stream = stream
        self.is_tty = bool(getattr(stream, "isatty", lambda: False)())
        self.started_at = time.monotonic()
        self.processed = 0
        self.completed = 0
        self.skipped = 0
        self.dry_run = 0
        self.failed = 0
        self._lock = Lock()
        self._closed = False

    def start(self, *, workers: int) -> None:
        with self._lock:
            if self.is_tty:
                self._render_locked()
            else:
                print(
                    f"Running {self.total} experiments with {workers} worker(s); "
                    "child output is shown only for failures.",
                    file=self.stream,
                    flush=True,
                )

    def advance(self, status: str) -> None:
        with self._lock:
            self.processed += 1
            if status == "completed":
                self.completed += 1
            elif status == "skipped":
                self.skipped += 1
            elif status == "dry-run":
                self.dry_run += 1
            elif status == "failed":
                self.failed += 1
            else:
                raise ValueError(f"Unknown progress status: {status!r}")

            if self.is_tty:
                self._render_locked()

    def write_notice(self, message: str) -> None:
        with self._lock:
            if self.is_tty:
                self._clear_line_locked()
            print(message, file=self.stream, flush=True)
            if self.is_tty and not self._closed:
                self._render_locked()

    def write_failure(self, failure: RunFailure) -> None:
        with self._lock:
            if self.is_tty:
                self._clear_line_locked()

            print(
                f"\nERROR [{failure.run_id}] {failure.message}",
                file=self.stream,
            )
            if failure.command:
                print(
                    "Command: " + shlex.join(failure.command),
                    file=self.stream,
                )
            if failure.output_tail:
                truncation_note = (
                    f" (last {ERROR_LOG_MAX_BYTES // 1024} KiB)"
                    if failure.output_truncated
                    else ""
                )
                print(
                    f"{failure.output_label.capitalize()}{truncation_note}:",
                    file=self.stream,
                )
                print(failure.output_tail.rstrip(), file=self.stream)
            print(file=self.stream, flush=True)

            if self.is_tty and not self._closed:
                self._render_locked()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.is_tty:
                self._render_locked()
                print(file=self.stream, flush=True)

    def summary(self) -> str:
        with self._lock:
            elapsed = _format_duration(time.monotonic() - self.started_at)
            parts = [
                f"completed={self.completed}",
                f"skipped={self.skipped}",
            ]
            if self.dry_run:
                parts.append(f"dry_run={self.dry_run}")
            parts.append(f"failed={self.failed}")
            counts = ", ".join(parts)
            return (
                f"Processed {self.processed}/{self.total} runs in {elapsed} "
                f"({counts})"
            )

    def _render_locked(self) -> None:
        elapsed_seconds = max(0.0, time.monotonic() - self.started_at)
        ratio = min(1.0, self.processed / self.total)
        filled = int(DEFAULT_PROGRESS_WIDTH * ratio)
        bar = "#" * filled + "-" * (DEFAULT_PROGRESS_WIDTH - filled)
        percentage = 100.0 * ratio

        if self.processed == 0:
            eta = "--:--"
        else:
            eta_seconds = (
                elapsed_seconds * (self.total - self.processed) / self.processed
            )
            eta = _format_duration(eta_seconds)

        line = (
            f"[{bar}] {self.processed:>{len(str(self.total))}}/{self.total} "
            f"{percentage:5.1f}% | ok={self.completed} skip={self.skipped} "
            f"fail={self.failed} | elapsed={_format_duration(elapsed_seconds)} ETA={eta}"
        )
        terminal_width = shutil.get_terminal_size(fallback=(120, 24)).columns
        line = line[: max(1, terminal_width - 1)]
        self.stream.write("\r\033[2K" + line)
        self.stream.flush()

    def _clear_line_locked(self) -> None:
        self.stream.write("\r\033[2K")
        self.stream.flush()


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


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
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Pass --verbose to qrc-run. Child output remains captured unless a run "
            "fails; dry-run commands are printed when this flag is set."
        ),
    )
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
        raise FileNotFoundError("No valid dataset found for: " + ", ".join(missing))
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
        "--config",
        str(config_path),
        "--model",
        model,
        "--fold",
        str(fold),
        "--run-id",
        run_id,
        "--output-root",
        str(output_root),
    ]
    if verbose:
        command.append("--verbose")
    return command


def _run_quietly(command: Sequence[str]) -> None:
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if process.stderr is None:
        process.kill()
        raise RuntimeError("Failed to capture qrc-run stderr")

    stderr_tail = bytearray()
    stderr_truncated = False
    while chunk := process.stderr.read(8192):
        stderr_tail.extend(chunk)
        if len(stderr_tail) > ERROR_LOG_MAX_BYTES:
            del stderr_tail[:-ERROR_LOG_MAX_BYTES]
            stderr_truncated = True

    returncode = process.wait()
    if returncode != 0:
        output_tail = stderr_tail.decode("utf-8", errors="replace")
        if not output_tail.strip():
            output_tail = "The command produced no stderr output."
        raise RunCommandError(
            returncode=returncode,
            command=command,
            output_tail=output_tail,
            output_label="captured stderr",
            output_truncated=stderr_truncated,
        )


def _failure_from_exception(
    *,
    group: Group,
    run_id: str,
    command: Sequence[str] | None,
    exc: Exception,
) -> RunFailure:
    output_tail = str(getattr(exc, "output_tail", ""))
    output_label = str(getattr(exc, "output_label", "captured output"))
    output_truncated = bool(getattr(exc, "output_truncated", False))
    if isinstance(exc, RunCommandError):
        message = str(exc)
    else:
        message = f"{type(exc).__name__}: {exc}"
    return RunFailure(
        group_name=group.name,
        run_id=run_id,
        command=tuple(command) if command is not None else None,
        message=message,
        output_tail=output_tail,
        output_label=output_label,
        output_truncated=output_truncated,
    )


def execute_group(
    group: Group,
    *,
    args: Arguments,
    base_config: dict[str, Any],
    temp_dir: Path,
    progress: ProgressBar,
) -> GroupResult:
    failures: list[RunFailure] = []

    # Models remain sequential inside each symbol/fold group so models with
    # identical quantum settings can safely reuse the same feature cache.
    for model in args.models:
        run_id = make_run_id(symbol=group.symbol, model=model, fold=group.fold)
        command: list[str] | None = None

        try:
            run_dir = args.output_root / run_id
            action = prepare_run_directory(
                run_dir,
                remove_incomplete=args.remove_incomplete,
                dry_run=args.dry_run,
            )
            if action == "skip":
                progress.advance("skipped")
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
                if args.verbose:
                    progress.write_notice(f"DRY-RUN [{run_id}] {shlex.join(command)}")
                progress.advance("dry-run")
                continue

            _run_quietly(command)
            progress.advance("completed")
        except Exception as exc:
            failure = _failure_from_exception(
                group=group,
                run_id=run_id,
                command=command,
                exc=exc,
            )
            failures.append(failure)
            progress.advance("failed")
            progress.write_failure(failure)

    return GroupResult(failures=tuple(failures))


def run_matrix(args: Arguments) -> None:
    if shutil.which(RUNNER_COMMAND[0]) is None and not args.dry_run:
        raise FileNotFoundError(f"Required command not found: {RUNNER_COMMAND[0]}")

    base_config = apply_overrides(_read_json(args.base_config), args.overrides)
    datasets = discover_datasets(args.data_root, args.symbols)
    args.output_root.mkdir(parents=True, exist_ok=True)

    groups = [
        Group(symbol=symbol, dataset_dir=datasets[symbol], fold=fold)
        for symbol in args.symbols
        for fold in args.folds
    ]
    run_ids = [
        make_run_id(symbol=group.symbol, model=model, fold=group.fold)
        for group in groups
        for model in args.models
    ]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError(
            "The fixed run-ID convention produces duplicate IDs for the requested matrix"
        )

    progress = ProgressBar(len(run_ids))
    progress.start(workers=args.workers)
    failures: list[RunFailure] = []

    try:
        with tempfile.TemporaryDirectory(prefix="qrc-matrix-") as temporary:
            temp_dir = Path(temporary)
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = [
                    executor.submit(
                        execute_group,
                        group,
                        args=args,
                        base_config=base_config,
                        temp_dir=temp_dir,
                        progress=progress,
                    )
                    for group in groups
                ]
                for future in as_completed(futures):
                    result = future.result()
                    failures.extend(result.failures)
    finally:
        progress.close()

    summary = progress.summary()
    if failures:
        failed_runs = ", ".join(failure.run_id for failure in failures)
        raise SystemExit(
            f"{summary}. Matrix failed for {len(failures)} run(s): {failed_runs}"
        )

    mode = "Dry run complete" if args.dry_run else "Matrix complete"
    print(f"{mode}. {summary}.", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    try:
        run_matrix(parse_args(argv))
    except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
