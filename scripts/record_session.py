#!/usr/bin/env python3
"""Guide a real recording session through the existing owner WebSocket.

Only record_start/record_stop commands and aggregate record_status fields are
handled here. Frame payloads are discarded as soon as they are decoded; this
client never writes pixels or landmarks to disk.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Callable

from websockets.asyncio.client import connect

from backend.dataset.session_plan import TakePlan, build_session_plan
from backend.dataset.stats import dataset_stats
from backend.dataset.writer import DATASET_COLUMNS, DEFAULT_DATASET_PATH, DEFAULT_LABELS, DEFAULT_V2_DATASET_PATH, V2_LABELS
from backend.ml.train import DatasetError, train


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "ws://127.0.0.1:8000/ws"
DEFAULT_ORIGIN = "http://127.0.0.1:8000"
SUMMARY_DIR = ROOT / "data" / "training"


async def _prompt(input_fn: Callable[[str], str], prompt: str) -> str:
    """Read terminal input without blocking WebSocket status processing."""
    loop = asyncio.get_running_loop()
    result: asyncio.Future[str] = loop.create_future()

    def finish(value: str | None = None, error: BaseException | None = None) -> None:
        if result.done():
            return
        if error is not None:
            result.set_exception(error)
        else:
            result.set_result(value or "")

    def read() -> None:
        try:
            value = input_fn(prompt)
        except BaseException as exc:  # propagate Ctrl+C and EOF on the loop
            try:
                loop.call_soon_threadsafe(finish, None, exc)
            except RuntimeError:  # input returned after a canceled prompt closed its loop
                pass
        else:
            try:
                loop.call_soon_threadsafe(finish, value, None)
            except RuntimeError:  # input returned after a canceled prompt closed its loop
                pass

    threading.Thread(target=read, name="record-session-input", daemon=True).start()
    return await result


async def _read_server(socket: Any, events: asyncio.Queue[dict[str, Any]]) -> None:
    """Keep only recorder control messages; drop every frame and pixel payload."""
    try:
        while True:
            raw = await socket.recv()
            try:
                message = json.loads(raw) if isinstance(raw, str) else raw
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(message, dict):
                kind = message.get("type")
                if kind == "record_status":
                    status = {
                        key: message.get(key)
                        for key in ("recording", "label", "session_id", "written", "skipped", "owner", "error")
                    }
                    print(
                        f"\rGravados: {status.get('written', 0)} | ignorados: {status.get('skipped', 0)}",
                        end="",
                        flush=True,
                    )
                    await events.put(status)
                elif kind == "error":
                    await events.put({"type": "server_error", "error": message.get("message")})
            # Drop all other decoded content now. In particular, never retain
            # frame.image, face, landmarks, or feature payloads.
            del message, raw
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        await events.put({"type": "connection_error", "error": str(exc)})


async def _next_status(
    events: asyncio.Queue[dict[str, Any]], *, timeout: float, predicate: Callable[[dict[str, Any]], bool]
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("sem resposta record_status do servidor")
        event = await asyncio.wait_for(events.get(), timeout=remaining)
        if event.get("error"):
            raise RuntimeError(f"erro do servidor: {event['error']}")
        if event.get("type") in {"server_error", "connection_error"}:
            raise RuntimeError(event.get("error") or "conexão WebSocket encerrada")
        if event.get("error") is not None:
            raise RuntimeError(f"erro do gravador: {event['error']}")
        if predicate(event):
            return event


async def record_take(
    socket: Any,
    events: asyncio.Queue[dict[str, Any]],
    take: TakePlan,
    *,
    input_fn: Callable[[str], str] = input,
    sleep: Callable[[float], Any] = asyncio.sleep,
    countdown_seconds: int = 3,
    status_timeout: float = 10.0,
) -> dict[str, Any]:
    """Record one plan item and return its aggregate outcome.

    Enter aborts this take. ``r`` stops it and requests an immediate redo.
    Recorder errors stop the whole session through the raised exception.
    """
    print(f"\n\n{take.index + 1}. {take.label}: {take.instruction}")
    print("Prepare a pose before the countdown ends; keep shoulders and hips visible.")
    for remaining in range(countdown_seconds, 0, -1):
        print(f"{remaining}…", flush=True)
        await sleep(1)

    await socket.send(json.dumps({"type": "record_start", "label": take.label}))
    started = await _next_status(
        events,
        timeout=status_timeout,
        predicate=lambda event: bool(event.get("recording")) and event.get("label") == take.label and event.get("owner"),
    )
    session_id = started.get("session_id")
    input_task = asyncio.create_task(_prompt(input_fn, "Enter interrompe esta tomada; r para refazer; aguarde para completar: "))
    duration_task = asyncio.create_task(sleep(take.duration_seconds))
    status_task = asyncio.create_task(events.get())
    outcome = "completed"
    try:
        while True:
            done, _pending = await asyncio.wait(
                {input_task, duration_task, status_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if status_task in done:
                event = status_task.result()
                if event.get("error") is not None:
                    raise RuntimeError(f"erro do gravador: {event['error']}")
                if event.get("type") in {"server_error", "connection_error"}:
                    raise RuntimeError(event.get("error") or "conexão WebSocket encerrada")
                status_task = asyncio.create_task(events.get())
                continue
            if input_task in done:
                command = (await input_task).strip().lower()
                outcome = "redo" if command == "r" else "aborted"
            break
    finally:
        for task in (input_task, duration_task, status_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(input_task, duration_task, return_exceptions=True)

    await socket.send(json.dumps({"type": "record_stop"}))
    final = await _next_status(
        events,
        timeout=status_timeout,
        predicate=lambda event: not event.get("recording") and event.get("session_id") == session_id,
    )
    if final.get("error"):
        raise RuntimeError(f"erro do gravador: {final['error']}")
    result = {
        "plan_index": take.index,
        "label": take.label,
        "session_id": session_id,
        "status": outcome,
        "written": int(final.get("written") or 0),
        "skipped": int(final.get("skipped") or 0),
        "duration_seconds": take.duration_seconds,
    }
    print(f"\nTomada {outcome}: {result['written']} gravados, {result['skipped']} ignorados.")
    return result


def _print_stats(stats: dict[str, Any]) -> None:
    print(f"\nCobertura: {stats['path']}")
    for label, values in stats["labels"].items():
        print(f"  {label:<14} {values['rows']:>6} linhas  {values['sessions']:>2} sessões")
    if stats["problems"]:
        for problem in stats["problems"]:
            print(f"  FALTA: {problem}", file=sys.stderr)


def finish_dataset(
    dataset_path: Path,
    *,
    schema: int,
    allowed_labels: tuple[str, ...],
    stats_fn: Callable[..., dict[str, Any]] = dataset_stats,
    train_fn: Callable[..., Any] = train,
) -> dict[str, Any]:
    """Run the existing coverage and LOSO training paths for a dataset."""
    stats = stats_fn(dataset_path, allowed_labels=allowed_labels)
    _print_stats(stats)
    if not stats["ready"]:
        raise DatasetError("cobertura insuficiente: " + "; ".join(stats["problems"]))
    report = train_fn(dataset_path=dataset_path, schema=schema, cv_mode="loso")
    cv = report.cv
    print(
        f"schema v{schema} — macro-F1 LOSO: {cv['macro_f1_mean']:.3f} ± "
        f"{cv['macro_f1_std']:.3f} ({cv['folds_used']} dobras)"
    )
    result = {
        "schema": schema,
        "dataset": str(dataset_path),
        "coverage": stats,
        "macro_f1_mean": cv["macro_f1_mean"],
        "macro_f1_std": cv["macro_f1_std"],
        "folds_used": cv["folds_used"],
    }
    if schema == 2 and "wave" in allowed_labels:
        # The existing v1 trainer correctly refuses wave rows. Create a
        # temporary CSV view of the same v2 recordings containing only v1
        # classes, then send that view through the real v1 stats and trainer.
        with tempfile.TemporaryDirectory(prefix="motion-lab-v1-view-") as temp_dir:
            v1_view = Path(temp_dir) / "dataset.csv"
            with Path(dataset_path).open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                with v1_view.open("w", newline="", encoding="utf-8") as target:
                    writer = csv.DictWriter(target, fieldnames=DATASET_COLUMNS)
                    writer.writeheader()
                    for row in reader:
                        if row.get("label") in DEFAULT_LABELS:
                            writer.writerow(row)
            v1_stats = stats_fn(v1_view, allowed_labels=DEFAULT_LABELS)
            _print_stats(v1_stats)
            if not v1_stats["ready"]:
                raise DatasetError(
                    "cobertura insuficiente para v1: " + "; ".join(v1_stats["problems"])
                )
            v1_report = train_fn(dataset_path=v1_view, schema=1, cv_mode="loso")
            v1_cv = v1_report.cv
            print(
                f"schema v1 — macro-F1 LOSO: {v1_cv['macro_f1_mean']:.3f} ± "
                f"{v1_cv['macro_f1_std']:.3f} ({v1_cv['folds_used']} dobras)"
            )
            result["v1_evaluation"] = {
                "schema": 1,
                "dataset": str(dataset_path),
                "coverage": v1_stats,
                "macro_f1_mean": v1_cv["macro_f1_mean"],
                "macro_f1_std": v1_cv["macro_f1_std"],
                "folds_used": v1_cv["folds_used"],
            }
    return result


def _summary_path(now: datetime | None = None) -> Path:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return SUMMARY_DIR / f"record-session-{stamp}.json"


async def run_session(
    *,
    url: str = DEFAULT_URL,
    origin: str = DEFAULT_ORIGIN,
    takes_per_label: int = 3,
    duration_seconds: int = 20,
    seed: int = 42,
    dataset_path: Path | None = None,
    summary_path: Path | None = None,
    connector: Any = None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, Any]:
    """Connect as recorder owner, execute the server-approved randomized plan."""
    connector = connector or connect
    started_at = datetime.now(timezone.utc)
    completed: list[dict[str, Any]] = []
    plan: tuple[TakePlan, ...] = ()
    schema: int | None = None
    labels: tuple[str, ...] = ()
    evaluation: dict[str, Any] | None = None
    error: str | None = None
    try:
        async with connector(url, origin=origin) as socket:
            hello_raw = await asyncio.wait_for(socket.recv(), timeout=15)
            hello = json.loads(hello_raw) if isinstance(hello_raw, str) else hello_raw
            if not isinstance(hello, dict) or hello.get("type") != "hello":
                raise RuntimeError("o servidor não enviou a mensagem hello esperada")
            schema = hello.get("model_schema")
            labels = tuple(hello.get("record_labels") or ())
            if schema not in (1, 2) or labels not in (DEFAULT_LABELS, V2_LABELS):
                raise RuntimeError("model_schema/record_labels inválidos no hello do servidor")
            plan = build_session_plan(
                model_schema=schema,
                record_labels=labels,
                takes_per_label=takes_per_label,
                duration_seconds=duration_seconds,
                seed=seed,
            )
            status = json.loads(await asyncio.wait_for(socket.recv(), timeout=15))
            if status.get("type") != "record_status" or status.get("recording"):
                raise RuntimeError("o WebSocket não iniciou em estado ocioso")
            if status.get("error") is not None:
                raise RuntimeError(f"erro do gravador: {status['error']}")
            print(f"Conectado como dono de gravação; schema v{schema}, classes: {', '.join(labels)}.")
            print(f"Plano: {len(plan)} tomadas, {duration_seconds}s cada, seed={seed}.")
            events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            receiver = asyncio.create_task(_read_server(socket, events))
            try:
                position = 0
                while position < len(plan):
                    result = await record_take(socket, events, plan[position], input_fn=input_fn)
                    if result["status"] == "redo":
                        # Keep the same planned variation, but let the server
                        # allocate a fresh recording session ID.
                        result["redo_of"] = result["plan_index"]
                        completed.append(result)
                        continue
                    completed.append(result)
                    position += 1
            finally:
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
        actual_dataset = Path(dataset_path) if dataset_path else (
            DEFAULT_V2_DATASET_PATH if schema == 2 else DEFAULT_DATASET_PATH
        )
        evaluation = finish_dataset(actual_dataset, schema=schema, allowed_labels=labels)
    except Exception as exc:
        error = str(exc)
        print(f"\nSessão interrompida: {error}", file=sys.stderr)
    payload = {
        "started_at_utc": started_at.isoformat().replace("+00:00", "Z"),
        "model_schema": schema,
        "record_labels": list(labels),
        "seed": seed,
        "plan": [take.to_dict() for take in plan],
        "completed_takes": completed,
        "counts": {
            "written": sum(take["written"] for take in completed),
            "skipped": sum(take["skipped"] for take in completed),
            "completed": sum(take["status"] == "completed" for take in completed),
            "aborted": sum(take["status"] == "aborted" for take in completed),
            "redo_attempts": sum(take["status"] == "redo" for take in completed),
        },
        "evaluation": evaluation,
        "error": error,
    }
    target = Path(summary_path) if summary_path else _summary_path(started_at)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Resumo salvo em: {target}")
    if error:
        raise RuntimeError(error)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gravação guiada de dataset pelo WebSocket local.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--origin", default=DEFAULT_ORIGIN)
    parser.add_argument("--takes", type=int, default=3, help="tomadas por rótulo (padrão: 3)")
    parser.add_argument("--duration", type=int, default=20, help="segundos por tomada (padrão: 20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--finish", action="store_true", help="avaliar o dataset existente sem conectar")
    parser.add_argument("--schema", type=int, choices=(1, 2), default=1, help="schema usado por --finish")
    args = parser.parse_args(argv)
    try:
        if args.finish:
            labels = DEFAULT_LABELS if args.schema == 1 else V2_LABELS
            path = args.dataset or (DEFAULT_V2_DATASET_PATH if args.schema == 2 else DEFAULT_DATASET_PATH)
            finish_dataset(path, schema=args.schema, allowed_labels=labels)
            return 0
        if args.takes < 1 or args.duration < 1:
            parser.error("--takes e --duration precisam ser positivos")
        asyncio.run(
            run_session(
                url=args.url,
                origin=args.origin,
                takes_per_label=args.takes,
                duration_seconds=args.duration,
                seed=args.seed,
                dataset_path=args.dataset,
            )
        )
    except (RuntimeError, DatasetError, OSError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
