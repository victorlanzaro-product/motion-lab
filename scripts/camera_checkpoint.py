#!/usr/bin/env python3
"""Guide and summarize the Sprint 19/20 local camera checkpoint.

Run beside the browser/server: ``uv run python scripts/camera_checkpoint.py``.
This is a passive WebSocket observer. It never sends commands to the server.
Only aggregate counts and timing are written; frame pixels and biometric or
coordinate fields are dropped as soon as each message is inspected.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

from websockets.asyncio.client import connect

from backend.web.checkpoint import SegmentAggregator, render_markdown


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "camera-checkpoint"
NEGATIVE_SEGMENT_SECONDS = 30

# Text and expectations follow docs/sprints/19-20-roteiro-camera.md.
STEPS: tuple[dict[str, str], ...] = (
    {"id": "A1", "instruction": "Saia do quadro: teste sem ninguém diante da câmera.", "expected": "Nenhuma pessoa detectada; nunca 'parado' ou 'idle'."},
    {"id": "A2", "instruction": "Fique com um braço fora do quadro, pela borda.", "expected": "A mensagem cita a junta e a borda do lado certo da tela."},
    {"id": "A3", "instruction": "Afaste-se até cerca de 3–4 m.", "expected": "Aproxime-se da câmera."},
    {"id": "A4", "instruction": "Chegue a cerca de 0,5 m da câmera.", "expected": "Afaste-se da câmera."},
    {"id": "A5", "instruction": "Sem olhar o roteiro, siga só as instruções da tela e mantenha a posição.", "expected": "A barra enche e a etapa vira Gesto; anote o tempo até guidance.stable."},
    {"id": "A6", "instruction": "Levante um braço acima do ombro.", "expected": "A etapa vira Concluído; anote o tempo."},
    {"id": "A7", "instruction": "Clique em Refazer calibração e segure a posição de novo.", "expected": "Volta para Enquadramento e pede para segurar a posição."},
    {"id": "A8", "instruction": "Considere A1–A7: houve momento sem instrução útil? Faça esta etapa durante o momento escolhido.", "expected": "Anote qual momento ficou sem instrução útil."},
    {"id": "B1", "instruction": "Sem armar, faça os três gestos: braço levantado, braços cruzados e braços abertos.", "expected": "Nenhuma ação acontece."},
    {"id": "B2", "instruction": "Clique em Armar no navegador e aguarde o aquecimento.", "expected": "AÇÕES ARMADAS aparece após cerca de 1 s."},
    {"id": "B3", "instruction": "Faça 5 vezes cada gesto: arm_raised, arms_crossed e arms_open.", "expected": "Conte acertos: marcador, congelar/descongelar e abrir/fechar calibração."},
    {"id": "B4", "instruction": "Abra uma segunda aba do navegador.", "expected": "A segunda aba avisa que ações estão armadas em outra aba e não executa nada."},
    {"id": "B5", "instruction": "Faça um gesto e aperte Esc ou Cancelar durante a contagem regressiva.", "expected": "Nada é executado; tente 3 vezes e conte cancelamentos."},
    {"id": "B6", "instruction": "Faça um gesto e saia do quadro durante a contagem regressiva.", "expected": "A ação é cancelada."},
    {"id": "B7", "instruction": "Clique em Desarmar.", "expected": "O aviso some e os gestos não disparam mais."},
    {"id": "N1", "instruction": "Com as ações armadas, coce a cabeça ou arrume o cabelo naturalmente.", "expected": "Nenhuma ação executada sem querer durante 30 s."},
    {"id": "N2", "instruction": "Com as ações armadas, espreguice naturalmente.", "expected": "Nenhuma ação executada sem querer durante 30 s."},
    {"id": "N3", "instruction": "Com as ações armadas, cruze os braços como quem espera.", "expected": "Nenhuma ação executada sem querer durante 30 s."},
    {"id": "N4", "instruction": "Com as ações armadas, gesticule como falando ao telefone.", "expected": "Nenhuma ação executada sem querer durante 30 s."},
    {"id": "N5", "instruction": "Com as ações armadas, pegue algo na mesa e volte.", "expected": "Nenhuma ação executada sem querer durante 30 s."},
    {"id": "N6", "instruction": "Com as ações armadas, acene (wave não está mapeado).", "expected": "Nenhuma ação executada sem querer durante 30 s."},
)


async def _prompt(input_fn: Callable[[str], str], prompt: str) -> str:
    loop = asyncio.get_running_loop()
    result: asyncio.Future[str] = loop.create_future()

    def set_result(value: str) -> None:
        if not result.done():
            result.set_result(value)

    def set_exception(exc: BaseException) -> None:
        if not result.done():
            result.set_exception(exc)

    def read_input() -> None:
        try:
            value = input_fn(prompt)
        except BaseException as exc:
            loop.call_soon_threadsafe(set_exception, exc)
        else:
            loop.call_soon_threadsafe(set_result, value)

    # A daemon thread lets Ctrl+C flush partial results even if the terminal
    # input call is still blocked; asyncio's default executor waits on workers.
    threading.Thread(target=read_input, name="camera-checkpoint-input", daemon=True).start()
    return await result


async def run_checkpoint(
    *,
    url: str = "ws://127.0.0.1:8000/ws",
    origin: str = "http://127.0.0.1:8000",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    input_fn: Callable[[str], str] = input,
    connector: Any = None,
    negative_duration: int = NEGATIVE_SEGMENT_SECONDS,
) -> Path:
    """Run the interactive session and write partial or complete aggregates."""
    connector = connector or connect
    started = datetime.now(timezone.utc)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    report_steps: list[dict[str, Any]] = []
    active: SegmentAggregator | None = None
    active_started: float | None = None
    fatal = False

    async def receive_messages(socket: Any) -> None:
        nonlocal fatal
        try:
            while True:
                raw = await socket.recv()
                try:
                    message = json.loads(raw) if isinstance(raw, str) else raw
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(message, dict):
                    continue
                kind = message.get("type")
                if kind == "error" and message.get("fatal", True):
                    detail = message.get("message")
                    print(f"\nErro fatal informado pelo servidor: {detail or 'falha sem detalhes'}", file=sys.stderr)
                    fatal = True
                    del message, raw
                    return
                if active is not None:
                    # action_event is sent only to the owning browser tab. We
                    # therefore infer committed/cancelled outcomes from the
                    # broadcast action_status transitions as a passive observer.
                    active.observe(message)
                # Do not retain frame.image, landmarks, face, trail, or any raw
                # message. Dropping references here keeps the observer private.
                del message, raw
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"\nConexão WebSocket encerrada: {exc}", file=sys.stderr)

    try:
        async with connector(url, origin=origin) as socket:
            receiver = asyncio.create_task(receive_messages(socket))
            try:
                print("Observador conectado. Nenhum comando será enviado ao servidor.")
                for step_def in STEPS:
                    if fatal or receiver.done():
                        break
                    sid = step_def["id"]
                    print(f"\n{sid} — {step_def['instruction']}")
                    print(f"Esperado: {step_def['expected']}")
                    note = (await _prompt(input_fn, "Nota opcional (Enter para nenhuma): ")).strip()
                    command = (await _prompt(input_fn, "Enter para iniciar; s para pular: ")).strip().lower()
                    step = {"id": sid, "instruction": step_def["instruction"], "expected": step_def["expected"], "notes": note, "skipped": command == "s"}
                    if sid.startswith("N"):
                        step["target_duration_seconds"] = negative_duration
                    report_steps.append(step)
                    if step["skipped"]:
                        continue

                    active = SegmentAggregator()
                    active_started = time.monotonic()
                    print(f"{sid} iniciado.")
                    try:
                        if sid.startswith("N"):
                            for remaining in range(negative_duration, 0, -1):
                                if fatal or receiver.done():
                                    break
                                print(f"\rTempo restante: {remaining:2d} s", end="", flush=True)
                                await asyncio.sleep(1)
                            print("\rTempo encerrado.             ")
                        else:
                            end_task = asyncio.create_task(_prompt(input_fn, "Enter para encerrar esta etapa: "))
                            while not end_task.done() and not fatal and not receiver.done():
                                await asyncio.wait({end_task, receiver}, timeout=0.2, return_when=asyncio.FIRST_COMPLETED)
                            if end_task.done():
                                await end_task
                            else:
                                end_task.cancel()
                                await asyncio.gather(end_task, return_exceptions=True)
                    finally:
                        step["aggregates"] = active.result(duration_seconds=time.monotonic() - active_started)
                        active = None
                        active_started = None
                    print(f"{sid} encerrado: {step['aggregates']['frames']} frames observados.")
            finally:
                if active is not None:
                    step = report_steps[-1]
                    step["aggregates"] = active.result(duration_seconds=time.monotonic() - (active_started or time.monotonic()))
                    active = None
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
    except KeyboardInterrupt:
        print("\nInterrompido; salvando os resultados parciais.", file=sys.stderr)
    except asyncio.CancelledError:
        # asyncio.run cancels this task on the first Ctrl+C; suppress the
        # cancellation here long enough to write the partial aggregate files.
        print("\nInterrompido; salvando os resultados parciais.", file=sys.stderr)
    except Exception as exc:
        print(
            "Não foi possível conectar ao servidor WebSocket. Confira se o servidor está rodando em "
            f"{url} e tente novamente. Detalhe: {exc}",
            file=sys.stderr,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "started_at_utc": started.isoformat().replace("+00:00", "Z"),
        "observer": True,
        "steps": report_steps,
    }
    json_path = output_dir / f"{stamp}.json"
    markdown_path = output_dir / f"{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report_steps, timestamp=payload["started_at_utc"]), encoding="utf-8")
    print(f"Resumo salvo em: {markdown_path}")
    return markdown_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sessão guiada de checkpoint de câmera (somente observador).")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws", help="URL do WebSocket")
    parser.add_argument("--origin", default="http://127.0.0.1:8000", help="Origin enviado no handshake")
    args = parser.parse_args(argv)
    try:
        asyncio.run(run_checkpoint(url=args.url, origin=args.origin))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
