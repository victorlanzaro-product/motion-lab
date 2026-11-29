"""One-command launcher for the Motion Lab visitor experience."""

from __future__ import annotations

import argparse
import platform
import shutil
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Callable, Sequence

import uvicorn

from backend.camera import CameraConfig
from backend.camera.select import CameraSelectionError, select_camera
from backend.vision import PoseModelError, ensure_model

ROOT = Path(__file__).resolve().parents[1]
EXPERIENCE_DIR = ROOT / "experience"
SOURCE_DIR = EXPERIENCE_DIR / "src"
DIST_DIR = EXPERIENCE_DIR / "dist"


class LauncherError(RuntimeError):
    """An actionable launcher setup or startup error."""


def build_is_stale(source_dir: Path = SOURCE_DIR, dist_dir: Path = DIST_DIR) -> bool:
    """Return whether the built index is absent or older than experience/src."""
    index = dist_dir / "index.html"
    if not index.is_file():
        return True
    sources = [path for path in source_dir.rglob("*") if path.is_file()] if source_dir.is_dir() else []
    return bool(sources) and max(path.stat().st_mtime for path in sources) > index.stat().st_mtime


def prepare_experience(
    *,
    no_build: bool = False,
    experience_dir: Path = EXPERIENCE_DIR,
    source_dir: Path = SOURCE_DIR,
    dist_dir: Path = DIST_DIR,
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., object] = subprocess.run,
) -> Path:
    """Build stale experience assets and return the directory to serve."""
    if no_build:
        if not (dist_dir / "index.html").is_file():
            raise LauncherError(
                f"Build ignorado (--no-build), mas {dist_dir / 'index.html'} não existe. "
                "Rode npm run build em experience/."
            )
        return dist_dir
    if not build_is_stale(source_dir, dist_dir):
        return dist_dir

    if which("node") is None or which("npm") is None:
        raise LauncherError(
            "Node.js e npm são necessários para compilar a experiência. "
            "Instale o Node.js em https://nodejs.org/ (ou no macOS com `brew install node`) "
            "e execute este comando novamente."
        )
    node_modules = experience_dir / "node_modules"
    commands = []
    if not node_modules.is_dir():
        commands.append(["npm", "ci"])
    commands.append(["npm", "run", "build"])
    for command in commands:
        try:
            run(command, cwd=experience_dir, check=True)
        except FileNotFoundError as exc:
            raise LauncherError(
                "Não foi possível encontrar node/npm. Instale o Node.js em "
                "https://nodejs.org/ (ou use `brew install node` no macOS)."
            ) from exc
        except subprocess.CalledProcessError as exc:
            raise LauncherError(f"Falha ao executar {' '.join(command)} em experience/.") from exc
    if not (dist_dir / "index.html").is_file():
        raise LauncherError("npm run build terminou sem gerar experience/dist/index.html.")
    return dist_dir


def check_port_available(host: str, port: int) -> None:
    """Fail before starting uvicorn when another process owns the port."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((host, port))
        except OSError as exc:
            raise LauncherError(
                f"A porta {port} está ocupada em {host}. Feche o processo que a usa "
                "ou escolha outra com --port."
            ) from exc


def open_experience(url: str) -> None:
    """Open a kiosk Chrome/Chromium on macOS, or the default browser elsewhere."""
    if platform.system() == "Darwin":
        for app in ("Google Chrome", "Chromium"):
            try:
                found = subprocess.run(
                    ["open", "-Ra", app], capture_output=True, check=False
                ).returncode == 0
            except FileNotFoundError:
                found = False
            if found:
                subprocess.Popen(["open", "-a", app, "--args", "--kiosk", f"--app={url}"])
                return
        subprocess.Popen(["open", url])
        return
    webbrowser.open(url)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inicia a experiência Motion Lab em tela cheia.")
    parser.add_argument("--camera", type=int, default=None, help="índice da câmera (pula a seleção automática)")
    parser.add_argument("--port", type=int, default=8000, help="porta local do servidor (padrão: 8000)")
    parser.add_argument("--no-build", action="store_true", help="não compila experience/ antes de iniciar")
    parser.add_argument(
        "--no-hands", action="store_true", help="desliga o rastreamento de mãos na experiência"
    )
    return parser


def get_web_components():
    """Load the web stack only when launching, keeping setup helpers lightweight."""
    from backend.web import WebConfig, create_app

    return WebConfig, create_app


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    host = "127.0.0.1"
    try:
        ensure_model()
    except PoseModelError as exc:
        print(f"Falha ao preparar o modelo de pose: {exc}", file=sys.stderr)
        return 1

    if args.camera is not None:
        camera_index = args.camera
        print(f"Câmera {camera_index} selecionada por --camera.")
    else:
        try:
            selection = select_camera()
        except CameraSelectionError as exc:
            print(f"Não foi possível selecionar uma câmera: {exc}", file=sys.stderr)
            return 1
        camera_index = selection.index
        print(f"Câmera {camera_index} selecionada automaticamente — {selection.explanation}.")

    try:
        frontend_dir = prepare_experience(no_build=args.no_build)
        check_port_available(host, args.port)
    except LauncherError as exc:
        print(f"Não foi possível iniciar a experiência: {exc}", file=sys.stderr)
        return 1

    url = f"http://{host}:{args.port}/"
    WebConfig, create_app = get_web_components()
    config = WebConfig(
        camera=CameraConfig(index=camera_index),
        actions_enabled=False,
        face_enabled=False,
        hands_enabled=not args.no_hands,
        allowed_origins=(url[:-1], f"http://localhost:{args.port}", f"http://[::1]:{args.port}"),
    )
    print(f"Experiência Motion Lab em {url} — Ctrl+C para encerrar.")
    open_experience(url)
    try:
        uvicorn.run(
            create_app(config, frontend_dir=frontend_dir),
            host=host,
            port=args.port,
            log_level="warning",
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
