from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from backend.camera.select import CameraDiagnostic, CameraSelection
from scripts import experience


def test_build_is_stale_when_dist_is_missing_or_older_than_source(tmp_path: Path):
    source = tmp_path / "src"
    dist = tmp_path / "dist"
    (source / "nested").mkdir(parents=True)
    (source / "nested" / "main.ts").write_text("source", encoding="utf-8")
    assert experience.build_is_stale(source, dist)

    dist.mkdir()
    index = dist / "index.html"
    index.write_text("built", encoding="utf-8")
    os.utime(source / "nested" / "main.ts", (index.stat().st_mtime + 1, index.stat().st_mtime + 1))
    assert experience.build_is_stale(source, dist)

    source_mtime = (source / "nested" / "main.ts").stat().st_mtime
    os.utime(index, (source_mtime + 1, source_mtime + 1))
    assert not experience.build_is_stale(source, dist)


def test_prepare_experience_runs_npm_ci_only_without_node_modules_then_builds(tmp_path: Path):
    project = tmp_path / "experience"
    source = project / "src"
    dist = project / "dist"
    source.mkdir(parents=True)
    (source / "app.ts").write_text("source", encoding="utf-8")
    commands = []

    def fake_run(command, *, cwd, check):
        commands.append((command, cwd, check))
        if command[-1] == "build":
            dist.mkdir()
            (dist / "index.html").write_text("built", encoding="utf-8")

    result = experience.prepare_experience(
        experience_dir=project,
        source_dir=source,
        dist_dir=dist,
        which=lambda name: f"/usr/bin/{name}",
        run=fake_run,
    )

    assert result == dist
    assert [command for command, _cwd, _check in commands] == [
        ["npm", "ci"],
        ["npm", "run", "build"],
    ]
    assert all(cwd == project and check for _command, cwd, check in commands)


def test_prepare_experience_no_build_does_not_run_npm(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("built", encoding="utf-8")

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("npm must not run with --no-build")

    assert experience.prepare_experience(
        no_build=True, dist_dir=dist, run=should_not_run
    ) == dist


def test_launcher_argument_flow_fakes_model_camera_build_port_browser_and_server(
    monkeypatch, tmp_path: Path, capsys
):
    dist = tmp_path / "dist"
    diagnostic = CameraDiagnostic(2, True, True, 3, 140.0, 25.0, 142.5, "usable live stream")
    selection = CameraSelection(2, (diagnostic,))
    observed = {}

    monkeypatch.setattr(experience, "ensure_model", lambda: observed.setdefault("model", True))
    monkeypatch.setattr(experience, "select_camera", lambda: selection)
    monkeypatch.setattr(experience, "prepare_experience", lambda **kwargs: dist)
    monkeypatch.setattr(experience, "check_port_available", lambda host, port: observed.update(port=(host, port)))
    monkeypatch.setattr(experience, "open_experience", lambda url: observed.update(url=url))
    def fake_web_components():
        def config_type(**kwargs):
            return SimpleNamespace(**kwargs)

        def create_app(config, frontend_dir):
            observed.update(config=config, frontend_dir=frontend_dir)
            return "fake-app"

        return config_type, create_app

    monkeypatch.setattr(experience, "get_web_components", fake_web_components)
    monkeypatch.setattr(
        experience.uvicorn,
        "run",
        lambda app, **kwargs: observed.update(app=app, server=kwargs),
    )

    # Use an ephemeral non-default port: the fake ensures this test opens no
    # listener and can never touch a user's service on port 8000.
    assert experience.main(["--port", "8123"]) == 0

    assert observed["model"] is True
    assert observed["port"] == ("127.0.0.1", 8123)
    assert observed["url"] == "http://127.0.0.1:8123/"
    assert observed["config"].camera.index == 2
    assert observed["config"].actions_enabled is False
    assert observed["config"].face_enabled is False
    assert "http://127.0.0.1:8123" in observed["config"].allowed_origins
    assert observed["frontend_dir"] == dist
    assert observed["server"] == {"host": "127.0.0.1", "port": 8123, "log_level": "warning"}
    assert "Câmera 2 selecionada automaticamente" in capsys.readouterr().out


def test_camera_argument_skips_automatic_probe(monkeypatch, tmp_path: Path):
    observed = {}
    monkeypatch.setattr(experience, "ensure_model", lambda: None)
    monkeypatch.setattr(experience, "select_camera", lambda: (_ for _ in ()).throw(AssertionError("probe")))
    monkeypatch.setattr(experience, "prepare_experience", lambda **kwargs: tmp_path)
    monkeypatch.setattr(experience, "check_port_available", lambda *_args: None)
    monkeypatch.setattr(experience, "open_experience", lambda _url: None)
    monkeypatch.setattr(
        experience,
        "get_web_components",
        lambda: (lambda **kwargs: SimpleNamespace(**kwargs), lambda config, frontend_dir: observed.update(config=config)),
    )
    monkeypatch.setattr(experience.uvicorn, "run", lambda *_args, **_kwargs: None)

    assert experience.main(["--camera", "1", "--port", "8124", "--no-build"]) == 0
    assert observed["config"].camera.index == 1
