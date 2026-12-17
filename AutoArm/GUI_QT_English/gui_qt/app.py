"""PySide6 desktop shell for the standalone GUI_QT application.

GUI_QT keeps its own FastAPI backend and frontend files so it can run even when
the sibling GUI_Web folder is absent. It still uses the shared vppv_voice
runtime package from the surgicalcopilot project.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-gpu")

import requests
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox, QSizePolicy


APP_TITLE = "SurRoL - AI Autonomous Surgical Assistant"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8006
BACKEND_READY_PATH = "/api/build"


@dataclass(frozen=True)
class ProjectPaths:
    gui_qt: Path
    project_root: Path
    backend: Path
    frontend: Path
    vppv_voice: Path


def resolve_project_paths() -> ProjectPaths:
    gui_qt = Path(__file__).resolve().parents[1]
    project_root = gui_qt.parent
    backend = gui_qt / "backend"
    frontend = gui_qt / "frontend"
    vppv_voice = project_root / "vppv_voice"

    missing = [str(path) for path in (backend, frontend, vppv_voice) if not path.is_dir()]
    if missing:
        raise RuntimeError(
            "GUI_QT is missing required local/runtime folders: "
            + ", ".join(missing)
        )
    return ProjectPaths(
        gui_qt=gui_qt,
        project_root=project_root,
        backend=backend,
        frontend=frontend,
        vppv_voice=vppv_voice,
    )


def prepare_imports(paths: ProjectPaths) -> None:
    for path in (paths.gui_qt, paths.vppv_voice):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)

    # The existing runtime resolves several config files relative to vppv_voice.
    os.chdir(paths.vppv_voice)


def pick_backend_port(host: str, preferred_port: int) -> int:
    port = max(1, int(preferred_port))
    for candidate in range(port, port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
            except OSError:
                continue
            return candidate
    raise RuntimeError(f"No free TCP port found from {port} to {port + 49}.")


class BackendServer:
    def __init__(self, host: str, port: int, app_dir: Path) -> None:
        self.host = host
        self.port = port
        self.app_dir = app_dir
        self.url = f"http://{host}:{port}/"
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        gui_root = self.app_dir.parent
        runtime_dir = gui_root.parent / "vppv_voice"
        env = os.environ.copy()
        python_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(part for part in (str(gui_root), python_path) if part)
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app:app",
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--no-access-log",
                "--log-level",
                os.environ.get("GUI_QT_UVICORN_LOG_LEVEL", "warning"),
            ],
            cwd=runtime_dir,
            env=env,
            start_new_session=True,
        )
        print(f"[GUI_QT_BACKEND] started pid={self._process.pid} port={self.port}", flush=True)

    def wait_until_ready(self, timeout_sec: float = 20.0) -> None:
        deadline = time.monotonic() + timeout_sec
        ready_url = self.url.rstrip("/") + BACKEND_READY_PATH
        last_error: Exception | None = None

        while time.monotonic() < deadline:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError(f"Backend exited during startup with code {self._process.returncode}")
            try:
                res = requests.get(ready_url, timeout=0.5)
                if res.ok:
                    return
                last_error = RuntimeError(f"Backend returned HTTP {res.status_code}")
            except requests.RequestException as exc:
                last_error = exc
            time.sleep(0.15)

        detail = f": {last_error}" if last_error else ""
        raise TimeoutError(f"Backend did not become ready within {timeout_sec:.1f}s{detail}")

    def stop(self) -> None:
        process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, 9)
            except ProcessLookupError:
                pass
            process.wait(timeout=2.0)
        print(f"[GUI_QT_BACKEND] stopped pid={process.pid}", flush=True)


class LoggingWebPage(QWebEnginePage):
    def __init__(self, parent=None, *, popup_factory=None) -> None:
        super().__init__(parent)
        self._popup_factory = popup_factory

    def javaScriptConsoleMessage(self, level, message, line_number, source_id):  # noqa: N802 - Qt API.
        level_name = getattr(level, "name", str(level))
        print(
            f"[QT_JS_CONSOLE] level={level_name} line={line_number} source={source_id}: {message}",
            flush=True,
        )

    def createWindow(self, window_type):  # noqa: N802 - Qt API.
        if self._popup_factory is not None:
            return self._popup_factory(window_type)
        return super().createWindow(window_type)


class DesktopWindow(QMainWindow):
    def __init__(self, backend: BackendServer) -> None:
        super().__init__()
        self.backend = backend
        self.setWindowTitle(APP_TITLE)
        self.resize(1500, 980)
        self._popup_windows: list[QMainWindow] = []


        self.web = QWebEngineView(self)
        profile = QWebEngineProfile.defaultProfile()
        profile.setHttpCacheType(QWebEngineProfile.MemoryHttpCache)
        profile.setPersistentCookiesPolicy(QWebEngineProfile.NoPersistentCookies)
        self.web.setPage(LoggingWebPage(self.web, popup_factory=self._create_web_popup_page))
        self.web.settings().setAttribute(
            QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,
            True,
        )
        print(
            f"[GUI_QT_WEBENGINE_PROFILE] default_profile=True cache=MemoryHttpCache",
            flush=True,
        )
        self.web.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCentralWidget(self.web)

        self._install_load_handlers()
        self._install_shortcuts()

        self.web.setUrl(QUrl(self._fresh_frontend_url()))

    def _create_web_popup_page(self, _window_type) -> QWebEnginePage:
        popup = QMainWindow(self)
        popup.setWindowTitle("SurRoL - Trajectory Preview")
        popup.resize(1500, 940)
        popup.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        popup_web = QWebEngineView(popup)
        popup_page = LoggingWebPage(popup_web)
        popup_page.windowCloseRequested.connect(popup.close)
        popup_web.setPage(popup_page)
        popup_web.settings().setAttribute(
            QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,
            True,
        )
        popup_web.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        popup.setCentralWidget(popup_web)

        self._popup_windows.append(popup)

        def forget_popup(*_args) -> None:
            if popup in self._popup_windows:
                self._popup_windows.remove(popup)

        popup.destroyed.connect(forget_popup)
        popup.show()
        print("[GUI_QT_PREVIEW_WINDOW] opened", flush=True)
        return popup_page

    def _fresh_frontend_url(self) -> str:
        frontend = self.backend.app_dir.parent / "frontend" / "index.html"
        stamp = int(frontend.stat().st_mtime)
        separator = "&" if "?" in self.backend.url else "?"
        return (
            f"{self.backend.url}{separator}frontend_mtime={stamp}"
        )

    def _install_load_handlers(self) -> None:
        self.web.loadStarted.connect(self._on_load_started)
        self.web.loadProgress.connect(self._on_load_progress)
        self.web.loadFinished.connect(self._on_load_finished)

    def _on_load_started(self) -> None:
        print(
            f"[GUI_QT_WEBENGINE] load_started current_url={self.web.url().toString()} fresh_url={self._fresh_frontend_url()}",
            flush=True,
        )

    def _on_load_progress(self, progress: int) -> None:
        if progress in {25, 50, 75, 100}:
            print(f"[GUI_QT_WEBENGINE] load_progress={progress}", flush=True)

    def _install_shortcuts(self) -> None:
        QShortcut(QKeySequence.Refresh, self, activated=self._reload_frontend)

    def _reload_frontend(self) -> None:
        print(f"[GUI_QT_WEBENGINE] manual_refresh_f5 current_url={self.web.url().toString()}", flush=True)
        self.web.reload()

    def _on_load_finished(self, ok: bool) -> None:
        print(f"[GUI_QT_WEBENGINE] load_finished ok={ok} url={self.web.url().toString()}", flush=True)
        if ok:
            return
        QMessageBox.warning(
            self,
            "GUI Load Failed",
            f"The desktop window could not load {self.backend.url}.",
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API.
        for popup in list(self._popup_windows):
            popup.close()
        self.backend.stop()
        super().closeEvent(event)


def parse_port() -> int:
    raw = os.environ.get("GUI_QT_PORT", str(DEFAULT_PORT)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"GUI_QT_PORT must be an integer, got {raw!r}.") from exc


def main() -> int:
    """Desktop launcher: start FastAPI on :8006 and open the Qt WebEngine window."""
    backend = None

    def stop_on_signal(signum, _frame):
        app = QApplication.instance()
        if app is None:
            raise SystemExit(128 + signum)
        app.exit(128 + signum)

    signal.signal(signal.SIGTERM, stop_on_signal)
    signal.signal(signal.SIGINT, stop_on_signal)
    try:
        paths = resolve_project_paths()
        print(
            f"[GUI_QT_STARTUP_PATHS] gui_qt={paths.gui_qt} backend={paths.backend} frontend={paths.frontend}",
            flush=True,
        )
        prepare_imports(paths)
        host = os.environ.get("GUI_QT_HOST", DEFAULT_HOST).strip() or DEFAULT_HOST
        port = pick_backend_port(host, parse_port())
        backend = BackendServer(host=host, port=port, app_dir=paths.backend)
        backend.start()
        backend.wait_until_ready(timeout_sec=float(os.environ.get("GUI_QT_BACKEND_TIMEOUT", "30")))
        build_res = requests.get(backend.url.rstrip("/") + "/api/build", timeout=2.0)
        build_res.raise_for_status()
        print(f"[GUI_QT_STARTUP_BUILD] {build_res.text}", flush=True)

        app = QApplication(sys.argv)
        app.setApplicationName(APP_TITLE)
        # Keep Python signal handlers responsive while Qt owns the event loop.
        signal_timer = QTimer(app)
        signal_timer.timeout.connect(lambda: None)
        signal_timer.start(200)
        window = DesktopWindow(backend)
        window.show()
        return int(app.exec())
    except Exception as exc:  # noqa: BLE001 - startup error path.
        print(f"GUI_QT startup failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if backend is not None:
            backend.stop()
