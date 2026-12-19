"""Launch the full SatScene Studio inside a native macOS desktop window.

The existing FastAPI application is served on a private loopback socket and
rendered by pywebview's native macOS WebKit host. No external browser is opened.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

LOOPBACK = "127.0.0.1"
DEFAULT_WIDTH = 1440
DEFAULT_HEIGHT = 960
MIN_WIDTH = 1024
MIN_HEIGHT = 720
STARTUP_TIMEOUT = 45.0


def create_loopback_listener(port: int = 0) -> socket.socket:
    """Bind the Studio server to localhost and keep the socket reserved.

    Port zero asks the operating system for an available ephemeral port. The
    bound socket is passed directly to Uvicorn, avoiding a port-selection race.
    """
    if not 0 <= int(port) <= 65535:
        raise ValueError("port must be between 0 and 65535")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((LOOPBACK, int(port)))
        listener.listen(128)
        listener.set_inheritable(False)
    except OSError:
        listener.close()
        raise
    return listener


def start_studio_server(
    app: Any,
    listener: socket.socket,
    startup_timeout: float = STARTUP_TIMEOUT,
):
    """Start the existing FastAPI Studio app in a managed background thread."""
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError(
            "Studio dependencies are missing. Install with "
            "`python -m pip install -e '.[studio,studio-macos]'`."
        ) from error

    port = int(listener.getsockname()[1])
    config = uvicorn.Config(
        app,
        host=LOOPBACK,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    failures: list[BaseException] = []

    def serve() -> None:
        try:
            server.run(sockets=[listener])
        except BaseException as error:  # surfaced to the GUI launcher
            failures.append(error)

    thread = threading.Thread(
        target=serve,
        name="satscene-studio-server",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + max(float(startup_timeout), 0.1)
    while time.monotonic() < deadline:
        if server.started:
            return server, thread
        if not thread.is_alive():
            detail = str(failures[0]) if failures else "Uvicorn stopped unexpectedly"
            raise RuntimeError(f"Could not start the SatScene Studio server: {detail}")
        time.sleep(0.05)

    server.should_exit = True
    thread.join(timeout=3)
    raise TimeoutError(
        f"SatScene Studio did not become ready within {startup_timeout:.0f} seconds."
    )


def stop_studio_server(server: Any, thread: threading.Thread, timeout: float = 8.0) -> None:
    """Ask Uvicorn to shut down and wait briefly for its cleanup hooks."""
    if server is not None:
        server.should_exit = True
    if thread is not None and thread.is_alive():
        thread.join(timeout=max(float(timeout), 0.1))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full SatScene Studio in a native macOS window."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="localhost server port (default: choose an available port)",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--debug", action="store_true", help="enable WebView developer tools")
    return parser


def launch_studio_window(
    app: Any,
    *,
    port: int = 0,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    debug: bool = False,
    webview_api: Any | None = None,
) -> None:
    """Show the FastAPI Studio app in a native macOS WebKit window."""
    if sys.platform != "darwin":
        raise RuntimeError("The native SatScene Studio window is available on macOS only.")

    if webview_api is None:
        try:
            import webview as webview_api
        except ImportError as error:
            raise RuntimeError(
                "The native macOS window dependency is missing. Install with "
                "`python -m pip install -e '.[studio,studio-macos]'`."
            ) from error

    listener = create_loopback_listener(port)
    server = None
    thread = None
    try:
        server, thread = start_studio_server(app, listener)
        actual_port = int(listener.getsockname()[1])
        url = f"http://{LOOPBACK}:{actual_port}/"

        window = webview_api.create_window(
            "SatScene Studio",
            url,
            width=max(int(width), MIN_WIDTH),
            height=max(int(height), MIN_HEIGHT),
            min_size=(MIN_WIDTH, MIN_HEIGHT),
            background_color="#0b1220",
            text_select=True,
            confirm_close=True,
        )

        def on_window_closed(*_args) -> None:
            if server is not None:
                server.should_exit = True

        window.events.closed += on_window_closed
        print("SatScene Studio is running in its native macOS window.")
        print(f"Private local service: {url}")
        # On macOS pywebview selects its native Cocoa/WebKit backend automatically.
        webview_api.start(debug=bool(debug))
    finally:
        stop_studio_server(server, thread)
        try:
            listener.close()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> None:
    """CLI entry point. Run from any directory using the project environment."""
    if sys.platform != "darwin":
        raise SystemExit("satscene-studio-desktop requires macOS.")

    args = build_parser().parse_args(argv)
    if not 0 <= args.port <= 65535:
        raise SystemExit("--port must be between 0 and 65535")

    # Studio paths and the local Qwen config are project-relative.
    project_root = Path(__file__).resolve().parents[2]
    os.chdir(project_root)

    try:
        from .webserver import app
        launch_studio_window(
            app,
            port=args.port,
            width=args.width,
            height=args.height,
            debug=args.debug,
        )
    except (RuntimeError, TimeoutError, OSError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
