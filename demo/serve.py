"""Cross-platform local HTTP server for the Q1 Live Imagination 3D web demo."""

from __future__ import annotations

import argparse
import http.server
import posixpath
import threading
import urllib.parse
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_PREFIXES = ("/demo/", "/assets/q1_v3/")


class ScopedDemoHandler(http.server.SimpleHTTPRequestHandler):
    """Serve only /demo/ and /assets/q1_v3/ so repository internals stay private."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, directory=str(REPO_ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _normalized_path(self) -> str:
        raw_path = urllib.parse.urlsplit(self.path).path
        return posixpath.normpath(urllib.parse.unquote(raw_path))

    def _is_allowed(self, normalized: str) -> bool:
        if normalized in ("/demo", "/assets/q1_v3"):
            return True
        return any(normalized.startswith(prefix) for prefix in ALLOWED_PREFIXES)

    def _check_access(self) -> bool:
        normalized = self._normalized_path()
        if normalized == "/":
            self.send_response(302)
            self.send_header("Location", "/demo/")
            self.end_headers()
            return False
        if not self._is_allowed(normalized):
            self.send_error(403, "Access restricted to /demo/ and /assets/q1_v3/")
            return False
        return True

    def do_GET(self) -> None:
        if self._check_access():
            super().do_GET()

    def do_HEAD(self) -> None:
        if self._check_access():
            super().do_HEAD()


def main() -> None:
    p = argparse.ArgumentParser(description="Serve the Q1 Live Imagination 3D web demo locally.")
    p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p.add_argument(
        "--no-browser", action="store_true", help="Do not open a browser tab automatically."
    )
    args = p.parse_args()

    url = f"http://{args.host}:{args.port}/demo/"
    server = http.server.ThreadingHTTPServer((args.host, args.port), ScopedDemoHandler)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    print(f"Serving Q1 Live Imagination viewer at {url} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
