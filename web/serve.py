#!/usr/bin/env python3
"""
Local static HTTP server for Quran ASR WASM PWA.
Sets Cross-Origin Isolation headers (COOP + COEP + CORP) for multi-threaded
SharedArrayBuffer ONNX Runtime Web, plus application/wasm MIME type.
"""

import http.server
import pathlib
import sys

WEB_DIR = pathlib.Path(__file__).resolve().parent


class IsolatedHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".mjs": "application/javascript",
        ".js": "application/javascript",
        ".webmanifest": "application/manifest+json",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), IsolatedHandler) as srv:
        print(f"Serving {WEB_DIR} at http://127.0.0.1:{port} (COOP+COEP enabled)")
        srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
