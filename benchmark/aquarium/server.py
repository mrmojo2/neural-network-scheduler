#!/usr/bin/env python3
"""Serve the WebGL Aquarium from site/ and record its frame times.

    python3 server.py --port 8123 --frames frames.txt

Two changes are made to the page as it is served (site/ is not modified):
  * aquarium.html gets fpslog.js, which posts every frame's timestamp
    (performance.now(), ms) to /__frames; they are appended to --frames,
    one per line.
  * aquarium.js normally turns on normal maps and reflections only once it
    has run above 40 fps. Under a slow scheduler that would never happen and
    the scene would be *cheaper* to draw, rewarding the slow scheduler. The
    patch turns them on at the first frame in every run, so every scheduler
    draws the same scene.
"""
import argparse
import functools
import http.server
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE / "site"
PRETTY_OLD = "if (setPretty && g_fpsTimer.averageFPS > 40) {"
PRETTY_NEW = "if (setPretty) {"


class Handler(http.server.SimpleHTTPRequestHandler):
    frames: Path

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/__fpslog.js":
            return self._send((HERE / "fpslog.js").read_bytes(), "text/javascript")
        if path == "/aquarium/aquarium.html":
            html = (SITE / "aquarium/aquarium.html").read_text()
            html = html.replace("</body>", '<script src="/__fpslog.js"></script>\n</body>')
            return self._send(html.encode(), "text/html")
        if path == "/aquarium/aquarium.js":
            js = (SITE / "aquarium/aquarium.js").read_text()
            if PRETTY_OLD not in js:
                raise SystemExit("aquarium.js changed: cannot apply the quality patch")
            return self._send(js.replace(PRETTY_OLD, PRETTY_NEW).encode(), "text/javascript")
        return super().do_GET()

    def do_POST(self):
        if self.path != "/__frames":
            self.send_error(404)
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(self.frames, "a") as f:
            f.writelines(f"{t:.3f}\n" for t in data)
        self._send(b"ok", "text/plain")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--frames", type=Path, required=True)
    args = ap.parse_args()
    if not (SITE / "aquarium/aquarium.html").exists():
        raise SystemExit("run fetch.sh first")
    Handler.frames = args.frames
    handler = functools.partial(Handler, directory=str(SITE))
    http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
