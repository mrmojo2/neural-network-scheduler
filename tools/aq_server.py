#!/usr/bin/env python3
"""benchmark/aquarium/server.py (same page, same quality patch), but serving
fpslog_epoch.js: frame times are written as epoch milliseconds."""
import functools
import http.server
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmark" / "aquarium"))
import server  # noqa: E402


class Handler(server.Handler):
    def do_GET(self):
        if self.path.split("?")[0] == "/__fpslog.js":
            return self._send((HERE / "fpslog_epoch.js").read_bytes(), "text/javascript")
        return super().do_GET()


def main():
    port, frames = int(sys.argv[1]), Path(sys.argv[2])
    Handler.frames = frames
    handler = functools.partial(Handler, directory=str(server.SITE))
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


if __name__ == "__main__":
    main()
