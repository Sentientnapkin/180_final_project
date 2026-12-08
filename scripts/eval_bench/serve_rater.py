#!/usr/bin/env python3
"""Blinded human rating app (zero dependencies: stdlib http.server + one static HTML/JS page).

  python3 scripts/eval_bench/serve_rater.py setup     # symlink Exp 1 clips into human_rater/media/clip_XXX.mp4,
                                                     # write 9-frame strips + pairs.json
  python3 scripts/eval_bench/serve_rater.py serve --port 8765
  python3 scripts/eval_bench/serve_rater.py serve --port 8765 --deck <dir>   # a built deck: <dir>/deck.json (served as
                                                     # session.json), <dir>/media/item_XXX.mp4, <dir>/strips/item_XXX.jpg
Tunnel from your laptop:  ssh -N -L 8765:localhost:8765 <user>@<this-host>   then open http://localhost:8765

Ratings are POSTed to /save and written to human_rater/ratings/rater_<id>.json (one file per rater, overwritten
with the full session each save). Only blinded clip ids reach the browser; no paths or method names.
"""
import argparse
import json
import random
import re
import subprocess
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/data/backups/rganapa/Sebastian/morph_runs/eval_framework")
RATER = ROOT / "human_rater"
MANIFEST = ROOT / "exp1_stress_test/exp1_manifest.json"
HTML = Path(__file__).with_name("rater_ui.html")


def setup(n_pairs=12, seed=7):
    man = json.loads(MANIFEST.read_text())["clips"]
    media = RATER / "media"
    strips = RATER / "strips"
    media.mkdir(parents=True, exist_ok=True)
    strips.mkdir(parents=True, exist_ok=True)
    (RATER / "ratings").mkdir(exist_ok=True)
    clips = []
    for c in man:
        link = media / f"{c['id']}.mp4"
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(c["path"])
        strip = strips / f"{c['id']}.jpg"
        if not strip.exists():  # 9 evenly spaced frames, one row
            n = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                                    "stream=nb_read_packets", "-of", "csv=p=0", c["path"]], capture_output=True,
                                   text=True).stdout.strip() or 49)
            step = max(1, (n - 1) // 8)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", c["path"], "-vf",
                            f"select='not(mod(n\\,{step}))',scale=240:-2,tile=9x1", "-frames:v", "1", "-q:v", "4",
                            str(strip)], check=False)
        clips.append({"id": c["id"], "task": c["task"]})
    rng = random.Random(seed)
    by_task = {}
    for c in clips:
        by_task.setdefault(c["task"], []).append(c["id"])
    pairs = []
    pool = [(a, b) for ids in by_task.values() for i, a in enumerate(ids) for b in ids[i + 1:]]
    rng.shuffle(pool)
    for a, b in pool[:n_pairs]:  # every pair is scheduled in both orders -> 4-bucket swap consistency
        pairs += [{"pair": f"{a}|{b}", "left": a, "right": b}, {"pair": f"{a}|{b}", "left": b, "right": a}]
    rng.shuffle(pairs)
    (RATER / "session.json").write_text(json.dumps({"clips": clips, "pairs": pairs}, indent=1))
    print(f"{len(clips)} clips, {len(pairs)} pair trials -> {RATER}")


SESSION = "session.json"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(RATER), **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not re.fullmatch(r"/(session\.json|media/(clip|item)_\d{3}\.mp4|strips/(clip|item)_\d{3}\.jpg)", self.path):
            self.send_error(404)
            return
        if self.path == "/session.json" and SESSION != "session.json":  # deck mode: deck.json is the session
            self.path = "/" + SESSION
        super().do_GET()

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", 0))
        if n > 5_000_000:
            self.send_error(413)
            return
        data = json.loads(self.rfile.read(n))
        rid = re.sub(r"[^A-Za-z0-9_-]", "", str(data.get("rater", "")))[:32]
        if not rid:
            self.send_error(400, "rater id required")
            return
        (RATER / "ratings").mkdir(exist_ok=True)
        (RATER / "ratings" / f"rater_{rid}.json").write_text(json.dumps(data, indent=1))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["setup", "serve"])
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--deck", help="serve a built deck directory (deck.json + media/ + strips/) instead of human_rater/")
    a = p.parse_args()
    if a.cmd == "setup":
        setup()
        return
    global RATER, SESSION
    if a.deck:
        RATER, SESSION = Path(a.deck).resolve(), "deck.json"
    if not (RATER / SESSION).exists():
        sys.exit("run `serve_rater.py setup` first")
    print(f"serving {RATER} on http://{a.host}:{a.port}  (tunnel: ssh -N -L {a.port}:localhost:{a.port} <host>)")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
