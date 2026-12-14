#!/usr/bin/env python3
"""Check that every local video reference resolves inside the site."""
import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class VideoSources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_video = False
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        if tag == "video":
            self.in_video = True
        if self.in_video and tag in ("video", "source"):
            src = dict(attrs).get("src")
            if src:
                self.paths.add(src)

    def handle_endtag(self, tag):
        if tag == "video":
            self.in_video = False


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("index", type=Path)
args = parser.parse_args()
site = args.index.resolve().parent
sources = VideoSources()
sources.feed(args.index.read_text(encoding="utf-8"))
local = []
bad = []
for src in sorted(sources.paths):
    url = urlsplit(src)
    if url.scheme or url.netloc:
        continue
    local.append(src)
    path = (site / unquote(url.path)).resolve()
    if not path.is_relative_to(site) or not path.is_file() or path.stat().st_size == 0:
        bad.append(src)
for src in bad:
    print("Missing or invalid:", src)
print(f"{len(local) - len(bad)}/{len(local)} local video assets present")
raise SystemExit(bool(bad) or not local)
