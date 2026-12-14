#!/usr/bin/env bash
# Copy the football finals into the website, re-encoded for the web (H.264, 1280 wide, no audio).
# Usage: tools/add_football_clips.sh <dir with {uw,tex,psu,cal}_hl1_720p.mp4> [reel.mp4]
# On the cluster the finals are in morph_runs/football/renders/best/ and the reel cut in morph_runs/football/.
set -euo pipefail
src="$1"; reel="${2:-}"
out="$(cd "$(dirname "$0")/.." && pwd)/media/video/football"
mkdir -p "$out"
enc() { ffmpeg -nostdin -loglevel error -y -i "$1" -an -vf "scale='min(1280,iw)':-2:flags=lanczos,format=yuv420p" \
        -c:v libx264 -preset slow -crf 23 -movflags +faststart "$2"; echo "wrote $2"; }
for s in uw tex psu cal; do
  f="$src/${s}_hl1_720p.mp4"; [ -f "$f" ] || f="$src/${s}_hl1_480p.mp4"
  if [ -f "$f" ]; then enc "$f" "$out/${s}_hl1_720p.mp4"; else echo "missing: $src/${s}_hl1_720p.mp4" >&2; fi
done
[ -n "$reel" ] && enc "$reel" "$out/football_reel.mp4"
