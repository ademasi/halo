#!/usr/bin/env bash
# flm-transcribe itself against halod --fake (HALO_URL, HALO_TOKEN): a short
# Opus .ogg (48 kHz stereo) must be refused with 415, re-sent as 16 kHz FLAC,
# transcribed through the streaming path, and the minutes written by the
# fake chat model. Everything happens in a temp dir.
#
# Runs only when FLM_TRANSCRIBE_DIR points at a checkout of flm-transcribe
# and ffmpeg is installed; skipped otherwise.
set -euo pipefail
flm=${FLM_TRANSCRIBE_DIR:-}
if [[ -z $flm || ! -d $flm ]] || ! command -v ffmpeg >/dev/null; then
    echo "flm-transcribe: skipped (set FLM_TRANSCRIBE_DIR to a flm-transcribe checkout; needs ffmpeg)"
    exit 0
fi
work=$(mktemp -d -t halo-flm.XXXXXX)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/config/halo" "$work/in" "$work/out"
printf '{"server": "%s", "token": "%s"}\n' "$HALO_URL" "$HALO_TOKEN" > "$work/config/halo/config.json"
chmod 600 "$work/config/halo/config.json"

# 25 s: speech-like tone bursts, 4 s of silence, more tone.
ffmpeg -v error -f lavfi -i "sine=frequency=440:duration=25" -f lavfi -i "sine=frequency=660:duration=25" \
    -filter_complex "[0][1]amerge=inputs=2,volume='if(between(t,12,16),0,1)':eval=frame" \
    -ar 48000 -ac 2 -c:a libopus -b:a 32k "$work/in/meeting.ogg"

# FLM_URL points at halod too, so nothing can reach a real FLM server.
XDG_CONFIG_HOME="$work/config" FLM_URL="$HALO_URL" \
    uv run --project "$flm" --quiet flm-transcribe -v --no-registry \
    --asr-server halo --minutes --minutes-server halo \
    -o "$work/out" "$work/in/meeting.ogg" 2>&1 | tee "$work/flm.log"

fail() { echo "  ✗ $1" >&2; exit 1; }
json="$work/out/meeting_transcription.json"
[[ -s $json ]] || fail "no $json"
grep -q "sending 16 kHz flac" "$work/flm.log" || fail "the 415 → FLAC retry did not happen"
uv run --no-project --quiet python - "$json" <<'PY' || fail "transcription content"
import json, sys
data = json.load(open(sys.argv[1]))
texts = [s["text"] for s in data["segments"]]
assert texts == ["fake segment 0", "fake segment 1", "fake segment 2"], texts
assert data["segments"][-1]["end"] > 24.5, data["segments"][-1]
PY
echo "  ✓ transcription: 3 segments via 415 → FLAC"
[[ -s "$work/out/meeting_transcription.txt" ]] || fail "no transcription .txt"
echo "  ✓ transcription .txt written"
[[ -s "$work/out/meeting_minutes.md" ]] || fail "no minutes"
echo "  ✓ minutes written by the fake chat model"
echo "flm-transcribe: ok"
