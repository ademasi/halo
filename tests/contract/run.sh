#!/usr/bin/env bash
# Contract tests with real clients against `halod --fake` on a random local
# port: the official anthropic, openai and wyoming Python libraries, and
# flm-transcribe.
#
#   tests/contract/run.sh [anthropic|openai|wyoming|flm]...    (default: all four)
#
# Needs cargo and uv. WYOMING_VERSION pins the wyoming library (e.g. the one
# Home Assistant pins). The flm suite also needs ffmpeg and a flm-transcribe
# checkout in FLM_TRANSCRIBE_DIR, and is skipped without them.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d -t halo-contract.XXXXXX)
pid=""
cleanup() {
    [[ -n $pid ]] && kill "$pid" 2>/dev/null && wait "$pid" 2>/dev/null
    rm -rf "$work"
}
trap cleanup EXIT

cargo build --quiet -p halod --manifest-path "$root/Cargo.toml" || exit 1
halod="${CARGO_TARGET_DIR:-$root/target}/debug/halod"
token="contract-$(od -An -N8 -tx8 /dev/urandom | tr -d ' ')"
# No default system prompt: the SDK checks count the request's own tokens.
printf '{"token": "%s", "default_system_prompt": "", "wyoming": {"listen": "127.0.0.1:0"}}\n' "$token" > "$work/halod.json"
"$halod" --fake --config "$work/halod.json" --listen 127.0.0.1:0 > "$work/halod.log" 2>&1 &
pid=$!
url="" wyoming=""
for _ in $(seq 100); do
    url=$(grep -o 'listening on http://[0-9.:]*' "$work/halod.log" | head -1 | cut -d' ' -f3)
    wyoming=$(grep -o 'wyoming: listening on tcp://[0-9.:]*' "$work/halod.log" | head -1 | cut -d/ -f3)
    [[ -n $url && -n $wyoming ]] && break
    sleep 0.1
done
if [[ -z $url || -z $wyoming ]]; then
    cat "$work/halod.log" >&2
    echo "✗ halod did not start" >&2
    exit 1
fi
export HALO_URL=$url HALO_TOKEN=$token HALO_WYOMING=$wyoming PYTHONDONTWRITEBYTECODE=1
echo "● halod --fake → $url, wyoming tcp://$wyoming"

suites=("$@")
[[ ${#suites[@]} -eq 0 ]] && suites=(anthropic openai wyoming flm)
failed=()
for suite in "${suites[@]}"; do
    echo "▶ $suite"
    case $suite in
        anthropic) (cd "$here" && uv run --no-project --quiet --with anthropic python anthropic_sdk.py) ;;
        openai) (cd "$here" && uv run --no-project --quiet --with openai python openai_sdk.py) ;;
        wyoming) (cd "$here" && uv run --no-project --quiet --with "wyoming${WYOMING_VERSION:+==$WYOMING_VERSION}" \
            python wyoming_client.py) ;;
        flm) "$here/flm_transcribe.sh" ;;
        *) echo "unknown suite $suite (anthropic, openai, wyoming, flm)" >&2; false ;;
    esac || failed+=("$suite")
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "✗ failed: ${failed[*]} (halod log below)" >&2
    tail -n 30 "$work/halod.log" >&2
    exit 1
fi
echo "✓ all contract suites passed: ${suites[*]}"
