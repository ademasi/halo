#!/usr/bin/env bash
# Contract tests with real clients against `halod --fake` on a random local
# port: the official anthropic and openai Python SDKs, and flm-transcribe.
#
#   tests/contract/run.sh [anthropic|openai|flm]...    (default: all three)
#
# Needs cargo and uv. The flm suite also needs ffmpeg and a flm-transcribe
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
printf '{"token": "%s", "default_system_prompt": ""}\n' "$token" > "$work/halod.json"
"$halod" --fake --config "$work/halod.json" --listen 127.0.0.1:0 > "$work/halod.log" 2>&1 &
pid=$!
url=""
for _ in $(seq 100); do
    url=$(grep -o 'listening on http://[0-9.:]*' "$work/halod.log" | head -1 | cut -d' ' -f3)
    [[ -n $url ]] && break
    sleep 0.1
done
if [[ -z $url ]]; then
    cat "$work/halod.log" >&2
    echo "✗ halod did not start" >&2
    exit 1
fi
export HALO_URL=$url HALO_TOKEN=$token PYTHONDONTWRITEBYTECODE=1
echo "● halod --fake → $url"

suites=("$@")
[[ ${#suites[@]} -eq 0 ]] && suites=(anthropic openai flm)
failed=()
for suite in "${suites[@]}"; do
    echo "▶ $suite"
    case $suite in
        anthropic) (cd "$here" && uv run --no-project --quiet --with anthropic python anthropic_sdk.py) ;;
        openai) (cd "$here" && uv run --no-project --quiet --with openai python openai_sdk.py) ;;
        flm) "$here/flm_transcribe.sh" ;;
        *) echo "unknown suite $suite (anthropic, openai, flm)" >&2; false ;;
    esac || failed+=("$suite")
done

if [[ ${#failed[@]} -gt 0 ]]; then
    echo "✗ failed: ${failed[*]} (halod log below)" >&2
    tail -n 30 "$work/halod.log" >&2
    exit 1
fi
echo "✓ all contract suites passed: ${suites[*]}"
