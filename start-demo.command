#!/bin/bash
set -e
cd -- "$(dirname -- "$0")"

demo_url="http://127.0.0.1:5002"
demo_page="$demo_url/"
if [ "${1:-}" = "--meet" ]; then
    demo_page="$demo_url/flags.html?data=backend#meet-control"
fi

if curl --noproxy '*' --fail --silent --max-time 2 "$demo_url/" >/dev/null; then
    if [ "${1:-}" = "--meet" ]; then
        if ! curl --noproxy '*' --fail --silent --max-time 2 "$demo_url/api/v1/demo/meet" | grep -q '"configured":true'; then
            echo "The demo is already running without Meet setup. Stop it with Ctrl+C in its Terminal window, then run this launcher again."
            exit 1
        fi
    fi
    echo "Demo is already running at $demo_url"
    open "$demo_page"
    exit 0
fi

if [ ! -x .venv/bin/python ]; then
    echo "Missing Python environment. Follow Install and run in README.md first."
    exit 1
fi

if [ -z "${NYLAS_API_KEY:-}" ] && [ -r instance/nylas-credentials ]; then
    {
        IFS= read -r NYLAS_API_KEY
        IFS= read -r saved_nylas_region
    } < instance/nylas-credentials
    export NYLAS_API_KEY
    export NYLAS_API_REGION="${NYLAS_API_REGION:-$saved_nylas_region}"
fi

if [ "${1:-}" = "--meet" ] && [ -z "${NYLAS_API_KEY:-}" ]; then
    read -r -s -p 'Nylas API key (hidden): ' NYLAS_API_KEY
    echo
    if [[ ! $NYLAS_API_KEY =~ ^[[:graph:]]+$ || ${#NYLAS_API_KEY} -gt 256 ]]; then
        echo "Enter the API key from your Nylas application."
        exit 1
    fi
    read -r -p 'Nylas application region (us or eu) [us]: ' NYLAS_API_REGION
    NYLAS_API_REGION="${NYLAS_API_REGION:-us}"
    if [[ $NYLAS_API_REGION != us && $NYLAS_API_REGION != eu ]]; then
        echo "Enter us or eu to match your Nylas application."
        exit 1
    fi
    export NYLAS_API_KEY NYLAS_API_REGION
fi

echo "Starting demo at $demo_url — press Ctrl+C to stop."
.venv/bin/python -m backend.app &
demo_pid=$!
trap 'kill "$demo_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ((attempt=0; attempt<60; attempt++)); do
    if ! kill -0 "$demo_pid" 2>/dev/null; then
        wait "$demo_pid"
        exit 1
    fi
    if curl --noproxy '*' --fail --silent --max-time 1 "$demo_url/" >/dev/null; then
        open "$demo_page" || true
        wait "$demo_pid"
        exit $?
    fi
    sleep 1
done

echo "Demo did not become ready. Check the server output above."
exit 1
