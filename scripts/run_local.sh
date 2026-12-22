#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then
    exec .venv/bin/python -m flask --app frontend.app run --host 127.0.0.1 "$@"
fi
if [ -d build/deps/root/usr/lib/python3/dist-packages ]; then
    export PYTHONPATH="$PWD/build/deps/root/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
fi
exec python3 -m flask --app frontend.app run --host 127.0.0.1 "$@"
