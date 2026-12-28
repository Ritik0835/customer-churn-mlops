#!/bin/sh
set -eu
# Run at the repository root with uv 0.13.15 and CPython 3.13.
compile() {
    uv pip compile --python 3.13 --generate-hashes --no-header --no-annotate --quiet "$@"
}
compile requirements.txt -o requirements.lock "$@"
compile requirements-dev.txt -c requirements.lock -o requirements-dev.lock "$@"
compile load_tests/requirements.in -o load_tests/requirements.lock "$@"
