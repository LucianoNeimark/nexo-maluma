#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec ./Nexo-Lab.command demo --rtt-ms 120 --max-layers 8 --no-compare --benchmark
