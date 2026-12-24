#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -O2 -I"$DIR/../../kge/core" -I"$DIR" "$DIR/ai4s_pair_plan_cli.cpp" -o "$DIR/ai4s_pair_plan_cli"
echo "built $DIR/ai4s_pair_plan_cli"
