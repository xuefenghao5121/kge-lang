#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -O2 -I"$DIR/../../kge/core" -I"$DIR/.." -I"$DIR" "$DIR/openfold_kge_planner_cli.cpp" -o "$DIR/openfold_kge_planner_cli"
echo "built $DIR/openfold_kge_planner_cli"
