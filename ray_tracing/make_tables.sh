#!/bin/bash
# Trace the excess-loss tables of all scenes (needs Sionna RT; hours on a CPU).
# Scenes whose table exists are skipped. Usage: NP=2 ./make_tables.sh [first] [last]
cd "$(dirname "$0")" && mkdir -p tables
seq ${1:-11000} ${2:-11029} | xargs -P ${NP:-2} -I{} bash -c '[ -f tables/rt_{}.npz ] || python3 rt_table.py {} tables/rt_{}.npz'
