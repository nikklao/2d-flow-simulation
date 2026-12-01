#!/bin/bash
# postpro.<simulation>.sh -- merge results.<simulation>/ into text files with sower (postpro.<simulation>/<field>.xpost),
# then write one Exodus file for ParaView (xp2exo): postpro.<simulation>/<case>.<simulation>.exo. Run from anywhere:
#   bash postpro.pitching.sh
#   QOIS="Mach Pressure" bash postpro.pitching.sh   # only some fields (default: every field the run wrote)
set -euo pipefail
source ~/frg/aero_env.sh                      # sets $SOWER and $XP2EXO
cd "$(dirname "$0")"
SIM=$(basename "$0" .sh); SIM=${SIM#postpro.} # postpro.pitching.sh -> pitching

DATA=../../data/fluidmodel                    # sower products from ../../prepro.sh
MESH=../../sources/mesh.top                   # the original fluid mesh
RESULTS=results.$SIM
POSTPRO=postpro.$SIM
NAME=$(basename "$PWD").$SIM                  # Exodus file name: <case>.<simulation>.exo
if [ -z "${QOIS:-}" ]; then                   # every field file the run wrote: results.<simulation>/<field>1
  shopt -s nullglob                           # (the 1 is the cluster number; prepro.sh makes one cluster)
  QOIS=""; for f in "$RESULTS"/*1; do f=${f##*/}; QOIS+=" ${f%1}"; done
fi
[ -n "${QOIS// /}" ] || { echo "No fields in $RESULTS: run run.$SIM.sh first." >&2; exit 1; }
# sower can only merge results with the split of the mesh they were computed on (they are in its node order).
used=$(cat "$RESULTS/decomposition" 2>/dev/null) || { echo "$RESULTS does not say which split of the mesh it was computed on: run run.$SIM.sh again." >&2; exit 1; }
split=$(cat ../../data/decomposition)
[ "$used" = "$split" ] || { echo "$RESULTS was computed with the mesh split into ${used%% *} subdomains, but it is now split into ${split%% *}: split it as for that run (NPF=${used%% *} bash ../../prepro.sh), or run run.$SIM.sh again." >&2; exit 1; }

mkdir -p "$POSTPRO"
xposts=()
for q in $QOIS; do
  "$SOWER" -fluid -merge -con "$DATA.con" -mesh "$DATA.msh" -result "$RESULTS/$q" -output "$POSTPRO/$q" -name "$q" -quiet
  xposts+=("$POSTPRO/$q.xpost")
done
"$XP2EXO" "$MESH" "$POSTPRO/$NAME.exo" "${xposts[@]}"
echo "wrote $POSTPRO/$NAME.exo ($(echo $QOIS | sed 's/ /, /g'))"
