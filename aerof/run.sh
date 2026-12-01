#!/bin/bash
# run.<simulation>.sh -- run AERO-F on FluidFile.<simulation> in this case's folder, e.g.  bash run.steady.sh
#   NPF=8 bash ../../prepro.sh && NPF=8 bash run.pitching.sh      # 8 MPI ranks (default 4), one subdomain each
# processing/aerof.py copies this script as run.steady.sh, run.unsteady.sh and run.pitching.sh; each one finds its deck
# from its own name. Outputs (FRG layout): log.<simulation>.out, results.<simulation>/ (fields and forces) and
# references.<simulation>/ (restart files); postpro.<simulation>.sh then fills postpro.<simulation>/.
set -euo pipefail                             # pipefail: a failed solver run fails the script, despite the tee
source ~/frg/aero_env.sh                      # sets $AEROF
cd "$(dirname "$0")"
SIM=$(basename "$0" .sh); SIM=${SIM#run.}     # run.pitching.sh -> pitching
NPF=${NPF:-4}                                 # MPI ranks: at most the number of CPUs
DATA=../../data                               # the split mesh, from ../../prepro.sh
cpus=$(getconf _NPROCESSORS_ONLN)
[ "$NPF" -le "$cpus" ] || { echo "NPF=$NPF is more than the $cpus CPUs here: use fewer MPI ranks." >&2; exit 1; }
[ -f "$DATA/fluidmodel.${NPF}cpu" ] || { echo "The mesh is not split for $NPF ranks: run NPF=$NPF bash ../../prepro.sh first." >&2; exit 1; }
split=$(cat "$DATA/decomposition")            # "<subdomains> <checksum>" of the current split
# A deck that starts from another run's solution names it under Input, e.g. Solution = "references.steady/Solution".
# That solution must exist and come from a run on the current split (its files are in the split's node order).
for start in $(grep -v '^ *//' "FluidFile.$SIM" | grep -oE 'references\.[A-Za-z0-9_-]+/Solution' | sort -u); do
  from=${start#references.}; from=${from%%/*}
  [ -f "${start}1" ] || { echo "FluidFile.$SIM starts from $start, which does not exist: run run.$from.sh first." >&2; exit 1; }
  used=$(cat "references.$from/decomposition" 2>/dev/null) || { echo "$start does not say which split of the mesh it was computed on: run run.$from.sh again." >&2; exit 1; }
  [ "$used" = "$split" ] || { echo "$start was computed with the mesh split into ${used%% *} subdomains, but it is now split into ${split%% *}: run run.$from.sh again, or split the mesh as for that run (NPF=${used%% *} bash ../../prepro.sh)." >&2; exit 1; }
done
mkdir -p "results.$SIM" "references.$SIM" "postpro.$SIM"
cp "$DATA/decomposition" "results.$SIM/"; cp "$DATA/decomposition" "references.$SIM/"   # the split this run used
# Open MPI allows one rank per physical core unless told otherwise; where the CPU count includes hyperthreads,
# let the extra ranks run on them rather than refuse to start.
export OMPI_MCA_rmaps_base_oversubscribe=${OMPI_MCA_rmaps_base_oversubscribe:-1}
mpirun -np "$NPF" "$AEROF" "FluidFile.$SIM" |& tee "log.$SIM.out"
