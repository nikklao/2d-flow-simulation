#!/bin/bash
# prepro.sh -- split the fluid mesh into subdomains for AERO-F, one per MPI rank. Run from anywhere:
#   NPF=8 bash prepro.sh             # 8 subdomains, for runs with 8 ranks (NPF=8 bash run.steady.sh)
# Copied into each AERO-F project by processing/aerof.py (FRG layout: one project per mesh, one folder per case):
#
#   sources/mesh.top                 the fluid mesh (input)
#   sources/mesh.top.dec.<NSUB>      METIS decomposition (partnmesh)
#   data/fluidmodel.*                sower products, with one map data/fluidmodel.<n>cpu per rank count in CPUS
#   data/decomposition               this split's fingerprint (subdomains, checksum); each run keeps a copy
#   simulations/<case>/              one folder per case: FluidFile.<simulation>, run.<simulation>.sh, ...
#
#   NPF    MPI ranks the runs will use (default 4)
#   NSUB   number of subdomains (default NPF); at least the largest rank count in CPUS
#   CPUS   rank counts to write maps for (default NPF)
#
# Restart and result files are stored in the split's node order, so a run can only start from, and postpro.sh can only
# merge, files written on the same split. The scripts check this with data/decomposition. The same NSUB always gives
# the same split, so running prepro.sh again with an earlier run's NPF makes its files usable again.
set -euo pipefail
source ~/frg/aero_env.sh                      # sets $PARTNMESH and $SOWER
cd "$(dirname "$0")"
MESH=${MESH:-sources/mesh.top}
NPF=${NPF:-4}
NSUB=${NSUB:-$NPF}
CPUS=${CPUS:-$NPF}
mkdir -p data log
rm -f data/fluidmodel.* data/decomposition "$MESH".dec.*   # no maps left over from another split

if [ "$NSUB" -eq 1 ]; then   # partnmesh needs at least 2 parts; one subdomain holds every element (numbered 1..n)
  n=$(awk '/^Elements/ { volume = ($2 ~ /^FluidMesh/); next } volume && NF' "$MESH" | wc -l)
  { echo "Decomposition for $MESH in 1 parts"; echo 1; echo "$n"; seq 1 "$n"; } > "$MESH.dec.1"
else
  "$PARTNMESH" "$MESH" "$NSUB" |& tee log/partnmesh.out           # writes $MESH.dec.$NSUB
fi
cpuflags=(); for c in $CPUS; do cpuflags+=(-cpu "$c"); done
"$SOWER" -fluid -mesh "$MESH" -dec "$MESH.dec.$NSUB" "${cpuflags[@]}" -output data/fluidmodel -cluster 1 |& tee log/sower.out
echo "$NSUB $(cksum < data/fluidmodel.msh1)" > data/decomposition
