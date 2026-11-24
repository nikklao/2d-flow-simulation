# aero_env.sh -- environment for the AERO-F tools in the aero-f container (installed there as ~/frg/aero_env.sh).
# Start every run or post-processing script with:
#   source ~/frg/aero_env.sh
# and call the programs through these variables ($AEROF, $SOWER, ...). The same names are used by the Farhat Research
# Group's own workstation builds, so such scripts also run unchanged outside the container.

: "${FRG_HOME:=$HOME/frg}"; export FRG_HOME
case ":$PATH:" in *":$FRG_HOME/bin:"*) ;; *) export PATH="$FRG_HOME/bin:$PATH" ;; esac

export AEROF="$FRG_HOME/bin/aerof.opt"         # flow solver:  mpirun -np 4 "$AEROF" FluidFile
export SOWER="$FRG_HOME/bin/sower"             # splits a mesh into subdomains; merges results for post-processing
export PARTNMESH="$FRG_HOME/bin/partnmesh"     # METIS decomposition of a .top mesh (before sower)
export METIS="$FRG_HOME/bin/partdmesh"
export XP2EXO="$FRG_HOME/bin/xp2exo"           # merged results -> Exodus file for ParaView
export GMSH2TOP="$FRG_HOME/bin/gmsh2top"       # Gmsh .msh -> .top
export CD2TET="$FRG_HOME/bin/cd2tet"           # wall distance (needed by RANS turbulence models)

# One MPI rank per core; keep any threaded library single-threaded so ranks do not compete for cores.
export OMP_NUM_THREADS=1
