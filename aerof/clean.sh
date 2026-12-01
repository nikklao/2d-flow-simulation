#!/bin/bash
# clean.<simulation>.sh -- remove data produced by run.<simulation>.sh and postpro.<simulation>.sh (keeps the decks and
# scripts), e.g.  bash clean.steady.sh
cd "$(dirname "$0")"
SIM=$(basename "$0" .sh); SIM=${SIM#clean.} # e.g. clean.steady.sh => steady
rm -fv "log.$SIM.out"
rm -rfv "results.$SIM" "references.$SIM" "postpro.$SIM"
