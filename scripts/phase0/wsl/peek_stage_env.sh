#!/bin/bash
P=$(ls -d /work/cache/simulate/production/*/ | head -1)
echo "P=$P"; ls "$P"; ls "$P/scripts/cli"; sed -n 1,60p "$P/scripts/cli/docker_stage_env.sh"
