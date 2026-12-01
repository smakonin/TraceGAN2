#!/usr/bin/env bash
# Reproduce the frozen Table V experiment in a separate output directory.
set -euo pipefail
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
: "${TRACEGAN_SOURCE:?Set TRACEGAN_SOURCE to the extracted TraceGAN source directory}"
: "${ENERTALK_ARCHIVES:?Set ENERTALK_ARCHIVES to the directory containing the three original ENERTALK ZIPs}"
: "${SMARTNIAL_ROOT:?Set SMARTNIAL_ROOT to the directory containing raw/building_03, 04, and 05}"
: "${TABLE_V_OUTPUT:?Set TABLE_V_OUTPUT to a new or empty working directory}"
python_bin=${TABLE_V_PYTHON:-${PYTHON_BIN:-python3.12}}
export TRACEGAN_WAVEFORM_BANK=${TRACEGAN_WAVEFORM_BANK:-"$package/../inputs/banks/revised-7.npz"}
mkdir -p -- "$TABLE_V_OUTPUT"
if [[ -n $(ls -A -- "$TABLE_V_OUTPUT") ]]; then
    printf 'Table V output directory must be empty: %s\n' "$TABLE_V_OUTPUT" >&2
    exit 1
fi
export MPLBACKEND=Agg
export MPLCONFIGDIR="$TABLE_V_OUTPUT/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" -B "$package/prepare_inputs.py"
"$python_bin" -B "$package/study.py" prepare
"$python_bin" -B "$package/study.py" score
"$python_bin" -B "$package/table.py"
"$python_bin" -B "$package/verify_outputs.py"
