research_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TWIN_BASE="$research_dir/inputs/base"
export TWIN_PRIOR="$research_dir/inputs/prior"
export TWIN_CAL="$research_dir/inputs/simulation_calibration.csv"
export TWIN_MENU_PROJECT="$research_dir/inputs/menu"
export ACN_SESSIONS="$TWIN_BASE/cache/sessions"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
