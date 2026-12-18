# Paths used by the benchmark scripts; copy to env.sh, edit, and run:
#   source ./env.sh
# Run commands from the repository root (e.g. `python src/bench_eval.py`).
_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TRACKEVAL="${TRACKEVAL:-${_REPO_ROOT}/TrackEval}"           # github.com/JonathonLuiten/TrackEval
export VISDRONE_ROOT=/path/to/visdrone-vid                         # VisDrone2019-VID / -MOT folders
export UAVDT_ROOT=/path/to/uavdt_mot                               # output of src/uavdt_to_mot.py
export UAVDT_OFFICIAL=/path/to/UAV-benchmark-MOTD_v1.0             # official GT + ignore files
export MIDAIR_ROOT=/path/to/midair                                 # Mid-Air 6-DOF dataset (optional, Exps A/C/D/E)
export TRACKTRACK_ROOT="${TRACKTRACK_ROOT:-${_REPO_ROOT}/TrackTrack}" # official CVPR'25 TrackTrack repo (optional)
export BENCH_CACHE="${BENCH_CACHE:-${_REPO_ROOT}/bench_cache}"     # detections, warps, dose (src/bench_prep.py)
export BENCH_RUNS="${BENCH_RUNS:-${_REPO_ROOT}/runs}"              # tracker outputs & summaries
