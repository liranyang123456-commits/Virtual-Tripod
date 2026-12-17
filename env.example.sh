# Paths used by the benchmark scripts; copy to env.sh and edit.
export TRACKEVAL=/path/to/TrackEval            # github.com/JonathonLuiten/TrackEval
export VISDRONE_ROOT=/path/to/visdrone-vid     # VisDrone2019-VID / -MOT folders
export UAVDT_ROOT=/path/to/uavdt_mot           # output of src/uavdt_to_mot.py
export UAVDT_OFFICIAL=/path/to/UAV-benchmark-MOTD_v1.0   # official GT + ignore files
export BENCH_CACHE=/path/to/bench_cache        # detections, warps, dose (bench_prep.py)
cd "$(dirname "${BASH_SOURCE[0]}")/src"
