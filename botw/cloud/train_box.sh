#!/usr/bin/env bash
# On the box, from the checkout:
#   botw/cloud/train_box.sh start --root DIR --copies N --starts NAME --hours H [trainer options]
#   botw/cloud/train_box.sh stop [--run-dir runs/train]
# Set BOTW_PYTHON to use a particular interpreter. The watchdog owns the lock,
# the trainer writes checkpoints, and trainer.pid identifies the process to kill-test.
set -euo pipefail
cd "$(dirname "$0")/../.."
command=${1:-}
shift || true
args=("$@")
run=runs/train
while (($#)); do
    case $1 in
        --run-dir) run=${2:?missing run directory}; shift ;;
        --run-dir=*) run=${1#*=} ;;
    esac
    shift
done
[[ -n $run ]] || exit 2

case $command in
    start)
        # Refuse an oversized run in the foreground, before spawning the
        # watchdog. The trainer checks again on each actual launch.
        "${BOTW_PYTHON:-python3}" -m botw.skills.train --check-limits "${args[@]}"
        mkdir -p -- "$run"
        exec 9>"$run/watchdog.lock"
        flock -n 9 || { echo "Already running in $run" >&2; exit 1; }
        rm -f -- "$run/stop" "$run/trainer.pid"
        nohup setsid bash botw/cloud/train_box.sh watch "${args[@]}" \
            </dev/null >>"$run/trainer.log" 2>&1 &
        echo "Watch $run/trainer.log and $run/train.jsonl"
        ;;
    stop)
        [[ -f $run/watchdog.lock ]] || exit 0
        exec 9>"$run/watchdog.lock"
        flock -n 9 && exit 0
        touch "$run/stop"
        # A start may still be between writing the pid and exec'ing Python.
        while ! flock -w 0.1 9; do
            if [[ -s $run/trainer.pid ]] && read -r pid < "$run/trainer.pid" &&
               [[ $pid =~ ^[0-9]+$ ]] && grep -zq '^BOTW_TRAIN_GROUP=' "/proc/$pid/environ" 2>/dev/null; then
                kill -TERM "$pid" 2>/dev/null || true
                flock 9  # wait for the final checkpoint and game shutdown
                break
            fi
        done
        ;;
    watch)
        # Only invoked by start, with the lock inherited across setsid.
        flock -n 9
        trap 'rm -f -- "$run/trainer.pid"' EXIT
        resume=()
        while [[ ! -f $run/stop ]]; do
            tag="$$-$RANDOM-$RANDOM"
            BOTW_TRAIN_GROUP=$tag "${BOTW_PYTHON:-python3}" -u -m botw.skills.train \
                "${args[@]}" "${resume[@]}" 9>&- &
            pid=$!
            echo "$pid" > "$run/trainer.pid"
            if [[ -f $run/stop ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
            status=0
            wait "$pid" || status=$?
            rm -f -- "$run/trainer.pid"
            echo "trainer $pid exited with status $status"
            # Game and Weston have their own sessions. After SIGKILL only reap
            # processes that inherited this attempt's unique environment tag.
            while read -r file; do
                child=${file#/proc/}
                kill -KILL "${child%/environ}" 2>/dev/null || true
            done < <(grep -lzFx "BOTW_TRAIN_GROUP=$tag" /proc/[0-9]*/environ 2>/dev/null || true)
            case $status in
                0|2|126|127) exit "$status" ;;  # completed, usage/stub, or no interpreter
            esac
            [[ ! -f $run/stop ]] || break
            echo "Restarting with --resume in 5 seconds"
            resume=(--resume)
            sleep 5
        done
        ;;
    *) echo "Usage: $0 start TRAINER_ARGS | stop [--run-dir DIR]" >&2; exit 2 ;;
esac
