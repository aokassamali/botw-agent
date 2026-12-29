#!/usr/bin/env bash
# On the PC: sync.sh push [HOST]    or    sync.sh pull [HOST] [RUN_NAME]
# HOST defaults to BOTW_BOX, SSH config to the usual ssh default.
# Remote checkout is ~/botw-agent. Both ends use runs/RUN_NAME.
set -euo pipefail
cd "$(dirname "$0")/../.."
host=${2:-${BOTW_BOX:-}}
run=${3:-train}
[[ $host =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || {
    echo "Supply an SSH host argument or set BOTW_BOX" >&2; exit 2; }
[[ $run =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || { echo "Invalid run name" >&2; exit 2; }
ssh_command=ssh
if [[ -n ${BOTW_SSH_CONFIG:-} ]]; then
    # rsync's -e accepts doubled single quotes inside a single-quoted argument.
    config=${BOTW_SSH_CONFIG//\'/\'\'}
    ssh_command="ssh -F '$config'"
fi
transfer=(rsync -t --no-links -e "$ssh_command")
case ${1:-} in
    push)
        # Only tracked source plus explicit, possibly still untracked trainer files.
        # Never walk the checkout with a denylist or forward SSH credentials.
        {
            git ls-files -z -- 'botw/*.py' 'botw/cloud/*.sh' pyproject.toml
            printf '%s\0' botw/limits.py botw/skills/{model,learn,reward,tasks,spaces,train}.py \
                            botw/cloud/{sync,train_box}.sh
        } | sort -zu | "${transfer[@]}" --checksum --perms --from0 --files-from=- ./ "$host:botw-agent/"
        ;;
    pull)
        mkdir -p -- "runs/$run"
        "${transfer[@]}" -r --include=/train.jsonl --include=/trainer.log \
            --include=/checkpoints/ --include='/checkpoints/step-[0-9]*.pt' --exclude='*' \
            "$host:botw-agent/runs/$run/" "runs/$run/"
        ;;
    *) echo "Usage: $0 push [HOST] | pull [HOST] [RUN_NAME]" >&2; exit 2 ;;
esac
