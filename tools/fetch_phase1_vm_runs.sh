#!/usr/bin/env bash
set -uo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) || exit 1
destination="$repo/runs/20261117-143416"
staging="$repo/runs/.phase1-fetch-20261117-143416"
helper="$repo/tools/merge_phase1_vm_runs.py"
ssh_user=${SSH_USER:-ubuntu}
ssh_options=(-o ConnectTimeout=12)
if [[ -n ${SSH_KEY:-} ]]; then
    ssh_options+=(-i "$SSH_KEY")
fi
printf -v rsync_shell '%q ' ssh "${ssh_options[@]}"

# Quote arguments for the remote POSIX shell, including paths with spaces.
remote_quote() {
    local value=${1//\'/\'\\\'\'}
    printf "'%s'" "$value"
}

snapshot_databases() (
    local target=$1 source=$2 output=$3 selection=$4 stage
    stage=$(mktemp -d "$output/.sqlite-fetch.XXXXXXXX") || return 1
    trap 'rm -rf -- "$stage"' EXIT

    printf 'Snapshotting databases in %s\n' "$source"
    ssh "${ssh_options[@]}" "$target" \
        "python3 -c $remote_helper snapshot $(remote_quote "$source")" < "$selection" |
        tar -xf - -C "$stage" || return 1

    rsync -a --checksum "$stage/" "$output/"
)

fetch_results() (
    local target=$1 source=$2 output=$3 bucket=$4 label=$5
    local receipt_dir="$staging/.inventory/$label/${source#/}"
    local receipt="$receipt_dir/receipt.json" work compare_archive=0
    mkdir -p "$receipt_dir" || return 1
    work=$(mktemp -d "$receipt_dir/.fetch.XXXXXXXX") || return 1
    trap 'rm -rf -- "$work"' EXIT

    if [[ ! -f $receipt ]]; then
        compare_archive=1
    fi
    ssh "${ssh_options[@]}" "$target" \
        "python3 - inventory $(remote_quote "$source") $compare_archive" \
        < "$helper" > "$work/inventory.json" || return 1
    python3 "$helper" select "$destination" "$work/inventory.json" \
        "$receipt" "$work/receipt.json" "$work/rsync-selection" "$work/basis" "$bucket" "$label" \
        > "$work/selection" || return 1

    if [[ -s $work/selection ]]; then
        mkdir -p "$output" || return 1
        if [[ -s $work/rsync-selection ]]; then
            rsync -azr --checksum --progress --partial --from0 \
                --files-from="$work/rsync-selection" --copy-dest="$work/basis" -e "$rsync_shell" \
                --exclude='*.sqlite3' --exclude='*.sqlite' --exclude='*.db' \
                --exclude='*.sqlite3-*' --exclude='*.sqlite-*' --exclude='*.db-*' \
                "$target:$(remote_quote "$source/")" "$output/" || return 1
        fi
        snapshot_databases "$target" "$source" "$output" "$work/selection" || return 1
        python3 "$helper" merge "$output" "$destination" "$work/inventory.json" \
            "$bucket" "$label" < "$work/selection" || return 1
    else
        printf 'No new or changed results in %s\n' "$source"
    fi
    mv "$work/receipt.json" "$receipt"
)

fetch_vm() {
    local label=$1 host=$2 legacy_bucket=$3 target output listing kind path relative bucket notebook
    shift 3
    local found_runs=0 failed=0
    local -a notebook_args=() found_notebooks=()
    for notebook in "$@"; do
        notebook_args+=("$(remote_quote "$notebook")")
    done
    target="$ssh_user@$host"
    output="$staging/$label"
    printf '\n== %s (%s) ==\n' "$label" "$target"

    listing=$(ssh "${ssh_options[@]}" "$target" "bash -s -- $(remote_quote "${REMOTE_SEARCH_ROOT:-}") ${notebook_args[*]}" <<'REMOTE'
set -e
cd "${1:-$HOME}"
shift
notebook_names=(-name "$1")
shift
for notebook in "$@"; do
    notebook_names+=(-o -name "$notebook")
done
find "$PWD" \( -name '.*' -o -name node_modules -o -name __pycache__ \) -prune -o \
    \( -type d \( -path '*/experiment_results/phase1' -o -path '*/experiment_results/phase1-datasets-v4' \) \
       -exec printf 'run\t%s\n' {} \; -prune \) -o \
    \( -type f \( "${notebook_names[@]}" \) -exec printf 'notebook\t%s\n' {} + \)
REMOTE
    ) || return 1

    while IFS=$'\t' read -r kind path; do
        # Preserve the VM path beneath its label so multiple checkouts stay distinct.
        relative=${path#/}
        case $kind in
            run)
                found_runs=1
                printf 'Runs: %s\n' "$path"
                bucket=$legacy_bucket
                if [[ ${path##*/} == phase1-datasets-v4 ]]; then
                    bucket="phase1_datasets_v4_$label"
                fi
                fetch_results "$target" "$path" "$output/$relative" "$bucket" "$label" || failed=1
                ;;
            notebook)
                notebook=${path##*/}
                found_notebooks+=("$notebook")
                mkdir -p "$destination/notebooks" || return 1
                printf 'Notebook: %s\n' "$path"
                rsync -az --progress --checksum -e "$rsync_shell" \
                    "$target:$(remote_quote "$path")" "$destination/notebooks/$notebook" || failed=1
                ;;
        esac
    done <<< "$listing"

    if (( ! found_runs )); then
        printf '%s: no phase1 run directories found\n' "$label" >&2
        failed=1
    fi
    for notebook in "$@"; do
        local found
        for found in "${found_notebooks[@]+"${found_notebooks[@]}"}"; do
            [[ $found != "$notebook" ]] || continue 2
        done
        if [[ $label == *-spec && $notebook == phase1_*_datasets_v4_spec.ipynb ]]; then
            printf '%s: optional notebook absent: %s\n' "$label" "$notebook"
            continue
        fi
        printf '%s: notebook missing: %s\n' "$label" "$notebook" >&2
        failed=1
    done
    return "$failed"
}

if (( $# > 1 )); then
    printf 'Usage: bash %s [vm-label]\n' "$0" >&2
    exit 2
fi

mkdir -p "$staging" || exit 1
exec 9>"$staging/.fetch.lock" || exit 1
python3 "$helper" lock 9 || exit 1
helper_source=$(<"$helper") || exit 1
remote_helper=$(remote_quote "$helper_source")

status=0
matched=0
failed_vms=()
while read -r label host framework suffix legacy_bucket; do
    if [[ -n ${1:-} && $1 != "$label" ]]; then
        continue
    fi
    matched=1
    if [[ -d "$destination/$label" && ${RESUME_PREVIOUS:-0} == 1 ]]; then
        mkdir -p "$staging" || exit 1
        if [[ -e "$staging/$label" ]]; then
            printf 'Both prior download and staging exist for %s. Resolve before retrying.\n' "$label" >&2
            status=1
            failed_vms+=("$label")
            continue
        fi
        mv "$destination/$label" "$staging/$label" || exit 1
    fi
    notebooks=("phase1_${framework}_datasets_v4_${suffix}.ipynb")
    if [[ $label == vllm-3 ]]; then
        notebooks=("phase1_vllm__datasets_v4_3.ipynb")
    fi
    if [[ $suffix == spec ]]; then
        notebooks+=("phase1_experiments_${framework}_v3_spec.ipynb")
    fi
    if ! fetch_vm "$label" "$host" "$legacy_bucket" "${notebooks[@]}"; then
        status=1
        failed_vms+=("$label")
    fi
done <<VMS
vllm-vanilla 89.169.111.108 vllm vanilla phase1_experiments_v2
sglang-vanilla 89.169.122.239 sglang vanilla phase1_experiments_sglang_v2
trtllm-vanilla 89.169.96.49 trtllm vanilla phase1_experiments_trt_v2
sglang-3 89.169.124.127 sglang 3 phase1_experiments_sglang_v3
vllm-3 89.169.97.71 vllm 3 phase1_experiments_vllm_v3
trtllm-3 89.169.122.75 trtllm 3 phase1_experiments_trtllm_v3
vllm-spec 89.169.103.173 vllm spec phase1_experiments_vllm_spec
sglang-spec 89.169.111.169 sglang spec phase1_experiments_sglang_spec
VMS

if (( ! matched )); then
    printf 'Unknown VM label: %s\n' "$1" >&2
    exit 2
fi
if (( status )); then
    printf '\nFailed VMs: %s\n' "${failed_vms[*]}" >&2
else
    printf '\nAll selected VMs fetched successfully.\n'
fi
exit "$status"
