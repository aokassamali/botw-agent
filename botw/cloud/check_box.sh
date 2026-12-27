#!/usr/bin/env bash
# Run as root on a fresh Ubuntu container, before uploading the game.
set -u

failed=0
weston_pid=
runtime=

ok() { printf 'ok   %s\n' "$*"; }
fail() { printf 'FAIL %s\n' "$*"; failed=1; }

show_modeset() {
    local file=/sys/module/nvidia_drm/parameters/modeset value
    if [[ -r $file ]] && value=$(timeout -k 2 2 cat "$file" 2>/dev/null); then
        printf 'nvidia-drm modeset=%s\n' "$value"
        if [[ $value == N && $1 == hint ]]; then
            echo "The host has nvidia-drm modeset off. Vulkan cannot present through Wayland. Pick another box."
        fi
    fi
}

finish() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n $weston_pid ]]; then
        # GNU timeout forwards TERM to Weston and owns its process group.
        kill -TERM "$weston_pid" 2>/dev/null
        for ((i=0; i<40; i++)); do
            kill -0 "$weston_pid" 2>/dev/null || break
            sleep 0.1
        done
        if kill -0 -- "-$weston_pid" 2>/dev/null; then
            kill -KILL -- "-$weston_pid" 2>/dev/null
            fail "Weston did not stop cleanly"
        else
            ok "Weston stopped"
        fi
        # Only reap a finished watchdog. A stuck driver cannot hold up the check.
        if ! kill -0 "$weston_pid" 2>/dev/null; then
            wait "$weston_pid" 2>/dev/null
        fi
    fi
    if [[ -n $runtime ]]; then
        rm -rf -- "$runtime"
    fi
    if ((failed || status)); then
        echo "BOX CHECK FAIL"
        exit 1
    fi
    echo "BOX CHECK PASS"
    exit 0
}
trap finish EXIT
trap 'fail "interrupted"; exit 1' INT TERM

if ((EUID != 0)); then
    fail "run as root to install missing packages"
    exit 1
fi
runtime=$(mktemp -d) || { fail "cannot create runtime directory"; exit 1; }
export XDG_RUNTIME_DIR="$runtime"
unset DISPLAY WAYLAND_DISPLAY

if timeout -k 2 10 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader >"$runtime/cards" 2>&1 &&
   grep -Eq ',[[:space:]]*[0-9]+\.' "$runtime/cards"; then
    ok "NVIDIA card and driver"
    cat "$runtime/cards"
else
    fail "nvidia-smi failed, timed out or returned no cards"
    tail -n 5 "$runtime/cards"
fi
show_modeset info

missing=()
for package in vulkan-tools weston rsync python3; do
    if [[ $(dpkg-query -W -f='${Status}' "$package" 2>/dev/null) != "install ok installed" ]]; then
        missing+=("$package")
    fi
done
export DEBIAN_FRONTEND=noninteractive
if ((${#missing[@]} == 0)); then
    ok "required packages installed"
else
    echo "installing ${missing[*]} (can take several minutes)"
    if timeout -k 2 180 apt-get update >"$runtime/apt.log" 2>&1 &&
       timeout -k 2 600 apt-get install -y "${missing[@]}" >>"$runtime/apt.log" 2>&1; then
        ok "installed ${missing[*]}"
    else
        fail "apt failed or timed out installing ${missing[*]}"
        tail -n 5 "$runtime/apt.log"
    fi
fi

export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
if [[ ! -f $VK_DRIVER_FILES ]]; then
    fail "missing $VK_DRIVER_FILES"
elif ! timeout -k 2 12 vulkaninfo --summary >"$runtime/vulkan.log" 2>&1; then
    fail "vulkaninfo failed or timed out"
    tail -n 5 "$runtime/vulkan.log"
elif grep -Eiq 'deviceName[[:space:]]*=[[:space:]]*NVIDIA' "$runtime/vulkan.log"; then
    ok "Vulkan lists an NVIDIA device"
else
    fail "no NVIDIA device in the Vulkan summary"
    grep -i deviceName "$runtime/vulkan.log"
fi

export WAYLAND_DISPLAY=wl-check
export SDL_VIDEO_DRIVER=wayland
log="$runtime/weston.log"
# Keep the watchdog running through the draw test. Never wait on the driver directly.
timeout -k 2 90 weston --backend=headless --renderer=gl --socket="$WAYLAND_DISPLAY" \
    --width=1280 --height=720 --idle-time=0 >"$log" 2>&1 &
weston_pid=$!
for ((i=0; i<200; i++)); do
    [[ -S $runtime/$WAYLAND_DISPLAY ]] && break
    kill -0 "$weston_pid" 2>/dev/null || break
    sleep 0.1
done
if [[ ! -S $runtime/$WAYLAND_DISPLAY ]] || ! kill -0 "$weston_pid" 2>/dev/null; then
    fail "Weston exited or did not provide a socket within 20 seconds"
    tail -n 8 "$log"
    fail "cannot draw without Weston"
    exit 1
fi
if grep -Eiq 'llvmpipe|softpipe' "$log"; then
    fail "Weston selected a software renderer"
    fail "cannot verify hardware drawing"
    exit 1
fi
ok "headless Weston with GL"

draw_failed() {
    fail "$1"
    tail -n 5 "$runtime/cube.log"
    show_modeset hint
}

if command -v vkcube-wayland >/dev/null 2>&1; then
    cube=(vkcube-wayland --c 300)
else
    cube=(vkcube --wsi wayland --c 300)
fi
if timeout -k 2 60 "${cube[@]}" >"$runtime/cube.log" 2>&1; then
    if grep -Eiq 'llvmpipe|softpipe' "$log" "$runtime/cube.log"; then
        draw_failed "software rendering during the draw test"
    else
        ok "${cube[0]} drew 300 frames through Wayland"
    fi
else
    draw_failed "${cube[0]} failed or timed out (status $?)"
fi
