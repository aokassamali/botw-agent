#!/usr/bin/env bash
# Build Savage Wind on the Ubuntu 24.04 box using the matching release and dump.
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: build_port.sh [--root DIR] [--port-dir DIR] [--tag TAG]
                     [--skip-packages] [--skip-gamecode | --force-gamecode]
                     [--patches DIR]

  --root DIR         Game root (default /root/sw)
  --port-dir DIR     Disposable source checkout (default /root/port)
  --tag TAG          Must match the release data (default v0.7.2-beta.1)
  --skip-packages    Use the installed packages and LLVM tools
  --skip-gamecode    Skip generation and compilation of swgame.so
                     Use the cached library or fall back to the release library
  --force-gamecode   Regenerate and rebuild swgame.so even if cached
  --patches DIR      Apply *.patch in filename order after resetting the checkout
  -h, --help         Show this help'
}

step=arguments
staging=
begin_step() {
    step=$1
    printf '\n[%(%H:%M:%S)T] %s\n' -1 "$step"
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

finish() {
    local status=$?
    if ((status != 0)); then printf 'BUILD FAILED: %s\n' "$step" >&2; fi
    if [[ -n $staging ]]; then rm -rf -- "$staging"; fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

root=/root/sw
port_dir=/root/port
tag=v0.7.2-beta.1
patches=
skip_packages=0
skip_gamecode=0
force_gamecode=0
while (($#)); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --root|--port-dir|--tag|--patches)
            [[ -n ${2-} && ${2-} != --* ]] || fail "$1 requires a value"
            case $1 in
                --root) root=$2 ;;
                --port-dir) port_dir=$2 ;;
                --tag) tag=$2 ;;
                --patches) patches=$2 ;;
            esac
            shift ;;
        --skip-packages) skip_packages=1 ;;
        --skip-gamecode) skip_gamecode=1 ;;
        --force-gamecode) force_gamecode=1 ;;
        *) fail "Unknown option: $1 (see --help)" ;;
    esac
    shift
done
if ((skip_gamecode && force_gamecode)); then
    fail "Choose only one of --skip-gamecode and --force-gamecode"
fi

begin_step "Check inputs"
root=$(realpath -m -- "$root")
port_dir=$(realpath -m -- "$port_dir")
for dir in "$root/squashfs-root" "$root/data/extracted"; do
    [[ -d $dir ]] || fail "Missing directory: $dir"
done
if [[ $root/ == "$port_dir/"* || $port_dir/ == "$root/ours/"* ]]; then
    fail "The port checkout must not contain the game root or be inside ours"
fi
if [[ -n $patches ]]; then
    [[ -d $patches ]] || fail "Missing patches directory: $patches"
    patches=$(realpath -- "$patches")
fi

export DEBIAN_FRONTEND=noninteractive GIT_TERMINAL_PROMPT=0 PIP_NO_INPUT=1
if ((!skip_packages)); then
    begin_step "Install build packages"
    ((EUID == 0)) || fail "Run as root to install packages or use --skip-packages"
    apt-get update
    apt-get install -y \
        git make cmake ninja-build pkg-config nasm python3 python3-venv curl \
        ca-certificates xz-utils file g++ gpg-agent patchelf \
        libx11-dev libxext-dev libxrandr-dev libxcursor-dev libxi-dev libxss-dev \
        libxfixes-dev libxtst-dev libxkbcommon-dev libwayland-dev wayland-protocols \
        libdecor-0-dev libegl-dev libgl-dev libdrm-dev libgbm-dev libpulse-dev \
        libasound2-dev libpipewire-0.3-dev libdbus-1-dev libudev-dev libibus-1.0-dev \
        libvulkan-dev

    begin_step "Install LLVM 21"
    curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        -o /etc/apt/trusted.gpg.d/apt.llvm.org.asc
    echo 'deb http://apt.llvm.org/noble/ llvm-toolchain-noble-21 main' \
        > /etc/apt/sources.list.d/llvm.list
    apt-get update
    apt-get install -y clang-21 lld-21 llvm-21 libclang-rt-21-dev
    for tool in clang clang++ ld.lld llvm-ar llvm-nm llvm-ranlib llvm-strip llvm-profdata; do
        ln -sfn "/usr/bin/$tool-21" "/usr/local/bin/$tool"
    done
fi

begin_step "Check out $tag"
if [[ ! -d $port_dir/.git ]]; then
    git clone --branch "$tag" --depth 1 https://github.com/Revivedx/SavageWindRecomp.git "$port_dir"
fi
cd -- "$port_dir"
if ! git show-ref --verify --quiet "refs/tags/$tag"; then
    git fetch --depth 1 origin "refs/tags/$tag:refs/tags/$tag"
fi
# Check the tag belongs to a port checkout before discarding local changes.
git cat-file -e "refs/tags/$tag:tools/linux/build_deps.sh"
git checkout -f "refs/tags/$tag"
# Keep patch inputs even when switching back to an unpatched build.
git clean -fd -e /build -e /tools/venv -e /generated -e /extracted -e '*.patch'

shopt -s nullglob
if [[ -n $patches ]]; then
    export LC_ALL=C
    for patch in "$patches"/*.patch; do
        begin_step "Apply ${patch##*/}"
        git apply -- "$patch"
    done
fi

game=build/linux/x86_64/game
deps="$PWD/build/linux/x86_64/deps"
deps_ready() {
    local library
    [[ -d $deps/lib ]] || return 1
    if [[ -f $deps/.built-tag ]]; then
        [[ $(<"$deps/.built-tag") == "$tag" ]] || return 1
    else
        # A checkout built by hand has no tag marker.
        [[ -d $deps/include ]] || return 1
    fi
    for library in "$root/squashfs-root"/usr/lib/*.so*; do
        [[ -f $deps/lib/${library##*/} ]] || return 1
    done
}

begin_step "Build dependencies"
if deps_ready; then
    echo "Reusing $deps"
else
    tools/linux/build_deps.sh x86_64
    printf '%s\n' "$tag" > "$deps/.built-tag"
fi

begin_step "Prepare Python environment"
if [[ -x tools/venv/bin/python ]] && tools/venv/bin/python -c 'import lz4, capstone, unicorn' 2>/dev/null; then
    echo "Reusing tools/venv"
else
    python3 -m venv tools/venv
    tools/venv/bin/pip install lz4 capstone unicorn
fi

begin_step "Build runtime"
make_args=("B=$game" "DEPS=$deps" ARCH=x86_64)
profile=tools/pgo/runtime-linux.profdata
if [[ -f $profile ]]; then
    make_args+=(PGO=use LTO=thin "PGO_PROFILE=$profile")
fi
make -j"$(nproc)" "${make_args[@]}" "$game/savagewind"
[[ -f $game/savagewind ]] || fail "Missing build output: $game/savagewind"

begin_step "Build game code"
if ((skip_gamecode)); then
    echo "Skipping game code (--skip-gamecode)"
elif [[ -f $game/swgame.so && $force_gamecode == 0 ]]; then
    echo "Reusing $game/swgame.so"
else
    ln -sfnT "$root/data/extracted" extracted
    make gen
    begin_step "Compile swgame.so"
    rm -f -- "$game/swgame.so"
    make -j12 "${make_args[@]}"
    [[ -f $game/swgame.so ]] || fail "Missing build output: $game/swgame.so"
fi

begin_step "Assemble $root/ours"
# Keep the previous build usable until all replacements and runpaths are ready.
staging=$(mktemp -d "$root/.ours.XXXXXXXX")
cp -a -- "$root/squashfs-root/." "$staging/"
binary="$staging/usr/bin/savagewind"
cp --remove-destination -- "$game/savagewind" "$binary"
llvm-strip --strip-debug "$binary"
patchelf --set-rpath '$ORIGIN/../lib' "$binary"
for library in "$staging"/usr/lib/*.so*; do
    cp -L --remove-destination -- "$deps/lib/${library##*/}" "$library"
    patchelf --set-rpath '$ORIGIN' "$library"
done
if [[ -f $game/swgame.so ]]; then
    cp --remove-destination -- "$game/swgame.so" "$staging/swgame.so"
    game_lib="$root/ours/swgame.so"
else
    rm -f -- "$staging/swgame.so"
    game_lib="$root/data/extracted/swgame.so (release fallback)"
fi

rm -f -- "$staging/AppRun"
cat > "$staging/AppRun" <<'APPRUN'
#!/bin/sh
HERE=$(dirname "$(readlink -f "$0")")
[ -f "$HERE/swgame.so" ] && export SAVAGEWIND_GAME_LIB="$HERE/swgame.so"
exec "$HERE/usr/bin/savagewind" "$@"
APPRUN
chmod +x "$staging/AppRun"
rm -rf -- "$root/ours"
mv -- "$staging" "$root/ours"
staging=
printf 'BUILD DONE\nBinary: %s\nLibrary: %s\n' "$root/ours/usr/bin/savagewind" "$game_lib"
