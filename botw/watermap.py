"""Read MainField water directly from the installed dump. All caches are in memory."""

import argparse
import logging
import math
import os
from functools import cached_property, lru_cache
from pathlib import Path
from struct import unpack_from


KINDS = ("water", "hot water", "poison", "lava", "ice water", "mud", "clear water", "sea water")
DANGEROUS = {2, 3, 4, 5}
DEPTH = 0.4
FALL_RADIUS = 24.0
FLAT_TOLERANCE = 0.05
SCALE = 800 / 65535


def basin_floor(level, y):
    return y is not None and level - 12 <= y < level - DEPTH


def kind_name(kind):
    return KINDS[kind] if 0 <= kind < len(KINDS) else f"water kind {kind}"


def unsafe(kind, link):
    return kind in DANGEROUS or (link is not None and
                                (link.cold or (link.life is not None and link.life <= 6)))


def _areas(data):
    def word(offset):
        return unpack_from(">I", data, offset)[0]

    table = 0x34 + word(0x30)
    for i in range(word(0x1c)):
        p = table + 4 * i
        area = p + word(p)
        x, z, size = unpack_from(">fff", data, area)
        name = area + 0x20 + word(area + 0x20)
        tile = data[name:name + 12].partition(b"\0")[0].decode()
        yield (x - size / 2) * 500, (z - size / 2) * 500, size * 500, tile


def _yaz0(data):
    if data[:4] != b"Yaz0":
        raise ValueError("Expected Yaz0 terrain pack")
    n, = unpack_from(">I", data, 4)
    out = bytearray()
    i = 16
    while len(out) < n:
        code = data[i]
        i += 1
        for bit in range(8):
            if len(out) >= n:
                break
            if code & (0x80 >> bit):
                out.append(data[i])
                i += 1
                continue
            a, b = data[i], data[i + 1]
            i += 2
            distance = ((a & 15) << 8 | b) + 1
            count = a >> 4
            if count:
                count += 2
            else:
                count = data[i] + 18
                i += 1
            # Copies can overlap, e.g. a flat lake with identical entries.
            for _ in range(count):
                out.append(out[-distance])
    return out


def _sarc(data):
    if data[:4] != b"SARC" or data[0x14:0x18] != b"SFAT":
        raise ValueError("Expected SARC terrain archive")
    endian = ">" if data[6:8] == b"\xfe\xff" else "<"
    base, = unpack_from(endian + "I", data, 12)
    n, = unpack_from(endian + "H", data, 0x1a)
    names = 0x20 + 16 * n
    if data[names:names + 4] != b"SFNT":
        raise ValueError("Missing SARC name table")
    for i in range(n):
        _, attr, start, end = unpack_from(endian + "4I", data, 0x20 + 16 * i)
        p = names + 8 + 4 * (attr & 0xffffff)
        yield data[p:data.index(0, p)].decode(), data[base + start:base + end]


@lru_cache(maxsize=None)
def _missing(directory):
    logging.getLogger(__name__).warning("Water files missing in %s. Falling back to swim and pond detection.", directory)


class WaterMap:
    """A lazy tile index and a bounded cache of decoded packs for one installation."""

    def __init__(self, root):
        self.directory = Path(root) / "data/extracted/romfs/Terrain/A"
        # Cache on this map, without retaining stopped game copies globally.
        self._pack = lru_cache(maxsize=32)(self._decode)
        self._near = lru_cache(maxsize=1024)(self._tiles)
        self._terrain = lru_cache(maxsize=12)(self._features)
        self._steep = lru_cache(maxsize=16384)(self._downhill)
        self._sample = lru_cache(maxsize=32768)(self._surface)

    @cached_property
    def _index(self):
        try:
            data = (self.directory / "MainField.tscb").read_bytes()
            self.packs = {p.name.split(".")[0]: p for p in (self.directory / "MainField").glob("*.water.extm.sstera")}
        except (FileNotFoundError, NotADirectoryError, PermissionError):
            self.packs = {}
        if not self.packs:
            _missing(self.directory)
            return {}
        # Bucket by tile size. A centre near a seam needs neighbours too.
        index = {}
        for x, z, size, name in _areas(data):
            pack = f"{name[:2]}{int(name[2:], 16) & ~3:08X}"
            if pack not in self.packs:
                continue
            level = index.setdefault(size, {})
            for i in range(math.floor(x / size), math.ceil(x / size + 1)):
                for j in range(math.floor(z / size), math.ceil(z / size + 1)):
                    level.setdefault((i, j), []).append((x, z, size, name, pack))
        return dict(sorted(index.items()))

    @property
    def available(self):
        return bool(self._index)

    def surface(self, x, z):
        """Return (world height, numeric kind) or None outside the mapped tiles."""
        return self._sample(x, z)

    def _decode(self, pack):
        files = {}
        for name, raw in _sarc(_yaz0(self.packs[pack].read_bytes())):
            if not name.endswith(".water.extm"):
                continue
            if len(raw) != 64 * 64 * 8:
                raise ValueError(f"Unexpected size of {name}")
            cells = [(h * SCALE, kind)
                     for h, kind in (unpack_from("<H5xB", raw, p) for p in range(0, len(raw), 8))]
            files[name.removesuffix(".water.extm")] = [cells[i:i + 64] for i in range(0, len(cells), 64)]
        return files

    def _tiles(self, i, j):
        """Finest first, retaining coarser tiles only for uncovered parts of a query bucket."""
        a, b = i * 16, j * 16
        c, d = (i + 1) * 16, (j + 1) * 16
        tiles = []
        for size, level in self._index.items():
            candidates = set()
            for u in range(math.floor(a / size), math.floor(c / size) + 1):
                for v in range(math.floor(b / size), math.floor(d / size) + 1):
                    candidates.update(level.get((u, v), ()))
            for x, z, _, name, pack in sorted(candidates):
                if x > c or z > d or x + size <= a or z + size <= b:
                    continue
                if name not in self._pack(pack):
                    continue
                tiles.append((x, z, size, name, pack))
                if x <= a and z <= b and x + size > c and z + size > d:
                    return tiles
        return tiles

    def _tile(self, x, z):
        for tile in self._near(math.floor(x / 16), math.floor(z / 16)):
            a, b, size, _, _ = tile
            if a <= x < a + size and b <= z < b + size:
                return tile
        return None

    def _node(self, tile, i, j):
        """Read a native lattice sample, crossing into the adjacent file at a seam."""
        x, z, size, name, pack = tile
        if not (0 <= i < 64 and 0 <= j < 64):
            a, b = x + i * size / 64, z + j * size / 64
            other = self._tile(a, b)
            if other is None:
                return None
            x, z, size, name, pack = other
            i, j = min(63, round((a - x) * 64 / size)), min(63, round((b - z) * 64 / size))
        return self._pack(pack)[name][j][i]

    def _surface(self, x, z):
        tile = self._tile(x, z)
        if not tile:
            return None
        a, b, size, name, pack = tile
        u, v = (x - a) * 64 / size, (z - b) * 64 / size
        i, j = min(63, int(u)), min(63, int(v))
        fx, fz = u - i, v - j
        rows = self._pack(pack)[name]

        def sample(i, j):
            if i < 64 and j < 64:
                return rows[j][i]
            return self._node(tile, i, j) or rows[min(63, j)][min(63, i)]

        nw, ne = sample(i, j), sample(i + 1, j)
        sw, se = sample(i, j + 1), sample(i + 1, j + 1)
        north = nw[0] + fx * (ne[0] - nw[0])
        south = sw[0] + fx * (se[0] - sw[0])
        # Heights are continuous. Kind is categorical, so take the nearest sample.
        return north + fz * (south - north), (nw, ne, sw, se)[2 * (fz >= 0.5) + (fx >= 0.5)][1]

    def _features(self, tile):
        """Index possible still blocks once, including a halo across tile boundaries."""
        x, z, size, _, _ = tile
        step = size / 64
        halo = math.ceil(FALL_RADIUS / step) + 2
        cells = range(-halo, 64 + halo)
        nodes = {}
        for j in cells:
            for i in cells:
                source = self._tile(x + i * step, z + j * step)
                if not source or source[2] != size:
                    # Repeating one coarse sample at several finer positions
                    # could manufacture a still block at a resolution change.
                    continue
                sample = self._node(tile, i, j)
                if sample is not None:
                    nodes[i, j] = sample
        # Test steepness on the file lattice. A drop elsewhere on the
        # same tile doesn't qualify the slope below an unrelated pond.
        grades = ((1, 0, step), (0, 1, step), (1, 1, step * math.sqrt(2)), (1, -1, step * math.sqrt(2)))
        if not any(abs(p[0] - q[0]) > distance for (i, j), p in nodes.items()
                   for di, dj, distance in grades if (q := nodes.get((i + di, j + dj)))):
            return {}, ()
        blocks = {}
        for (i, j), (level, kind) in nodes.items():
            if kind not in DANGEROUS:
                continue
            area = [nodes.get((i + di, j + dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
            if any(not p or p[1] != kind for p in area):
                continue
            values = [p[0] for p in area]
            if max(values) - min(values) > FLAT_TOLERANCE:
                continue
            blocks.setdefault((level, kind), {}).setdefault(j, []).append(i)
        # Check the level and basin depth once per lake, before enumerating
        # the many overlapping blocks of a large flat surface.
        return nodes, sorted(blocks.items(), key=lambda p: (p[0][0], p[0][1] in DANGEROUS), reverse=True)

    def _downhill(self, tile, a, b, i, j):
        """Does the line from the still block to this sample cross a steep fall?"""
        nodes, _ = self._terrain(tile)
        step = tile[2] / 64
        count = max(abs(i - a), abs(j - b))
        px, pz = a, b
        for k in range(1, count + 1):
            u = a + round((i - a) * k / count)
            v = b + round((j - b) * k / count)
            if (u, v) not in nodes:
                return False
            if nodes[px, pz][0] - nodes[u, v][0] > step * math.hypot(u - px, v - pz):
                return True
            px, pz = u, v
        return False

    def falls(self, x, z, ground_y=None):
        """File evidence only. A measured connection to the block is still required."""
        tile = self._tile(x, z)
        if not tile:
            return
        nodes, blocks = self._terrain(tile)
        if not blocks:
            return
        x0, z0, size, _, _ = tile
        raw = self.surface(x, z)[0]
        step = size / 64
        u, v = (x - x0) / step, (z - z0) / step
        i, j = round(u), round(v)
        # Just inside a steep interval the nearest sample can still be
        # the high one. Include the actual downhill end of that interval.
        if (i, j) not in nodes or nodes[i, j][0] > raw:
            corners = [(a, b) for a in {math.floor(u), math.ceil(u)} for b in {math.floor(v), math.ceil(v)}
                       if (a, b) in nodes and nodes[a, b][0] <= raw]
            if not corners:
                return
            i, j = min(corners, key=lambda p: math.hypot(u - p[0], v - p[1]))
        for surface, rows in blocks:
            if surface[0] <= raw:
                break
            if ground_y is not None and not basin_floor(surface[0], ground_y):
                continue
            # Measure to the edge of the three-by-three sample block.
            radius = 1 + FALL_RADIUS / step
            for b in range(math.ceil(v - radius), math.floor(v + radius) + 1):
                dz = max(0, abs(v - b) - 1)
                for a in rows.get(b, ()):
                    if math.hypot(max(0, abs(u - a) - 1), dz) * step > FALL_RADIUS:
                        continue
                    if self._steep(tile, a, b, i, j):
                        yield surface, x0 + a * step, z0 + b * step, step

    def depth(self, x, ground_y, z):
        surface = self.surface(x, z)
        return max(0.0, surface[0] - ground_y) if surface is not None else 0.0

    def wet(self, x, ground_y, z):
        surface = self.surface(x, z)
        if surface is not None and surface[0] > ground_y + DEPTH:
            return surface


def installed(game):
    water = getattr(game, "watermap", None)
    return water if water is not None and water.available is True else None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inspect MainField water surfaces before subtracting ray ground.")
    parser.add_argument("--root", type=Path, default=os.getenv("BOTW_GAME_ROOT", "/root/sw"))
    parser.add_argument("--at", nargs=2, type=float, metavar=("X", "Z"))
    parser.add_argument("--region", nargs=4, type=float, metavar=("X1", "X2", "Z1", "Z2"))
    parser.add_argument("--raw", action="store_true", help="Show the bilinear file value alongside the possible falls level")
    args = parser.parse_args(argv)
    if not args.at and not args.region:
        parser.error("Provide --at X Z or --region X1 X2 Z1 Z2")
    water = WaterMap(args.root)
    if not water.available:
        return 1

    def point(x, z):
        raw = water.surface(x, z)
        return raw, next((s for s, *_ in water.falls(x, z)), raw)

    def describe(hit):
        return f"{hit[0]:.2f}  kind {hit[1]} ({kind_name(hit[1])})" if hit else "no water tile"

    if args.at:
        x, z = args.at
        raw, hit = point(x, z)
        text = f"x {x:g} z {z:g}  surface {describe(hit)}"
        if hit != raw:
            text += " (falls candidate, needs connected ground 0.4 to 12 below)"
        if args.raw:
            text += f"  raw {describe(raw)}"
        print(text)
    if args.region:
        x1, x2, z1, z2 = args.region
        if x2 < x1 or z2 < z1:
            parser.error("Expected increasing --region bounds")
        stride = max(2, math.ceil(max(x2 - x1, z2 - z1) / 64))
        xs = [x1 + i * stride for i in range(int((x2 - x1) / stride) + 1)]
        print("Surface/kind (* falls candidate, ground rays needed to confirm depth and connection)")
        if args.raw:
            print("Each cell also shows the raw file height/kind on the right")
        print("   z / x " + "".join(f"{a:{21 if args.raw else 10}g}" for a in xs))

        def cell(a, b):
            raw, hit = point(a, b)
            level = f"{hit[0]:6.1f}/{hit[1]:<2}" if hit else "       --"
            level += "*" if hit != raw else " "
            if args.raw:
                level += f" {raw[0]:7.1f}/{raw[1]:<2}" if raw else "         --"
            return level

        for j in range(int((z2 - z1) / stride) + 1):
            b = z1 + j * stride
            print(f"{b:8g} " + "".join(cell(a, b) for a in xs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
