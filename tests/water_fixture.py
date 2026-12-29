"""Build small synthetic MainField files under a test game's temporary root."""

import struct

import pytest


def yaz0(data):
    # Literal groups, with an overlapping repeat for the last flat row.
    repeat = 64 if data[-72:-8] == data[-64:] else 0
    n = len(data) - repeat
    out = bytearray(b"Yaz0" + struct.pack(">I8x", len(data)))
    for i in range(0, n, 8):
        out.extend(b"\xff" + data[i:i + 8])
    if repeat:
        out.extend((0, 0, 7, repeat - 18))
    return out


def sarc(files, endian):
    names, entries, body = bytearray(), bytearray(), bytearray()
    for name, data in files.items():
        attr = (1 << 24) + len(names) // 4
        names.extend(name.encode() + b"\0")
        names.extend(bytes(-len(names) % 4))
        entries.extend(struct.pack(endian + "4I", 0, attr, len(body), len(body) + len(data)))
        body.extend(data)
    index = b"SFAT" + struct.pack(endian + "HHI", 12, len(files), 101) + entries
    index += b"SFNT" + struct.pack(endian + "HH", 8, 0) + names
    offset = 20 + len(index)
    return b"SARC" + struct.pack(endian + "HHIIHH", 20, 0xfeff, offset + len(body), offset, 256, 0) + index + body


def encode(root, *tiles, endian="<"):
    directory = root / "data/extracted/romfs/Terrain/A"
    (directory / "MainField").mkdir(parents=True, exist_ok=True)
    table = 0x40
    desc = bytearray(table + 4 * len(tiles))
    desc[:4] = b"TSCB"
    struct.pack_into(">I", desc, 0x1c, len(tiles))
    struct.pack_into(">I", desc, 0x30, table - 0x34)
    files = {}
    for index, (x0, z0, size, sample) in enumerate(tiles):
        name = f"57{0x25bb - index:08X}"
        p = table + 4 * index
        struct.pack_into(">I", desc, p, len(desc) - p)
        desc.extend(struct.pack(">5f12xI", (x0 + size / 2) / 500, (z0 + size / 2) / 500,
                                size / 500, 0, 1, 4) + name.encode() + b"\0\0")
        if sample is None:
            continue
        cells = bytearray()
        for j in range(64):
            for i in range(64):
                h, kind = sample(x0 + size * i / 64, z0 + size * j / 64)
                cells.extend(struct.pack("<HHHBB", round(h / 800 * 65535), i, j, kind + 3, kind))
        files[name + ".water.extm"] = cells
    (directory / "MainField.tscb").write_bytes(desc)
    (directory / "MainField/57000025B8.water.extm.sstera").write_bytes(yaz0(sarc(files, endian)))


@pytest.fixture
def mapped_land(tmp_path):
    # Both the origin-based scenes and the measured ledges run through
    # the installed-map guard. The clear pond is off the walking strip.
    def landscape(x, z):
        return (5 if 88 <= x <= 104 and 88 <= z <= 104 else 0.01), 6

    encode(tmp_path, (-128, -128, 256, landscape), (-1000, 2125, 250, landscape))
