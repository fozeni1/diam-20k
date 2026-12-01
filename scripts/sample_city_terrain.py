"""Resample the open Veliky Novgorod Skadi tile for the training scene."""

import argparse
import gzip
from hashlib import sha256
import json
from math import floor, isqrt
from pathlib import Path
from struct import unpack_from

import numpy as np

from diam20k.geography import MapOrigin

LATITUDE = 58.56
LONGITUDE = 31.16
NORTH0 = -300
EAST0 = -700
STEP = 50
TERRAIN_URL = "https://elevation-tiles-prod.s3.amazonaws.com/skadi/N58/N58E031.hgt.gz"
GEOID_URL = "https://download.osgeo.org/proj/vdatum/egm96_15/egm96_15.gtx"


def bilinear(grid, row, column):
    i, j = floor(row), floor(column)
    if not (0 <= i < grid.shape[0] - 1 and 0 <= j < grid.shape[1] - 1):
        raise ValueError("Координата вне области исходной сетки")
    a, b = row - i, column - j
    z00, z01 = grid[i, j:j + 2]
    z10, z11 = grid[i + 1, j:j + 2]
    if min(z00, z01, z10, z11) <= -32768:
        raise ValueError("В исходной модели высот есть пропуск")
    return float((1 - a) * ((1 - b) * z00 + b * z01) + a * ((1 - b) * z10 + b * z11))


def build(terrain_path, geoid_path):
    compressed_tile = terrain_path.read_bytes()
    tile_bytes = gzip.decompress(compressed_tile)
    side = isqrt(len(tile_bytes) // 2)
    if side != 3601 or len(tile_bytes) != side**2 * 2:
        raise ValueError("Ожидается Skadi N58E031.hgt.gz размером 3601 × 3601")
    terrain = np.frombuffer(tile_bytes, dtype=">i2").reshape(side, side)

    geoid_bytes = geoid_path.read_bytes()
    latitude0, longitude0, d_lat, d_lon, rows, columns = unpack_from(">ddddii", geoid_bytes)
    geoid = np.frombuffer(geoid_bytes, dtype=">f4", offset=40).reshape(rows, columns)

    def heights_at(latitude, longitude):
        above_geoid = bilinear(terrain, (59 - latitude) * 3600, (longitude - 31) * 3600)
        undulation = bilinear(geoid, (latitude - latitude0) / d_lat,
                              (longitude - longitude0) / d_lon)
        return above_geoid, undulation

    ground_egm96, geoid_offset = heights_at(LATITUDE, LONGITUDE)
    origin = MapOrigin(LATITUDE, LONGITUDE, ground_egm96 + geoid_offset)

    def relative_height(north, east):
        latitude, longitude, _ = origin.to_geodetic((north, east, 0))
        return round(sum(heights_at(latitude, longitude)) - origin.ellipsoid_height_m, 2)

    return {
        "name": "Окрестности Великого Новгорода",
        "origin": [LATITUDE, LONGITUDE, origin.ellipsoid_height_m],
        "north0": NORTH0,
        "east0": EAST0,
        "step": STEP,
        "heights": [
            [relative_height(north, east) for east in range(EAST0, 701, STEP)]
            for north in range(NORTH0, 4301, STEP)
        ],
        "source": {
            "dataset": "Mapzen Terrain Tiles (Skadi), EGM96",
            "accessed": "2026-12-01",
            "dataset_url": "https://registry.opendata.aws/terrain-tiles/",
            "attribution_url": "https://github.com/tilezen/joerd/blob/master/docs/attribution.md",
            "tile_url": TERRAIN_URL,
            "tile_sha256": sha256(compressed_tile).hexdigest(),
            "geoid_url": GEOID_URL,
            "geoid_sha256": sha256(geoid_bytes).hexdigest(),
            "geoid_attribution": "NGA EGM96 15-minute geoid undulation grid, via OSGeo PROJ (public domain)",
            "ground_egm96_m": ground_egm96,
            "geoid_offset_m": geoid_offset,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"{TERRAIN_URL}\n{GEOID_URL}")
    parser.add_argument("terrain", type=Path)
    parser.add_argument("geoid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.terrain, args.geoid), ensure_ascii=False,
                                      separators=(",", ":")) + "\n", encoding="utf-8")
