"""Extract OpenStreetMap roads and waterways in the local terrain frame."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from diam20k.geography import MapOrigin

ENDPOINT = "https://api.openstreetmap.org/api/0.6/map.json"
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary",
         "unclassified", "residential", "service", "track"}
WATERWAYS = {"river", "stream", "canal", "drain"}


def source_url(origin, low, high):
    # Search slightly beyond the mesh so ways crossing the edge are included.
    south, west, _ = origin.to_geodetic((low[0] - 150, low[1] - 150, 0))
    north, east, _ = origin.to_geodetic((high[0] + 150, high[1] + 150, 0))
    bbox = f"{west:.7f},{south:.7f},{east:.7f},{north:.7f}"
    return f"{ENDPOINT}?{urlencode({'bbox': bbox})}"


def clip_segment(start, end, low, high):
    first, last = 0.0, 1.0
    delta = tuple(b - a for a, b in zip(start, end))
    for value, step, minimum, maximum in zip(start, delta, low, high):
        if step == 0:
            if not minimum <= value <= maximum:
                return None
            continue
        a, b = sorted(((minimum - value) / step, (maximum - value) / step))
        first, last = max(first, a), min(last, b)
        if last <= first:
            return None

    def point(fraction):
        return [round(a + distance * fraction, 2) for a, distance in zip(start, delta)]

    return point(first), point(last)


def clip_way(points, low, high):
    line = []
    for start, end in zip(points, points[1:]):
        segment = clip_segment(start, end, low, high)
        if segment is None:
            if line:
                yield line
                line = []
            continue
        a, b = segment
        if a == b:
            continue
        if line and a != line[-1]:
            yield line
            line = []
        if not line:
            line.append(a)
        line.append(b)
    if line:
        yield line


def build(terrain, osm, low, high):
    origin = MapOrigin(*terrain["origin"])
    nodes = {
        node["id"]: (node["lat"], node["lon"])
        for node in osm["elements"] if node["type"] == "node"
    }
    lines = []
    ways = sorted((item for item in osm["elements"] if item["type"] == "way"),
                  key=lambda item: item["id"])
    for way in ways:
        tags = way.get("tags", {})
        if tags.get("highway") in ROADS:
            kind = "road"
        elif tags.get("waterway") in WATERWAYS:
            kind = "waterway"
        else:
            continue
        points = [origin.to_ned(*nodes[node_id], origin.ellipsoid_height_m)[:2]
                  for node_id in way["nodes"]]
        lines.extend({"kind": kind, "points": line} for line in clip_way(points, low, high))
    return {
        "name": terrain["name"],
        "origin": terrain["origin"],
        "source": {
            "attribution": "© OpenStreetMap contributors",
            "license": "ODbL-1.0",
            "url": "https://www.openstreetmap.org/copyright",
            "latest_element_timestamp": max(
                (item.get("timestamp", "") for item in osm["elements"]), default=""),
            "download_url": source_url(origin, low, high),
        },
        "lines": lines,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terrain", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--osm-json", type=Path, help="использовать сохранённый ответ OSM API")
    parser.add_argument("--save-response", type=Path, help="сохранить исходный ответ OSM API")
    args = parser.parse_args()
    terrain = json.loads(args.terrain.read_bytes())
    north0, east0, step = (terrain[key] for key in ("north0", "east0", "step"))
    low = (north0 + 2, east0 + 2)
    high = (north0 + step * (len(terrain["heights"]) - 1) - 2,
            east0 + step * (len(terrain["heights"][0]) - 1) - 2)
    if args.osm_json:
        payload = args.osm_json.read_bytes()
    else:
        request = Request(source_url(MapOrigin(*terrain["origin"]), low, high),
                          headers={"User-Agent": "diam20k-simulator/1.0"})
        with urlopen(request, timeout=40) as response:
            payload = response.read()
    data = build(terrain, json.loads(payload), low, high)
    if args.save_response:
        args.save_response.write_bytes(payload)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
