#!/usr/bin/env python3
"""Rasterize Natural Earth land polygons into the equirectangular mask the film reads.

Source data (public domain): Natural Earth, 1:50m "land"
https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson

Usage: python3 make_land_mask.py <ne_50m_land.geojson> <out.png>
The PNG is 8192 x 4096, longitude -180..180 left to right, latitude 90..-90 top to bottom.
"""
import json
import sys

from PIL import Image, ImageDraw

W, H = 8192, 4096


def to_px(ring):
    return [((lon + 180.0) / 360.0 * W, (90.0 - lat) / 180.0 * H) for lon, lat in ring]


def main(src, dst):
    with open(src, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    polys = []
    for feat in data["features"]:
        geom = feat["geometry"]
        if geom["type"] == "Polygon":
            polys.append(geom["coordinates"])
        elif geom["type"] == "MultiPolygon":
            polys.extend(geom["coordinates"])
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    for rings in polys:
        draw.polygon(to_px(rings[0]), fill=255)
    for rings in polys:
        for hole in rings[1:]:
            draw.polygon(to_px(hole), fill=0)
    img.save(dst, optimize=True)
    print(f"{len(polys)} polygons -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
