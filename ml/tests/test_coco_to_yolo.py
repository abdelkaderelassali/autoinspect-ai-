import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coco_to_yolo import mask_to_polygons, merge_segments, rle_decode  # noqa: E402


def _encode_counts(mask):
    flat = mask.T.reshape(-1)
    counts, prev, run = [], 0, 0
    for v in flat:
        if v != prev:
            counts.append(run)
            run, prev = 0, v
        run += 1
    counts.append(run)
    return counts


def _compress(counts):  # COCO maskApi rleToString
    s = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            s.append(chr(c + 48))
    return "".join(s)


def test_rle_roundtrip_uncompressed_and_compressed():
    m = np.zeros((40, 30), np.uint8)
    m[5:20, 3:12] = 1
    m[25:35, 15:28] = 1
    counts = _encode_counts(m)
    assert (rle_decode({"counts": counts, "size": [40, 30]}, 40, 30) == m).all()
    assert (rle_decode({"counts": _compress(counts), "size": [40, 30]}, 40, 30) == m).all()


def test_multi_part_mask_is_merged_into_one_polygon():
    m = np.zeros((50, 50), np.uint8)
    m[5:15, 5:15] = 1
    m[30:45, 30:45] = 1
    polys = mask_to_polygons(m)
    assert len(polys) == 2
    merged = merge_segments(polys)
    assert len(merged) == sum(len(p) for p in polys) + 2
