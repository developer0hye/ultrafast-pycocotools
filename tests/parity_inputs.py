"""Generate small, valid inputs for numerical comparisons with the COCO APIs."""
import math

import numpy as np
from pycocotools import mask as reference_mask


# Edges from COCO val2017 annotations 1213103 and 1492903.
ROUNDING_TRIANGLES = (
    (490, 640, [1.1, 398.61, 0.0, 245.55, 19.82, 214.72]),
    (375, 500, [0.24, 316.69, 0.0, 311.29, 3.96, 306.38]),
)


def polygon(rng, index):
    if index % 2 == 0:
        h, w, original = ROUNDING_TRIANGLES[(index // 2) % 2]
        xy = original.copy()
        axis = rng.randrange(6)
        xy[axis] = float(np.nextafter(xy[axis], rng.choice([-math.inf, math.inf])))
        dx, dy = rng.randrange(9), rng.randrange(-25, 26)
        xy = [v + (dy if i % 2 else dx) for i, v in enumerate(xy)]
    else:
        h, w = rng.randint(40, 200), rng.randint(40, 200)
        xy = [rng.randrange(100 * n) / 100 for n in (w, h) * 3]
        if index % 4 == 1:
            xy[0] = 0.0
    return dict(kind='polygon', height=h, width=w, xy=xy)


def boundary(rng, index):
    # Pythagorean triples give an exact integer diagonal on every platform.
    h, w = rng.choice([(15, 20), (24, 32), (30, 40), (40, 30)])
    target = rng.choice([1.5, 2.5, 4.5]) / math.sqrt(h * h + w * w)
    direction = (target, -math.inf, math.inf)[index % 3]
    ratio = float(np.nextafter(target, direction))
    rows = [''.join('0' if rng.randrange(90) == 0 else '1' for _ in range(w)) for _ in range(h)]
    return dict(kind='boundary', rows=rows, ratio=ratio)


def _geometry(kind, x, y, side, visible):
    box = [x, y, side, side]
    if kind == 'segm':
        # A triangle leaves half the bounding box outside the mask.
        return dict(bbox=box, segmentation=[[x, y, x + side, y, x, y + side]])
    if kind == 'keypoints':
        points = []
        for joint in range(17):
            v = 2 if joint < visible else 0
            points.extend((x + joint % 3, y + joint % 5, v) if v else (0, 0, 0))
        return dict(bbox=box, keypoints=points)
    return dict(bbox=box)


def evaluation(rng, index, kind):
    # Image 3 contributes only detections and image 4 only ground truth.
    gt = dict(info={}, images=[dict(id=i, width=128, height=128) for i in range(1, 5)],
              categories=[dict(id=i, name=str(i)) for i in (1, 2)], annotations=[])
    detections = []
    for i, image in enumerate([1, 1, 2, 4]):
        cat = 1 + i % 2
        side = rng.choice([12, 20, 32, 48])
        x, y = rng.randrange(60), rng.randrange(60)
        visible = rng.choice([1, 9, 17]) if i != 2 else 0
        geom = _geometry(kind, x, y, side, visible)
        area = side * side / 2 if kind == 'segm' else side * side
        ann = dict(id=i + 1, image_id=image, category_id=cat, area=area, iscrowd=int(i == 1), **geom)
        if kind == 'keypoints':
            ann['num_keypoints'] = visible
        gt['annotations'].append(ann)
        if image != 4:
            # Duplicate scores include a near miss and an exact match; the
            # shuffled order matters when the per-image cap is small.
            for dx in (rng.choice([1, 3, 10]), 0, 0):
                detections.append(dict(image_id=image, category_id=cat, score=0.5,
                                       **_geometry(kind, x + dx, y, side, 17)))
    detections.append(dict(image_id=3, category_id=1, score=0.75, **_geometry(kind, 8, 8, 12, 17)))
    if kind == 'segm':
        # COCO crowds and detector outputs can use compressed masks. Keep
        # polygon inputs in the same dataset so both public paths are exercised.
        for record in gt['annotations'] + detections:
            if record.get('iscrowd') or rng.randrange(2):
                rle, = reference_mask.frPyObjects(record['segmentation'], 128, 128)
                record['segmentation'] = dict(size=rle['size'], counts=rle['counts'].decode('ascii'))
    rng.shuffle(detections)
    # Keep the standard summary cap while exercising several evaluation caps.
    caps = [1, 20] if kind == 'keypoints' else [1, rng.choice([2, 3, 10]), 100]
    return dict(kind=kind, gt=gt, dt=detections, max_dets=caps,
                use_cats=kind == 'keypoints' or index % 2 == 0)
