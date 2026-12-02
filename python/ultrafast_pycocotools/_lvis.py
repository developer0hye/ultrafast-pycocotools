"""Federated LVIS protocol on the shared native COCO matching engine."""
from __future__ import annotations

import numpy as np


def valid_values(array, thresholds, categories, area, max_det):
    """Gather in NumPy's logical order; callers retain unusual array semantics."""
    if (type(array) is not np.ndarray or array.dtype != np.float64
            or array.ndim not in (4, 5) or not array.flags.aligned):
        return None
    if (not 0 <= area < array.shape[-2] or not 0 <= max_det < array.shape[-1]
            or any(t < 0 or t >= array.shape[0] for t in thresholds)
            or any(k < 0 or k >= array.shape[-3] for k in categories)):
        return None
    from . import _ufcoco
    return _ufcoco.summary_values(array, thresholds, categories, area, max_det)


class SparseCurves:
    """Packed views share their final buffers until the public dictionary is read."""

    def __init__(self, raw, slots):
        from threading import RLock
        self.lock = RLock()
        self.positions = {slot: i for i, slot in enumerate(slots)}
        self.full = {k: raw[k] for k in ('precision', 'recall', 'scores')}
        self.packed = {}
        for name, array in self.full.items():
            shape = list(array.shape)
            shape[-3] = len(slots)
            self.packed[name] = array.reshape(-1)[:int(np.prod(shape))].reshape(shape)

    def expand(self):
        from . import _ufcoco
        with self.lock:
            if self.packed is not None:
                slots = list(self.positions)
                for array in self.full.values():
                    _ufcoco.expand_categories(array, slots)
                self.packed = None


def frequency_groups(evaluator):
    groups = evaluator._lvis_freq_groups
    pending = evaluator._pending_curves
    if pending is None or pending.packed is None:
        return groups
    # Drop only -1 slices, retaining the exact order of NumPy's mean input.
    positions = pending.positions
    return {freq: [positions[k] for k in group if k in positions]
            for freq, group in groups.items()}


def collect_compact(evaluator):
    """Collect LVIS annotations keeping compact snapshots native where possible."""
    p, gt, dt = evaluator.params, evaluator.cocoGt, evaluator.cocoDt
    if not p.useCats or p.iouType not in ('bbox', 'segm'):
        raise ValueError('LVIS supports category-aware bbox and segm evaluation')
    coco_protocol = evaluator.lvis_protocol == 'coco'
    if not coco_protocol and (len(p.maxDets) != 1 or p.maxDets[0] <= 0):
        raise ValueError('LVIS maxDets must contain one positive per-image limit, normally [300]')
    frequencies = {}
    for category_id in p.catIds:
        frequency = gt.cats[category_id].get('frequency')
        if frequency not in ('r', 'c', 'f'):
            raise ValueError(f'LVIS category {category_id} needs frequency r, c or f')
        frequencies[category_id] = frequency

    neg_by_image = []
    not_exhaustive = []
    for image_id in p.imgIds:
        image = gt.imgs[image_id]
        if not coco_protocol and ('neg_category_ids' not in image or 'not_exhaustive_category_ids' not in image):
            raise ValueError(f'LVIS image {image_id} needs federated annotation metadata')
        neg_by_image.append(list(image.get('neg_category_ids', ())))
        not_exhaustive.extend((image_id, category) for category in image.get('not_exhaustive_category_ids', ()))

    gt_compact = gt._compact
    gt_info = (gt_compact.lvis_gt_info(p.imgIds, p.catIds, coco_protocol)
               if gt_compact is not None else None)
    if gt_info is not None:
        gt_ignore, pos_pairs = gt_info
        gts = gt_compact
    else:
        gts = gt._eval_annotations(p.imgIds, p.catIds)
        gt_ignore = [bool(ann.get('iscrowd' if coco_protocol else 'ignore', 0)) for ann in gts]
        pos_pairs = [(ann['image_id'], ann['category_id']) for ann in gts]

    dt_compact = dt._compact
    dts = (dt_compact.lvis_filter(
        p.imgIds, p.catIds, neg_by_image, pos_pairs,
        None if coco_protocol else p.maxDets[0])
        if dt_compact is not None and not dt_compact.from_array else None)
    if dts is None:
        selected_categories = set(p.catIds)
        positives = {}
        for image_id, category_id in pos_pairs:
            positives.setdefault(image_id, set()).add(category_id)
        verified_by_image = {
            image_id: set(negs) | positives.get(image_id, set())
            for image_id, negs in zip(p.imgIds, neg_by_image)
        }
        from .coco import COCO
        if type(dt) is COCO and dt_compact is not None:
            dts = dt_compact.lvis_annotations(
                p.imgIds, selected_categories, verified_by_image,
                None if coco_protocol else p.maxDets[0])
        if dts is None:
            dts = []
            for image_id in p.imgIds:
                verified = verified_by_image[image_id]
                candidates = dt.imgToAnns.get(image_id, [])
                if not coco_protocol and len(candidates) > p.maxDets[0]:
                    candidates = sorted(candidates, key=lambda ann: ann['score'], reverse=True)[:p.maxDets[0]]
                dts.extend(ann for ann in candidates if ann['category_id'] in selected_categories
                           and ann['category_id'] in verified)

    evaluator._lvis_not_exhaustive = not_exhaustive
    evaluator._lvis_freq_groups = {label: [i for i, cat in enumerate(p.catIds) if frequencies[cat] == label]
                                   for label in ('r', 'c', 'f')}
    return gts, dts, gt_ignore


def collect(evaluator, ground_truth):
    p, gt, dt = evaluator.params, evaluator.cocoGt, evaluator.cocoDt
    if not p.useCats or p.iouType not in ('bbox', 'segm'):
        raise ValueError('LVIS supports category-aware bbox and segm evaluation')
    coco_protocol = evaluator.lvis_protocol == 'coco'
    if not coco_protocol and (len(p.maxDets) != 1 or p.maxDets[0] <= 0):
        raise ValueError('LVIS maxDets must contain one positive per-image limit, normally [300]')
    frequencies = {}
    for category_id in p.catIds:
        frequency = gt.cats[category_id].get('frequency')
        if frequency not in ('r', 'c', 'f'):
            raise ValueError(f'LVIS category {category_id} needs frequency r, c or f')
        frequencies[category_id] = frequency
    selected_categories = set(p.catIds)
    positives = {}
    for ann in ground_truth:
        positives.setdefault(ann['image_id'], set()).add(ann['category_id'])
    detections, not_exhaustive = [], []
    verified_by_image = {}
    for image_id in p.imgIds:
        image = gt.imgs[image_id]
        if not coco_protocol and ('neg_category_ids' not in image or 'not_exhaustive_category_ids' not in image):
            raise ValueError(f'LVIS image {image_id} needs federated annotation metadata')
        verified = set(image.get('neg_category_ids', [])) | positives.get(image_id, set())
        verified_by_image[image_id] = verified
        not_exhaustive.extend((image_id, category) for category in image.get('not_exhaustive_category_ids', []))
    from .coco import COCO
    if type(dt) is COCO and dt._compact is not None:
        detections = dt._compact.lvis_annotations(
            p.imgIds, selected_categories, verified_by_image,
            None if coco_protocol else p.maxDets[0])
    else:
        detections = None
    if detections is None:
        detections = []
        for image_id in p.imgIds:
            verified = verified_by_image[image_id]
            # The global cap precedes category selection and federated filtering.
            # Stable sorting retains original order for tied scores.
            candidates = dt.imgToAnns.get(image_id, [])
            if not coco_protocol and len(candidates) > p.maxDets[0]:
                candidates = sorted(candidates, key=lambda ann: ann['score'], reverse=True)[:p.maxDets[0]]
            detections.extend(ann for ann in candidates if ann['category_id'] in selected_categories
                              and ann['category_id'] in verified)
    evaluator._lvis_not_exhaustive = not_exhaustive
    evaluator._lvis_freq_groups = {label: [i for i, cat in enumerate(p.catIds) if frequencies[cat] == label]
                                   for label in ('r', 'c', 'f')}
    return detections


def frequency_stats(evaluator):
    """Reduce COCO-style LVIS frequency AP at the largest per-category limit."""
    values = {}
    for frequency, categories in frequency_groups(evaluator).items():
        array = evaluator._summary_eval()['precision']
        valid = valid_values(array, list(range(array.shape[0])), categories, 0, array.shape[-1] - 1)
        if valid is None:
            precision = array[:, :, categories, 0, -1]
            valid = precision[precision > -1]
        values['AP' + frequency] = float(np.mean(valid)) if valid.size else -1.0
    return values


def names(max_dets):
    return ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'APr', 'APc', 'APf',
            f'AR@{max_dets}', f'ARs@{max_dets}', f'ARm@{max_dets}', f'ARl@{max_dets}']


def summarize(evaluator):
    curves = evaluator._summary_eval()
    if not curves:
        raise RuntimeError('Please run accumulate() first')
    p = evaluator.params
    # Unusual area selections use NumPy advanced indexing, whose broadcasting
    # and errors depend on the full length of the category axis.
    labels = list(p.areaRngLbl)
    if evaluator._pending_curves is not None and any(
            labels.count(name) != 1 for name in ('all', 'small', 'medium', 'large')):
        curves = evaluator.eval
    groups = frequency_groups(evaluator)

    def mean(ap=True, threshold=None, area='all', frequency=None):
        # Native arrays keep the COCO maxDets axis; LVIS has exactly one limit.
        array = curves['precision' if ap else 'recall']
        area_index = [i for i, label in enumerate(p.areaRngLbl) if label == area]
        thresholds = (list(range(array.shape[0])) if threshold is None
                      else np.where(p.iouThrs == threshold)[0].tolist())
        categories = (groups[frequency] if ap and frequency is not None
                      else list(range(array.shape[-3])))
        if len(area_index) == 1:
            valid = valid_values(array, thresholds, categories, area_index[0], 0)
            if valid is not None:
                return float(np.mean(valid)) if valid.size else -1.0
        values = array[..., 0]
        if threshold is not None:
            values = values[np.where(p.iouThrs == threshold)[0]]
        if ap and frequency is not None:
            values = values[:, :, groups[frequency], area_index]
        elif ap:
            values = values[:, :, :, area_index]
        else:
            values = values[:, :, area_index]
        valid = values[values > -1]
        return float(np.mean(valid)) if valid.size else -1.0

    values = [mean(), mean(threshold=.5), mean(threshold=.75),
              *[mean(area=area) for area in ('small', 'medium', 'large')],
              *[mean(frequency=frequency) for frequency in ('r', 'c', 'f')],
              mean(False), *[mean(False, area=area) for area in ('small', 'medium', 'large')]]
    evaluator.stats = np.asarray(values, dtype=np.float64)
    for key, value in zip(names(p.maxDets[0]), values):
        evaluator.print_function(f'{key}: {value:.3f}')
