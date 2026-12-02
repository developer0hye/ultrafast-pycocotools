//! Sparse (image, category) grouping of annotations.
//!
//! The obvious structure — a dense `images x categories` table of vectors — is
//! what pycocotools effectively builds, and it is fine for COCO (5k x 80). It
//! falls over on Objects365 val: 80k images x 365 categories is 29 million
//! buckets, and at 24 bytes per empty `Vec` header that is 700 MB of nothing
//! before a single annotation is stored.
//!
//! So we store the pairs that actually exist. Annotation indices are sorted
//! once into (group, image) runs, giving a CSR-style layout: O(annotations)
//! memory, O(1) lookup per run, and iteration in exactly the order
//! pycocotools produces.
//!
//! Ordering is not an implementation detail here. Within one (image,
//! category) the greedy matcher sees annotations in the order they appear in
//! the JSON, and ties in detection score are broken by that order, so a sort
//! that is not stable silently changes which ground truth a detection claims.
//! Every sort below is stable for that reason.

use rayon::prelude::*;

/// A contiguous run of annotations belonging to one image within one group.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    pub img_slot: u32,
    /// Range into [`Grouping::order`].
    pub start: u32,
    pub len: u32,
}

#[derive(Debug, Default)]
pub struct Grouping {
    /// Annotation indices, sorted by (group slot, image slot, category slot).
    pub order: Vec<u32>,
    /// Runs, sorted the same way.
    runs: Vec<Run>,
    /// `[start, end)` into `runs` for each group slot.
    group_runs: Vec<(u32, u32)>,
}

/// Stable counting sort of `order` by `key`, whose values are below
/// `counts.len() - 1`. `scratch` must be as long as `order`.
fn counting_sort(
    order: &mut Vec<u32>,
    scratch: &mut Vec<u32>,
    counts: &mut [u32],
    key: impl Fn(u32) -> u32,
) {
    // Already in key order (annotations usually arrive image by image): a
    // stable sort leaves it as it is.
    if order.windows(2).all(|w| key(w[0]) <= key(w[1])) {
        return;
    }
    counts.fill(0);
    for &i in order.iter() {
        counts[key(i) as usize + 1] += 1;
    }
    for k in 1..counts.len() {
        counts[k] += counts[k - 1];
    }
    for &i in order.iter() {
        let slot = &mut counts[key(i) as usize];
        scratch[*slot as usize] = i;
        *slot += 1;
    }
    std::mem::swap(order, scratch);
}

impl Grouping {
    /// `img_slot` / `cat_slot` are per-annotation slot indices; `u32::MAX`
    /// means "not part of this evaluation" and is dropped.
    ///
    /// With `use_cats == false` every annotation lands in group 0, but the
    /// sort keeps the category as a secondary key so that reading a group
    /// yields `[c for c in catIds for ann in gts[img, c]]` — category-major
    /// within an image, which is the order pycocotools concatenates in.
    pub fn build(img_slot: &[u32], cat_slot: &[u32], n_groups: usize, use_cats: bool) -> Grouping {
        let n = img_slot.len();
        if use_cats && n > 0 && n_groups > 0 && n_groups <= 4 * n + 1024 {
            return Self::build_by_category(img_slot, cat_slot, n_groups);
        }
        let mut order: Vec<u32> = Vec::with_capacity(n);
        for i in 0..n {
            if img_slot[i] != u32::MAX && cat_slot[i] != u32::MAX {
                order.push(i as u32);
            }
        }
        let group_of = |i: u32| -> u32 {
            if use_cats {
                cat_slot[i as usize]
            } else {
                0
            }
        };
        // Stable: equal keys keep annotation order, which is the JSON order.
        // A stable sort by a key is one permutation, so the counting sorts,
        // least significant key first, give exactly what `sort_by_key` gives.
        let key = |i: u32| {
            (
                group_of(i),
                img_slot[i as usize],
                if use_cats { 0 } else { cat_slot[i as usize] },
            )
        };
        let max_img = order
            .iter()
            .map(|&i| img_slot[i as usize])
            .max()
            .unwrap_or(0) as usize;
        let max_cat = order
            .iter()
            .map(|&i| cat_slot[i as usize])
            .max()
            .unwrap_or(0) as usize;
        let range = max_img.max(max_cat) + 1;
        if range <= 4 * order.len() + 1024 {
            let mut scratch = vec![0u32; order.len()];
            let mut counts = vec![0u32; range + 1];
            if !use_cats {
                counting_sort(&mut order, &mut scratch, &mut counts[..max_cat + 2], |i| {
                    cat_slot[i as usize]
                });
            }
            counting_sort(&mut order, &mut scratch, &mut counts[..max_img + 2], |i| {
                img_slot[i as usize]
            });
            if use_cats {
                counting_sort(&mut order, &mut scratch, &mut counts[..max_cat + 2], |i| {
                    cat_slot[i as usize]
                });
            }
            debug_assert!(order.windows(2).all(|w| key(w[0]) <= key(w[1])));
        } else {
            order.sort_by_key(|&i| key(i));
        }

        // `order` is group-major, so runs come out grouped and each group's
        // slice is one contiguous range. Groups with no annotations keep
        // (0, 0) and read back as an empty slice.
        let mut runs: Vec<Run> = Vec::new();
        let mut group_runs = vec![(0u32, 0u32); n_groups];
        let mut i = 0usize;
        while i < order.len() {
            let g = group_of(order[i]) as usize;
            let g_start = runs.len() as u32;
            while i < order.len() && group_of(order[i]) as usize == g {
                let im = img_slot[order[i] as usize];
                let start = i;
                while i < order.len()
                    && group_of(order[i]) as usize == g
                    && img_slot[order[i] as usize] == im
                {
                    i += 1;
                }
                runs.push(Run {
                    img_slot: im,
                    start: start as u32,
                    len: (i - start) as u32,
                });
            }
            group_runs[g] = (g_start, runs.len() as u32);
        }

        Grouping {
            order,
            runs,
            group_runs,
        }
    }

    /// Fast path for `use_cats == true`: bucket `(img_slot, idx)` directly by
    /// category in one counting pass, skipping the image sort for categories
    /// that already arrive in ascending image order (standard COCO layout).
    fn build_by_category(img_slot: &[u32], cat_slot: &[u32], n_groups: usize) -> Grouping {
        let n = img_slot.len();
        let mut counts = vec![0u32; n_groups + 1];
        let mut total = 0usize;
        for i in 0..n {
            let im = img_slot[i];
            let cat = cat_slot[i];
            if im != u32::MAX && cat != u32::MAX {
                counts[cat as usize + 1] += 1;
                total += 1;
            }
        }
        if total == 0 {
            return Grouping {
                order: Vec::new(),
                runs: Vec::new(),
                group_runs: vec![(0, 0); n_groups],
            };
        }
        let mut offsets = vec![0u32; n_groups + 1];
        for g in 0..n_groups {
            offsets[g + 1] = offsets[g] + counts[g + 1];
        }
        let mut write = offsets[..n_groups].to_vec();
        let mut buckets: Vec<(u32, u32)> = vec![(0, 0); total];
        for i in 0..n {
            let im = img_slot[i];
            let cat = cat_slot[i];
            if im != u32::MAX && cat != u32::MAX {
                let pos = write[cat as usize] as usize;
                write[cat as usize] = (pos + 1) as u32;
                buckets[pos] = (im, i as u32);
            }
        }

        if total >= 32_768 && rayon::current_num_threads() > 1 && n_groups > 1 {
            // Split `buckets` and `order` into disjoint per-category mutable
            // slices so every category checks/sorts its image runs in parallel
            // while preserving exact stable annotation order.
            let mut order: Vec<u32> = vec![0u32; total];
            let mut slices: Vec<(usize, usize, &mut [(u32, u32)], &mut [u32])> =
                Vec::with_capacity(n_groups);
            let mut rem_b = &mut buckets[..];
            let mut rem_o = &mut order[..];
            for g in 0..n_groups {
                let s = offsets[g] as usize;
                let len = offsets[g + 1] as usize - s;
                let (bs, rb) = rem_b.split_at_mut(len);
                let (os, ro) = rem_o.split_at_mut(len);
                rem_b = rb;
                rem_o = ro;
                if len > 0 {
                    slices.push((g, s, bs, os));
                }
            }
            let per_cat: Vec<(usize, Vec<Run>)> = slices
                .into_par_iter()
                .map(|(g, s, slice, out_order)| {
                    if !slice.windows(2).all(|w| w[0].0 <= w[1].0) {
                        slice.sort_by_key(|&(im, _)| im);
                    }
                    let mut cat_runs = Vec::with_capacity(slice.len().min(64).max(4));
                    let mut cur_im = slice[0].0;
                    let mut run_start = s as u32;
                    for (local_i, &(im, idx)) in slice.iter().enumerate() {
                        if im != cur_im {
                            let cur_pos = (s + local_i) as u32;
                            cat_runs.push(Run {
                                img_slot: cur_im,
                                start: run_start,
                                len: cur_pos - run_start,
                            });
                            cur_im = im;
                            run_start = cur_pos;
                        }
                        out_order[local_i] = idx;
                    }
                    cat_runs.push(Run {
                        img_slot: cur_im,
                        start: run_start,
                        len: (s + slice.len()) as u32 - run_start,
                    });
                    (g, cat_runs)
                })
                .collect();
            let total_runs: usize = per_cat.iter().map(|(_, r)| r.len()).sum();
            let mut runs: Vec<Run> = Vec::with_capacity(total_runs);
            let mut group_runs = vec![(0u32, 0u32); n_groups];
            for (g, cat_runs) in per_cat {
                let g_start = runs.len() as u32;
                runs.extend_from_slice(&cat_runs);
                group_runs[g] = (g_start, runs.len() as u32);
            }
            return Grouping {
                order,
                runs,
                group_runs,
            };
        }

        let mut order: Vec<u32> = Vec::with_capacity(total);
        let mut runs: Vec<Run> = Vec::with_capacity(total.min(n_groups.saturating_mul(64)).max(16));
        let mut group_runs = vec![(0u32, 0u32); n_groups];
        for g in 0..n_groups {
            let s = offsets[g] as usize;
            let e = offsets[g + 1] as usize;
            if s == e {
                continue;
            }
            let slice = &mut buckets[s..e];
            if !slice.windows(2).all(|w| w[0].0 <= w[1].0) {
                slice.sort_by_key(|&(im, _)| im);
            }
            let g_start = runs.len() as u32;
            let mut cur_im = slice[0].0;
            let mut run_start = order.len() as u32;
            for &(im, idx) in slice.iter() {
                if im != cur_im {
                    runs.push(Run {
                        img_slot: cur_im,
                        start: run_start,
                        len: order.len() as u32 - run_start,
                    });
                    cur_im = im;
                    run_start = order.len() as u32;
                }
                order.push(idx);
            }
            runs.push(Run {
                img_slot: cur_im,
                start: run_start,
                len: order.len() as u32 - run_start,
            });
            group_runs[g] = (g_start, runs.len() as u32);
        }

        Grouping {
            order,
            runs,
            group_runs,
        }
    }

    /// Runs of one group, ascending by image slot.
    #[inline]
    pub fn group(&self, group_slot: usize) -> &[Run] {
        let (a, b) = self.group_runs[group_slot];
        &self.runs[a as usize..b as usize]
    }

    #[inline]
    pub fn indices(&self, run: &Run) -> &[u32] {
        &self.order[run.start as usize..(run.start + run.len) as usize]
    }
}

/// Walk two groupings together, yielding every image slot present in either.
///
/// pycocotools loops over *all* images for every category; images with neither
/// ground truth nor detections produce a `None` entry that contributes nothing
/// to any metric, so skipping them is observationally identical and turns an
/// `images x categories` scan into one proportional to the data.
pub struct RunJoin<'a> {
    a: &'a [Run],
    b: &'a [Run],
    i: usize,
    j: usize,
}

impl<'a> RunJoin<'a> {
    pub fn new(a: &'a [Run], b: &'a [Run]) -> RunJoin<'a> {
        RunJoin { a, b, i: 0, j: 0 }
    }
}

impl<'a> Iterator for RunJoin<'a> {
    /// `(image slot, ground-truth run, detection run)`
    type Item = (u32, Option<Run>, Option<Run>);

    fn next(&mut self) -> Option<Self::Item> {
        match (self.a.get(self.i), self.b.get(self.j)) {
            (None, None) => None,
            (Some(ra), None) => {
                self.i += 1;
                Some((ra.img_slot, Some(*ra), None))
            }
            (None, Some(rb)) => {
                self.j += 1;
                Some((rb.img_slot, None, Some(*rb)))
            }
            (Some(ra), Some(rb)) => {
                if ra.img_slot == rb.img_slot {
                    self.i += 1;
                    self.j += 1;
                    Some((ra.img_slot, Some(*ra), Some(*rb)))
                } else if ra.img_slot < rb.img_slot {
                    self.i += 1;
                    Some((ra.img_slot, Some(*ra), None))
                } else {
                    self.j += 1;
                    Some((rb.img_slot, None, Some(*rb)))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counting_sort_gives_the_comparison_sort_permutation() {
        // Both branches of `build` (dense key range and sparse fallback),
        // with dropped annotations and both `use_cats` modes.
        let mut seed = 3u64;
        let mut next = |m: u32| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) % m
        };
        for (n, n_img, n_cat) in [(500, 40, 9), (2000, 7, 300), (30, 100_000, 5), (0, 1, 1)] {
            let img: Vec<u32> = (0..n)
                .map(|_| if next(50) == 0 { u32::MAX } else { next(n_img) })
                .collect();
            let cat: Vec<u32> = (0..n).map(|_| next(n_cat)).collect();
            for use_cats in [true, false] {
                let n_groups = if use_cats { n_cat as usize } else { 1 };
                let g = Grouping::build(&img, &cat, n_groups, use_cats);
                let mut expected: Vec<u32> = (0..n as u32)
                    .filter(|&i| img[i as usize] != u32::MAX)
                    .collect();
                expected.sort_by_key(|&i| {
                    let (im, c) = (img[i as usize], cat[i as usize]);
                    if use_cats {
                        (c, im, 0)
                    } else {
                        (0, im, c)
                    }
                });
                assert_eq!(g.order, expected, "n={n} use_cats={use_cats}");
            }
        }
    }

    #[test]
    fn groups_preserve_annotation_order() {
        // 6 annotations over images {0, 1} and categories {0, 1}.
        let img = [0u32, 0, 1, 0, 1, 1];
        let cat = [0u32, 1, 0, 0, 1, 0];
        let g = Grouping::build(&img, &cat, 2, true);
        // Category 0: image 0 has annotations 0 and 3 (in that order),
        // image 1 has 2 and 5.
        let runs = g.group(0);
        assert_eq!(runs.len(), 2);
        assert_eq!(g.indices(&runs[0]), &[0, 3]);
        assert_eq!(g.indices(&runs[1]), &[2, 5]);
        let runs = g.group(1);
        assert_eq!(g.indices(&runs[0]), &[1]);
        assert_eq!(g.indices(&runs[1]), &[4]);
    }

    #[test]
    fn merged_groups_are_category_major() {
        let img = [0u32, 0, 0];
        let cat = [1u32, 0, 1];
        let g = Grouping::build(&img, &cat, 1, false);
        let runs = g.group(0);
        assert_eq!(runs.len(), 1);
        // Category 0 first (annotation 1), then category 1 (annotations 0, 2).
        assert_eq!(g.indices(&runs[0]), &[1, 0, 2]);
    }

    #[test]
    fn annotations_outside_the_evaluation_are_dropped() {
        // u32::MAX marks an annotation whose image or category is not being
        // evaluated. Keeping it would put it in some other group's bucket.
        let img = [0u32, u32::MAX, 1];
        let cat = [0u32, 0, u32::MAX];
        let g = Grouping::build(&img, &cat, 1, true);
        assert_eq!(g.order, vec![0]);
        assert_eq!(g.group(0).len(), 1);
    }

    #[test]
    fn a_group_with_no_annotations_reads_back_empty() {
        // Categories that appear in params but not in the data are normal;
        // they must not index out of bounds or borrow another group's runs.
        let g = Grouping::build(&[0u32], &[0u32], 3, true);
        assert_eq!(g.group(0).len(), 1);
        assert_eq!(g.group(1).len(), 0);
        assert_eq!(g.group(2).len(), 0);
    }

    #[test]
    fn building_from_nothing_is_empty_everywhere() {
        let g = Grouping::build(&[], &[], 2, true);
        assert!(g.order.is_empty());
        assert_eq!(g.group(0).len(), 0);
        assert_eq!(g.group(1).len(), 0);
    }

    #[test]
    fn runs_are_ascending_by_image_within_a_group() {
        // RunJoin merge-walks two groupings and relies on this order.
        let img = [5u32, 1, 3, 1];
        let cat = [0u32, 0, 0, 0];
        let g = Grouping::build(&img, &cat, 1, true);
        let slots: Vec<u32> = g.group(0).iter().map(|r| r.img_slot).collect();
        assert_eq!(slots, vec![1, 3, 5]);
        // Image 1 keeps both of its annotations, in annotation order.
        assert_eq!(g.indices(&g.group(0)[0]), &[1, 3]);
    }

    #[test]
    fn join_with_one_empty_side() {
        let a = [Run {
            img_slot: 3,
            start: 0,
            len: 2,
        }];
        let got: Vec<(u32, bool, bool)> = RunJoin::new(&a, &[])
            .map(|(i, g, d)| (i, g.is_some(), d.is_some()))
            .collect();
        assert_eq!(got, vec![(3, true, false)]);

        let got: Vec<(u32, bool, bool)> = RunJoin::new(&[], &a)
            .map(|(i, g, d)| (i, g.is_some(), d.is_some()))
            .collect();
        assert_eq!(got, vec![(3, false, true)]);

        assert_eq!(RunJoin::new(&[], &[]).count(), 0);
    }

    #[test]
    fn join_yields_union_of_images() {
        let a = [
            Run {
                img_slot: 0,
                start: 0,
                len: 1,
            },
            Run {
                img_slot: 2,
                start: 1,
                len: 1,
            },
        ];
        let b = [
            Run {
                img_slot: 1,
                start: 0,
                len: 1,
            },
            Run {
                img_slot: 2,
                start: 1,
                len: 1,
            },
        ];
        let got: Vec<u32> = RunJoin::new(&a, &b).map(|(i, _, _)| i).collect();
        assert_eq!(got, vec![0, 1, 2]);
    }

    #[test]
    fn parallel_category_grouping_matches_single_thread() {
        // Exercise `total >= 32_768` parallel path across unsorted images,
        // dropped entries, and empty categories.
        let mut seed = 42u64;
        let mut next = |m: u32| -> u32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) % m
        };
        let n = 40_000usize;
        let n_groups = 20usize;
        let img: Vec<u32> = (0..n)
            .map(|_| if next(30) == 0 { u32::MAX } else { next(500) })
            .collect();
        let cat: Vec<u32> = (0..n)
            .map(|_| {
                let c = next(n_groups as u32);
                if c == 7 { 8 } else { c } // leave category 7 empty
            })
            .collect();
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let g1 = pool1.install(|| Grouping::build(&img, &cat, n_groups, true));
        let g4 = pool4.install(|| Grouping::build(&img, &cat, n_groups, true));
        assert_eq!(g1.order, g4.order);
        assert_eq!(g1.group_runs, g4.group_runs);
        assert_eq!(g1.runs.len(), g4.runs.len());
        for (a, b) in g1.runs.iter().zip(&g4.runs) {
            assert_eq!((a.img_slot, a.start, a.len), (b.img_slot, b.start, b.len));
        }
    }
}
