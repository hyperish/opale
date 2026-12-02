//! Bounding volume hierarchies, built on the CPU.

use crate::math::{Vec3, max, min, sub};
use bytemuck::{Pod, Zeroable};

/// How deep a tree may get. The kernels walk it with a 32-entry stack.
pub(crate) const MAX_DEPTH: u32 = 28;
const BINS: usize = 12;

/// An axis-aligned box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// A box that holds nothing and that no ray hits.
    pub const EMPTY: Self = Self {
        min: [f32::MAX; 3],
        max: [f32::MIN; 3],
    };

    pub fn of(points: &[Vec3]) -> Self {
        points
            .iter()
            .fold(Self::EMPTY, |bounds, &point| bounds.with(point))
    }

    pub fn with(self, point: Vec3) -> Self {
        Self {
            min: min(self.min, point),
            max: max(self.max, point),
        }
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: min(self.min, other.min),
            max: max(self.max, other.max),
        }
    }

    fn centre(self) -> Vec3 {
        [0, 1, 2].map(|axis| 0.5 * (self.min[axis] + self.max[axis]))
    }

    /// Half the surface area, which is all the split cost needs. A box that
    /// holds nothing on any axis has none: [`Self::EMPTY`] on all three, or
    /// the bounds of an instance whose transform gives one axis NaN.
    fn half_area(self) -> f32 {
        let [x, y, z] = sub(self.max, self.min);
        if x < 0.0 || y < 0.0 || z < 0.0 {
            0.0
        } else {
            x * y + y * z + z * x
        }
    }
}

/// A tree node as the kernels read it.
///
/// A leaf has `count > 0` and covers `count` primitives starting at `first`,
/// in the tree's own order. An inner node has `count == 0` and its two
/// children at `first` and `first + 1`.
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Node {
    pub min: Vec3,
    pub first: u32,
    pub max: Vec3,
    pub count: u32,
}

/// A tree over some primitives.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bvh {
    /// The root is node 0.
    pub nodes: Vec<Node>,
    /// The primitive indices in the order the leaves cover them.
    pub order: Vec<u32>,
}

impl Bvh {
    /// Builds a tree over primitives with the given bounds, by binned surface
    /// area heuristic. Leaves hold at most `leaf` primitives except at
    /// [`MAX_DEPTH`].
    pub fn build(bounds: &[Aabb], leaf: usize) -> Self {
        let count = u32::try_from(bounds.len()).expect("fewer than 2^32 primitives");
        let mut bvh = Self {
            nodes: vec![Node::zeroed()],
            order: (0..count).collect(),
        };
        if bounds.is_empty() {
            // Inverted bounds: every ray misses the root.
            bvh.nodes[0] = Node {
                min: Aabb::EMPTY.min,
                first: 0,
                max: Aabb::EMPTY.max,
                count: 0,
            };
            return bvh;
        }
        // (node, first primitive, primitive count, depth)
        let mut pending = vec![(0usize, 0usize, bounds.len(), 0u32)];
        while let Some((node, first, count, depth)) = pending.pop() {
            let range = &mut bvh.order[first..first + count];
            let all = range
                .iter()
                .fold(Aabb::EMPTY, |all, &index| all.union(bounds[index as usize]));
            let split = if count <= leaf || depth >= MAX_DEPTH {
                None
            } else {
                partition(range, bounds, all).or(Some(count / 2))
            };
            let as_u32 = |value: usize| u32::try_from(value).expect("fewer than 2^32 nodes");
            bvh.nodes[node] = match split {
                None => Node {
                    min: all.min,
                    first: as_u32(first),
                    max: all.max,
                    count: as_u32(count),
                },
                Some(left) => {
                    let children = bvh.nodes.len();
                    bvh.nodes.extend([Node::zeroed(); 2]);
                    pending.push((children, first, left, depth + 1));
                    pending.push((children + 1, first + left, count - left, depth + 1));
                    Node {
                        min: all.min,
                        first: as_u32(children),
                        max: all.max,
                        count: 0,
                    }
                }
            };
        }
        bvh
    }
}

/// Reorders `range` around the cheapest binned split and returns how many
/// primitives went left, or `None` if no split separates them.
fn partition(range: &mut [u32], bounds: &[Aabb], all: Aabb) -> Option<usize> {
    let centres = range.iter().fold(Aabb::EMPTY, |centres, &index| {
        centres.with(bounds[index as usize].centre())
    });
    let mut best: Option<(f32, usize, usize)> = None;
    for axis in 0..3 {
        let extent = centres.max[axis] - centres.min[axis];
        if extent <= 0.0 {
            continue;
        }
        let bin = |index: u32| {
            let offset = bounds[index as usize].centre()[axis] - centres.min[axis];
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let bin = (offset / extent * BINS as f32) as usize;
            bin.min(BINS - 1)
        };
        let mut bins = [(Aabb::EMPTY, 0usize); BINS];
        for &index in range.iter() {
            let slot = &mut bins[bin(index)];
            *slot = (slot.0.union(bounds[index as usize]), slot.1 + 1);
        }
        // Cost of putting bins 0..=split on the left.
        let mut right = [(0.0f32, 0usize); BINS];
        let mut sweep = (Aabb::EMPTY, 0usize);
        for split in (1..BINS).rev() {
            sweep = (sweep.0.union(bins[split].0), sweep.1 + bins[split].1);
            right[split] = (sweep.0.half_area(), sweep.1);
        }
        let mut sweep = (Aabb::EMPTY, 0usize);
        for split in 0..BINS - 1 {
            sweep = (sweep.0.union(bins[split].0), sweep.1 + bins[split].1);
            let (right_area, right_count) = right[split + 1];
            if sweep.1 == 0 || right_count == 0 {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let cost = sweep.0.half_area() * sweep.1 as f32 + right_area * right_count as f32;
            if best.is_none_or(|(least, ..)| cost < least) {
                best = Some((cost, axis, split));
            }
        }
    }
    let (cost, axis, split) = best?;
    #[allow(clippy::cast_precision_loss)]
    let leaf_cost = all.half_area() * range.len() as f32;
    // A leaf this size is cheaper to test than to split.
    if cost >= leaf_cost && range.len() <= 4 {
        return None;
    }
    let extent = centres.max[axis] - centres.min[axis];
    let mut left = 0;
    for index in 0..range.len() {
        let offset = bounds[range[index] as usize].centre()[axis] - centres.min[axis];
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bin = ((offset / extent * BINS as f32) as usize).min(BINS - 1);
        if bin <= split {
            range.swap(left, index);
            left += 1;
        }
    }
    (left > 0 && left < range.len()).then_some(left)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u32);

    impl Random {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            #[allow(clippy::cast_precision_loss)]
            let unit = (self.0 >> 8) as f32 / 16_777_216.0;
            unit
        }

        fn point(&mut self, scale: f32) -> Vec3 {
            [
                self.unit() * scale,
                self.unit() * scale,
                self.unit() * scale,
            ]
        }
    }

    fn boxes(count: usize, seed: u32) -> Vec<Aabb> {
        let mut random = Random(seed);
        (0..count)
            .map(|_| {
                let corner = random.point(100.0);
                let size = random.point(3.0);
                Aabb::of(&[corner, crate::math::add(corner, size)])
            })
            .collect()
    }

    /// Checks the structure and returns the depth of the deepest leaf.
    fn check(bvh: &Bvh, bounds: &[Aabb], leaf: usize) -> u32 {
        let mut seen = vec![false; bounds.len()];
        let mut deepest = 0;
        let mut pending = vec![(0usize, 0u32)];
        while let Some((index, depth)) = pending.pop() {
            let node = bvh.nodes[index];
            deepest = deepest.max(depth);
            if node.count == 0 {
                for child in [node.first as usize, node.first as usize + 1] {
                    let inner = bvh.nodes[child];
                    for axis in 0..3 {
                        assert!(inner.min[axis] >= node.min[axis]);
                        assert!(inner.max[axis] <= node.max[axis]);
                    }
                    pending.push((child, depth + 1));
                }
                continue;
            }
            assert!(node.count as usize <= leaf || depth == MAX_DEPTH);
            let range = node.first as usize..(node.first + node.count) as usize;
            for &primitive in &bvh.order[range] {
                let inner = bounds[primitive as usize];
                for axis in 0..3 {
                    assert!(inner.min[axis] >= node.min[axis]);
                    assert!(inner.max[axis] <= node.max[axis]);
                }
                assert!(!seen[primitive as usize], "a primitive is in two leaves");
                seen[primitive as usize] = true;
            }
        }
        assert!(seen.iter().all(|&seen| seen), "a primitive is in no leaf");
        deepest
    }

    #[test]
    fn every_primitive_is_in_exactly_one_leaf_inside_its_ancestors() {
        for (count, leaf) in [(1, 4), (2, 1), (5, 4), (1000, 4), (5000, 1)] {
            let bounds = boxes(count, 7 + u32::try_from(count).unwrap());
            let bvh = Bvh::build(&bounds, leaf);
            let depth = check(&bvh, &bounds, leaf);
            assert!(depth <= MAX_DEPTH);
        }
    }

    #[test]
    fn identical_primitives_still_split_down_to_the_leaf_size() {
        let bounds = vec![Aabb::of(&[[0.0; 3], [1.0; 3]]); 100];
        let bvh = Bvh::build(&bounds, 4);
        assert!(check(&bvh, &bounds, 4) <= 7);
    }

    #[test]
    fn a_long_row_stays_within_the_depth_the_kernels_can_walk() {
        // Sizes that grow geometrically make the heuristic peel one box at a
        // time, which is the deepest tree it can produce.
        let bounds: Vec<Aabb> = (0..200)
            .map(|index| {
                let start = 1.5f32.powi(index);
                Aabb::of(&[[start, 0.0, 0.0], [start * 1.4, 1.0, 1.0]])
            })
            .collect();
        let bvh = Bvh::build(&bounds, 1);
        assert_eq!(check(&bvh, &bounds, 1), MAX_DEPTH);
    }

    #[test]
    fn a_box_that_holds_nothing_on_one_axis_has_no_area() {
        use crate::math::Transform;
        // The instance bounds of the scene tree are the corners of a mesh box
        // moved by the instance transform, which nothing checks for finite
        // values. When every corner comes out NaN on one axis, `f32::min` and
        // `max` skip it, so that axis stays at `EMPTY`'s inverted values while
        // the other two hold the instance.
        let cases = [
            // What the scene builds for `Light::area([0.0, f32::NAN, 0.0],
            // [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], _)` over the unit square.
            (
                Transform([
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, f32::NAN],
                    [0.0, 1.0, 0.0, 0.0],
                ]),
                Aabb::of(&[[0.0; 3], [1.0, 1.0, 0.0]]),
            ),
            // Finite and invertible, but both products of the height
            // overflow, with opposite signs, at every corner of a finite mesh.
            (
                Transform([
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0e30, -1.0e30, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ]),
                Aabb::of(&[[1.0e9, 1.0e9, 0.0], [2.0e9, 2.0e9, 1.0]]),
            ),
        ];
        for (transform, mesh) in cases {
            assert!(transform.inverse().is_some());
            let corners: Vec<Vec3> = (0..8)
                .map(|corner| {
                    transform.point([0, 1, 2].map(|axis| {
                        if corner >> axis & 1 == 0 {
                            mesh.min[axis]
                        } else {
                            mesh.max[axis]
                        }
                    }))
                })
                .collect();
            assert!(corners.iter().all(|corner| corner[1].is_nan()));
            let bounds = Aabb::of(&corners);
            assert!(bounds.max[0] >= bounds.min[0], "{bounds:?}");
            assert!(bounds.max[1] < bounds.min[1], "{bounds:?}");
            // A cost below zero would make the split heuristic prefer any
            // split that leaves this box alone on one side.
            assert_eq!(bounds.half_area(), 0.0, "{bounds:?}");
        }
    }

    #[test]
    fn an_empty_tree_has_a_root_no_ray_can_hit() {
        let bvh = Bvh::build(&[], 4);
        assert_eq!(bvh.nodes.len(), 1);
        assert!(bvh.nodes[0].min[0] > bvh.nodes[0].max[0]);
    }
}
