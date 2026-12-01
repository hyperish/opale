//! The small amount of vector math the engine needs on the CPU.

/// A point or direction.
pub type Vec3 = [f32; 3];

pub(crate) fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub(crate) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(crate) fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(crate) fn length(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

pub(crate) fn normalize(a: Vec3) -> Vec3 {
    let length = length(a);
    if length > 0.0 {
        scale(a, 1.0 / length)
    } else {
        a
    }
}

pub(crate) fn min(a: Vec3, b: Vec3) -> Vec3 {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

pub(crate) fn max(a: Vec3, b: Vec3) -> Vec3 {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

/// An affine transform from object space to world space.
///
/// The three rows are the rows of a 3×4 matrix: a point `p` maps to
/// `rows[i][0..3] · p + rows[i][3]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform(pub [[f32; 4]; 3]);

impl Default for Transform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform {
    /// Leaves every point where it is.
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]);

    /// Moves every point by `offset`.
    #[must_use]
    pub const fn translation(offset: Vec3) -> Self {
        Self([
            [1.0, 0.0, 0.0, offset[0]],
            [0.0, 1.0, 0.0, offset[1]],
            [0.0, 0.0, 1.0, offset[2]],
        ])
    }

    /// Scales each axis by the matching factor.
    #[must_use]
    pub const fn scaling(factors: Vec3) -> Self {
        Self([
            [factors[0], 0.0, 0.0, 0.0],
            [0.0, factors[1], 0.0, 0.0],
            [0.0, 0.0, factors[2], 0.0],
        ])
    }

    /// Rotates by `radians` around the unit vector `axis`, counterclockwise
    /// when the axis points at the viewer.
    #[must_use]
    pub fn rotation(axis: Vec3, radians: f32) -> Self {
        let [x, y, z] = normalize(axis);
        let (sin, cos) = radians.sin_cos();
        let t = 1.0 - cos;
        Self([
            [
                t * x * x + cos,
                t * x * y - sin * z,
                t * x * z + sin * y,
                0.0,
            ],
            [
                t * x * y + sin * z,
                t * y * y + cos,
                t * y * z - sin * x,
                0.0,
            ],
            [
                t * x * z - sin * y,
                t * y * z + sin * x,
                t * z * z + cos,
                0.0,
            ],
        ])
    }

    /// The transform that applies `self` first and `next` after it.
    #[must_use]
    pub fn then(self, next: Self) -> Self {
        let (a, b) = (next.0, self.0);
        let mut rows = [[0.0; 4]; 3];
        for (row, a) in rows.iter_mut().zip(a) {
            for (column, value) in row.iter_mut().enumerate() {
                *value = a[0] * b[0][column] + a[1] * b[1][column] + a[2] * b[2][column];
            }
            row[3] += a[3];
        }
        Self(rows)
    }

    /// Where the transform puts `point`.
    #[must_use]
    pub fn point(self, point: Vec3) -> Vec3 {
        let row = |row: [f32; 4]| dot([row[0], row[1], row[2]], point) + row[3];
        [row(self.0[0]), row(self.0[1]), row(self.0[2])]
    }

    /// The transform that undoes this one, or `None` if it flattens space.
    #[must_use]
    pub fn inverse(self) -> Option<Self> {
        let m = self.0;
        let column = |index: usize| [m[0][index], m[1][index], m[2][index]];
        let (a, b, c) = (column(0), column(1), column(2));
        let determinant = dot(a, cross(b, c));
        if determinant.abs() < f32::MIN_POSITIVE {
            return None;
        }
        let inverse = 1.0 / determinant;
        let rows = [
            scale(cross(b, c), inverse),
            scale(cross(c, a), inverse),
            scale(cross(a, b), inverse),
        ];
        let offset = column(3);
        Some(Self(
            rows.map(|row| [row[0], row[1], row[2], -dot(row, offset)]),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        length(sub(a, b)) < 1e-5
    }

    #[test]
    fn then_applies_the_left_transform_first() {
        let moved =
            Transform::scaling([2.0, 2.0, 2.0]).then(Transform::translation([1.0, 0.0, 0.0]));
        assert!(close(moved.point([1.0, 1.0, 1.0]), [3.0, 2.0, 2.0]));
    }

    #[test]
    fn rotation_is_counterclockwise_around_the_axis() {
        let quarter = Transform::rotation([0.0, 0.0, 1.0], core::f32::consts::FRAC_PI_2);
        assert!(close(quarter.point([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]));
    }

    #[test]
    fn the_inverse_undoes_a_transform_and_rejects_a_flat_one() {
        let transform = Transform::rotation([1.0, 2.0, 3.0], 0.7)
            .then(Transform::scaling([2.0, 0.5, 3.0]))
            .then(Transform::translation([4.0, -5.0, 6.0]));
        let back = transform.inverse().expect("the transform keeps volume");
        let point = [0.3, -1.2, 2.5];
        assert!(close(back.point(transform.point(point)), point));
        assert_eq!(Transform::scaling([1.0, 0.0, 1.0]).inverse(), None);
    }
}
