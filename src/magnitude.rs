use core::fmt;
use core::ops::{Add, Mul, Sub};
use core::str::FromStr;

use crate::Pleccative;

/// A non-negative quantity usable as the magnitude of a pleccative number.
///
/// Implemented for every built-in integer and float type, so `Pleccative<u32>`,
/// `Pleccative<i64>` and `Pleccative<f32>` all work. For signed types and
/// floats, only non-negative values (and not NaN) are valid magnitudes.
pub trait Magnitude:
    Copy
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + fmt::Debug
    + fmt::Display
    + FromStr
{
    fn zero() -> Self;
    fn one() -> Self;

    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }

    /// Whether this is a valid magnitude (non-negative, and not NaN).
    fn is_valid(&self) -> bool {
        *self >= Self::zero()
    }

    /// The exact square root, if one exists in this magnitude type.
    ///
    /// For floats this needs the `std` or `libm` feature; with neither it
    /// returns `None`.
    fn sqrt_exact(self) -> Option<Self>;

    // Batch kernels behind `crate::batch`. The scalar defaults are replaced by
    // SIMD versions for some types when the `simd` feature is on. Callers have
    // already checked that the slice lengths match.

    #[doc(hidden)]
    fn add_batch(a: &[Pleccative<Self>], b: &[Pleccative<Self>], out: &mut [Pleccative<Self>]) {
        crate::batch::scalar_add(a, b, out);
    }

    #[doc(hidden)]
    fn mul_batch(a: &[Pleccative<Self>], b: &[Pleccative<Self>], out: &mut [Pleccative<Self>]) {
        crate::batch::scalar_mul(a, b, out);
    }

    #[doc(hidden)]
    fn product_batch(xs: &[Pleccative<Self>]) -> Pleccative<Self> {
        crate::batch::scalar_product(xs)
    }
}

/// Inside a `Magnitude` impl: with the `simd` feature, send the listed
/// operations (`add`, `product`) to the SIMD kernels in module `$k`.
macro_rules! simd_batch_methods {
    ($k:ident [$($op:ident),*]) => {
        $(simd_batch_method!($k, $op);)*
    };
}

macro_rules! simd_batch_method {
    ($k:ident, add) => {
        #[cfg(feature = "simd")]
        fn add_batch(a: &[Pleccative<Self>], b: &[Pleccative<Self>], out: &mut [Pleccative<Self>]) {
            crate::batch::simd::$k::add(a, b, out);
        }
    };
    ($k:ident, product) => {
        #[cfg(feature = "simd")]
        fn product_batch(xs: &[Pleccative<Self>]) -> Pleccative<Self> {
            crate::batch::simd::$k::product(xs)
        }
    };
}

macro_rules! impl_int_magnitude {
    ($($t:ty $(=> $k:ident [$($op:ident),*])?),*) => {$(
        impl Magnitude for $t {
            fn zero() -> Self {
                0
            }

            fn one() -> Self {
                1
            }

            fn sqrt_exact(self) -> Option<Self> {
                if !self.is_valid() {
                    return None;
                }
                let r = self.isqrt();
                (r * r == self).then_some(r)
            }

            $(simd_batch_methods!($k [$($op),*]);)?
        }
    )*};
}

macro_rules! impl_float_magnitude {
    ($($t:ty => $k:ident [$($op:ident),*], $libm_sqrt:ident),*) => {$(
        impl Magnitude for $t {
            fn zero() -> Self {
                0.0
            }

            fn one() -> Self {
                1.0
            }

            #[allow(clippy::let_and_return)]
            fn sqrt_exact(self) -> Option<Self> {
                if !self.is_valid() {
                    return None;
                }
                #[cfg(feature = "std")]
                let root = Some(self.sqrt());
                #[cfg(all(not(feature = "std"), feature = "libm"))]
                let root = Some(libm::$libm_sqrt(self));
                #[cfg(not(any(feature = "std", feature = "libm")))]
                let root = None;
                root
            }

            simd_batch_methods!($k [$($op),*]);
        }
    )*};
}

// The operation lists match the kernels in `crate::batch::simd`, which
// explains the choice.
impl_int_magnitude!(
    u8 => k_u8 [product],
    u16 => k_u16 [add, product],
    u32 => k_u32 [add, product],
    u64 => k_u64 [product],
    i8 => k_i8 [product],
    i16 => k_i16 [add, product],
    i32 => k_i32 [add, product],
    i64 => k_i64 [product],
    u128, usize, i128, isize
);
impl_float_magnitude!(
    f32 => k_f32 [add, product], sqrtf,
    f64 => k_f64 [add, product], sqrt
);
