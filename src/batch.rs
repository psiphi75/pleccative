//! Operations on whole slices of pleccative numbers.
//!
//! With the `simd` feature, some of these use SIMD, but only where it
//! measured faster than the plain loop (AVX2, 1M elements):
//!
//! | operation | SIMD for | speed-up |
//! |---|---|---|
//! | [`product`] | `u8`–`u64`, `i8`–`i64`, `f32`, `f64` | 3–11× |
//! | [`add`] | `u16`, `u32`, `i16`, `i32`, `f32`, `f64` | 1.8–3× |
//! | [`mul`] | none: the compiler already vectorises the loop | — |
//!
//! Everything else uses the plain loop. The results are the same either way.
//!
//! There is no batch `sum`. Pleccative addition is not associative, so the
//! order of a sum matters: `(+1 + -1) + |1 = |1`, but `+1 + (-1 + |1) = +1`.
//! A SIMD reduction would reorder the additions and give a different answer.
//! Multiplication is associative and commutative, so [`product`] is safe.
//!
//! **Overflow** behaves like the scalar operators: debug builds panic and
//! release builds wrap. For [`product`], the SIMD path multiplies in a
//! different order than a left-to-right fold, so in rare cases (a zero after
//! values whose product overflows) it can overflow where the fold would not.
//! For float magnitudes, the SIMD [`product`] can also round differently
//! from a left-to-right fold, because float multiplication rounds at each step.

use crate::{Magnitude, Pleccative};

/// Sets `out[i] = a[i] + b[i]` for every `i`.
///
/// # Panics
/// If the three slices do not all have the same length.
pub fn add<M: Magnitude>(a: &[Pleccative<M>], b: &[Pleccative<M>], out: &mut [Pleccative<M>]) {
    check_lengths(a.len(), b.len(), out.len());
    M::add_batch(a, b, out);
}

/// Sets `out[i] = a[i] * b[i]` for every `i`.
///
/// # Panics
/// If the three slices do not all have the same length.
pub fn mul<M: Magnitude>(a: &[Pleccative<M>], b: &[Pleccative<M>], out: &mut [Pleccative<M>]) {
    check_lengths(a.len(), b.len(), out.len());
    M::mul_batch(a, b, out);
}

/// The product of all the numbers in `xs`; `+1` for an empty slice.
pub fn product<M: Magnitude>(xs: &[Pleccative<M>]) -> Pleccative<M> {
    M::product_batch(xs)
}

fn check_lengths(a: usize, b: usize, out: usize) {
    assert!(
        a == b && b == out,
        "batch slices must have the same length (got {a}, {b} and {out})"
    );
}

pub(crate) fn scalar_add<M: Magnitude>(
    a: &[Pleccative<M>],
    b: &[Pleccative<M>],
    out: &mut [Pleccative<M>],
) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = x + y;
    }
}

pub(crate) fn scalar_mul<M: Magnitude>(
    a: &[Pleccative<M>],
    b: &[Pleccative<M>],
    out: &mut [Pleccative<M>],
) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = x * y;
    }
}

pub(crate) fn scalar_product<M: Magnitude>(xs: &[Pleccative<M>]) -> Pleccative<M> {
    xs.iter().fold(Pleccative::one(), |acc, &x| acc * x)
}

/// SIMD kernels, one module per magnitude type.
///
/// Each lane holds a sign (as its index 0, 1 or 2, stored in the magnitude's
/// type) and a magnitude. The kernels are branch-free:
///
/// * add: `mag = same sign ? ma + mb : max - min`, and the sign is the sign
///   of the larger magnitude (`ma >= mb ? sa : sb`; when the signs match this
///   is the same either way). Any lane with zero magnitude gets sign `+`.
/// * product: each lane keeps a running product (signs add mod 3, magnitudes
///   multiply), then the lanes are combined with the scalar operator.
///
/// Only the kernels that benchmarked faster than the scalar loop exist (see
/// the module docs); `src/magnitude.rs` routes the same list of operations
/// here, and the compiler rejects a mismatch.
#[cfg(feature = "simd")]
pub(crate) mod simd {
    /// Adds or multiplies two integer or float vectors. For integers, debug
    /// builds panic if a lane that is used overflows.
    macro_rules! op {
        // Addition: only the lanes in `used` (those whose signs match) count.
        (int, add, $a:expr, $b:expr, $used:expr, $zero:expr) => {{
            let (r, overflow) = $a.overflowing_add($b);
            debug_assert!((overflow & $used) == $zero, "pleccative magnitude overflow");
            r
        }};
        (int, mul, $a:expr, $b:expr, $zero:expr) => {{
            let (r, overflow) = $a.overflowing_mul($b);
            debug_assert!(overflow == $zero, "pleccative magnitude overflow");
            r
        }};
        (float, add, $a:expr, $b:expr, $used:expr, $zero:expr) => {
            $a + $b
        };
        (float, mul, $a:expr, $b:expr, $zero:expr) => {
            $a * $b
        };
    }

    /// One kernel function, `add` or `product`, for one vector type.
    macro_rules! kernel {
        (add, $t:ty, $v:ident, $class:ident) => {
            pub(crate) fn add(a: &[P], b: &[P], out: &mut [P]) {
                let mut ca = a.chunks_exact(N);
                let mut cb = b.chunks_exact(N);
                let mut co = out.chunks_exact_mut(N);
                for ((x, y), o) in (&mut ca).zip(&mut cb).zip(&mut co) {
                    let (sa, ma) = load(x);
                    let (sb, mb) = load(y);
                    let same = sa.simd_eq(sb);
                    let sum = op!($class, add, ma, mb, same, $v::ZERO);
                    let diff = ma.max(mb) - ma.min(mb);
                    let m = same.select(sum, diff);
                    let s = ma.simd_ge(mb).select(sa, sb);
                    // Canonicalise zero to `+0`, then write the lanes back.
                    let s = m.simd_eq($v::ZERO).select($v::ZERO, s).to_array();
                    let m = m.to_array();
                    for i in 0..N {
                        o[i] = P::from_parts(Sign::from_index(s[i] as u8), m[i]);
                    }
                }
                crate::batch::scalar_add(ca.remainder(), cb.remainder(), co.into_remainder());
            }
        };
        (product, $t:ty, $v:ident, $class:ident) => {
            pub(crate) fn product(xs: &[P]) -> P {
                let three = $v::splat(3 as $t);
                let mut chunks = xs.chunks_exact(N);
                let mut acc_s = $v::ZERO;
                let mut acc_m = $v::splat(1 as $t);
                for c in &mut chunks {
                    let (s, m) = load(c);
                    let s = acc_s + s;
                    acc_s = s.simd_ge(three).select(s - three, s);
                    acc_m = op!($class, mul, acc_m, m, $v::ZERO);
                }
                let (s, m) = (acc_s.to_array(), acc_m.to_array());
                let lanes = (0..N).fold(P::one(), |acc, i| {
                    acc * P::new(Sign::from_index(s[i] as u8), m[i])
                });
                lanes * crate::batch::scalar_product(chunks.remainder())
            }
        };
    }

    macro_rules! kernels {
        ($($k:ident: $t:ty, $v:ident, $n:literal, $class:ident [$($op:ident),*];)*) => {$(
            #[allow(clippy::needless_range_loop, clippy::assign_op_pattern)]
            pub(crate) mod $k {
                use crate::{Pleccative, Sign};
                use wide::$v;

                type P = Pleccative<$t>;
                const N: usize = $n;

                /// Splits `N` numbers into a vector of sign indices and a
                /// vector of magnitudes.
                #[inline(always)]
                fn load(xs: &[P]) -> ($v, $v) {
                    let mut s = [0 as $t; N];
                    let mut m = [0 as $t; N];
                    for i in 0..N {
                        s[i] = xs[i].sign().index() as $t;
                        m[i] = xs[i].magnitude();
                    }
                    ($v::from_array(s), $v::from_array(m))
                }

                $(kernel!($op, $t, $v, $class);)*
            }
        )*};
    }

    // Which operations use SIMD, per type, from `benches/batch.rs` on AVX2
    // (1M elements, against the plain scalar loop):
    // * product: 3-11x faster for every type.
    // * add: 1.8-3x faster for 16- and 32-bit integers and floats. Slower for
    //   u8 (LLVM already vectorises that loop) and no gain for u64.
    // * mul: slower for every type; LLVM already vectorises the scalar loop.
    // i8 and i16 were not benchmarked and follow u8 and u16.
    kernels! {
        k_u8: u8, u8x32, 32, int [product];
        k_u16: u16, u16x16, 16, int [add, product];
        k_u32: u32, u32x8, 8, int [add, product];
        k_u64: u64, u64x4, 4, int [product];
        k_i8: i8, i8x32, 32, int [product];
        k_i16: i16, i16x16, 16, int [add, product];
        k_i32: i32, i32x8, 8, int [add, product];
        k_i64: i64, i64x4, 4, int [product];
        k_f32: f32, f32x8, 8, float [add, product];
        k_f64: f64, f64x4, 4, float [add, product];
    }
}
