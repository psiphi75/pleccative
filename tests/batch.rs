//! The batch operations must give exactly the same results as the scalar
//! operators. Run with and without `--features simd`; with it, this checks
//! the SIMD kernels against the scalar code, including the tails that don't
//! fill a whole vector.

use pleccative::{Magnitude, Pleccative, Sign, batch};
use proptest::prelude::*;

fn check_add_mul<M: Magnitude>(a: &[Pleccative<M>], b: &[Pleccative<M>]) {
    let mut out = vec![Pleccative::zero(); a.len()];
    batch::add(a, b, &mut out);
    for i in 0..a.len() {
        assert_eq!(out[i], a[i] + b[i], "add at {i}: {} + {}", a[i], b[i]);
    }
    batch::mul(a, b, &mut out);
    for i in 0..a.len() {
        assert_eq!(out[i], a[i] * b[i], "mul at {i}: {} * {}", a[i], b[i]);
    }
}

fn check_product<M: Magnitude>(xs: &[Pleccative<M>]) {
    let expected = xs.iter().fold(Pleccative::one(), |acc, &x| acc * x);
    assert_eq!(batch::product(xs), expected);
}

/// Pairs of equal-length vectors of pleccatives with magnitudes below `max`.
macro_rules! pairs {
    ($t:ty, $max:expr) => {
        (0usize..100).prop_flat_map(|n| {
            let one = (0u8..3, 0..$max)
                .prop_map(|(s, m)| Pleccative::<$t>::new(Sign::from_index(s), m as $t));
            (
                proptest::collection::vec(one.clone(), n),
                proptest::collection::vec(one, n),
            )
        })
    };
}

/// Vectors whose magnitudes are 0 or 1, so products never overflow and are
/// exact for floats; this still exercises every sign combination.
macro_rules! unit_vecs {
    ($t:ty) => {
        proptest::collection::vec(
            (0u8..3, 0u8..2)
                .prop_map(|(s, m)| Pleccative::<$t>::new(Sign::from_index(s), m as $t)),
            0..100,
        )
    };
}

macro_rules! batch_tests {
    ($($name:ident: $t:ty, $max:expr;)*) => {$(
        mod $name {
            use super::*;

            proptest! {
                #[test]
                fn add_mul_match_scalar((a, b) in pairs!($t, $max)) {
                    check_add_mul(&a, &b);
                }

                #[test]
                fn product_matches_scalar(xs in unit_vecs!($t)) {
                    check_product(&xs);
                }
            }
        }
    )*};
}

// Magnitude limits keep `a * b` from overflowing.
batch_tests! {
    u8_: u8, 16u8;
    u16_: u16, 256u16;
    u32_: u32, 1000u32;
    u64_: u64, 1000u64;
    u128_: u128, 1000u128;
    usize_: usize, 1000usize;
    i8_: i8, 12i8;
    i16_: i16, 180i16;
    i32_: i32, 1000i32;
    i64_: i64, 1000i64;
    f32_: f32, 1000u16;
    f64_: f64, 1000u16;
}

#[test]
fn product_with_larger_magnitudes() {
    let mut xs = vec![Pleccative::<u64>::one(); 41];
    xs[0] = "-2".parse().unwrap();
    xs[5] = "|3".parse().unwrap();
    xs[17] = "|5".parse().unwrap();
    xs[40] = "-7".parse().unwrap();
    // Signs: - · | · | · - = index 1+2+2+1 = 6 ≡ 0, so `+`.
    assert_eq!(batch::product(&xs).to_string(), "+210");
    check_product(&xs);
}

#[test]
fn product_of_empty_slice_is_one() {
    assert_eq!(batch::product::<u32>(&[]), Pleccative::one());
}

#[test]
#[should_panic(expected = "same length")]
fn mismatched_lengths_panic() {
    let a = [Pleccative::<u32>::one(); 3];
    let mut out = [Pleccative::<u32>::zero(); 2];
    batch::add(&a, &a, &mut out);
}

/// Lanes with different signs subtract, so `60000 + 30000` overflowing in
/// the unused "same sign" path must not count as an overflow. (`u16` addition
/// uses SIMD with the `simd` feature.)
#[test]
fn large_magnitudes_with_different_signs_do_not_overflow() {
    let a = vec![Pleccative::<u16>::new(Sign::Plus, 60000); 40];
    let b = vec![Pleccative::<u16>::new(Sign::Minus, 30000); 40];
    let mut out = vec![Pleccative::<u16>::zero(); 40];
    batch::add(&a, &b, &mut out);
    assert!(out.iter().all(|x| x.to_string() == "+30000"));
}

#[test]
#[cfg(debug_assertions)]
#[should_panic]
fn overflow_panics_in_debug() {
    let a = vec![Pleccative::<u8>::new(Sign::Plus, 16); 40];
    let mut out = vec![Pleccative::<u8>::zero(); 40];
    batch::mul(&a, &a, &mut out);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic]
fn product_overflow_panics_in_debug() {
    // Each of the 8 SIMD lanes multiplies 5 values of 2^16, which overflows.
    let xs = vec![Pleccative::<u32>::new(Sign::Plus, 1 << 16); 40];
    batch::product(&xs);
}
