//! Pleccative numbers, following the rules in Hastings' LessWrong post
//! ["Let's do the pleccatives"](https://www.lesswrong.com/posts/eSy2u8CHaXKtRaQXH/lets-do-the-pleccatives).
//!
//! A pleccative number is a [`Sign`] (`+`, `-` or `|`) and a non-negative
//! magnitude, written like `+3`, `-1` or `|2`.
//!
//! * **Multiplication:** signs combine as the group Z/3 (`-·- = |`,
//!   `-·| = +`, `|·| = -`) and magnitudes multiply. It is associative and
//!   commutative, with identity `+1`.
//! * **Addition:** with the same sign, magnitudes add. With different signs,
//!   the larger magnitude's sign wins and the magnitudes subtract. Equal
//!   magnitudes cancel to `+0`. Addition is commutative but **not
//!   associative**: `(+1 + -1) + |1 = |1`, while `+1 + (-1 + |1) = +1`.
//!   It is associative when two of the three terms share a sign.
//! * Multiplication distributes over addition.
//!
//! The post leaves three points open. This crate chooses:
//!
//! * **Zero:** any zero magnitude is stored as `+0`, so `+0` is the single
//!   additive identity.
//! * **Negation:** each nonzero number has two additive inverses, so there
//!   is no `Neg` or `Sub`. Use [`Pleccative::additive_inverses`].
//! * **Order:** none is defined.
//!
//! ```
//! use pleccative::{Sign, PleccInt};
//!
//! let m1: PleccInt = "-1".parse().unwrap();
//! assert_eq!(m1 * m1, PleccInt::new(Sign::Bar, 1));
//! assert_eq!((m1 * m1 * m1).to_string(), "+1");
//! ```
//!
//! # Batch operations
//!
//! [`batch::add`], [`batch::mul`] and [`batch::product`] work on whole
//! slices at once. There is no batch sum, because addition is not associative.
//!
//! # Features
//!
//! The crate is `#![no_std]` and never allocates.
//!
//! * `std` (on by default): float magnitudes use the standard library for
//!   [`Magnitude::sqrt_exact`].
//! * `libm` (off): float square roots without `std`, through the `libm` crate.
//!   With neither `std` nor `libm`, float square roots return `None`. Integer
//!   square roots always work.
//! * `simd` (off): [`batch::product`] and, for 16/32-bit and float
//!   magnitudes, [`batch::add`] use SIMD via the `wide` crate; see [`batch`]
//!   for the measured speed-ups. `wide` picks its instructions at compile
//!   time, so on x86 build with AVX2 enabled (for example
//!   `RUSTFLAGS="-C target-cpu=native"`) to get the full speed-up.

#![no_std]

#[cfg(feature = "std")]
extern crate std;

// Run the README's code examples as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod batch;
mod sign;
mod magnitude;
mod number;
mod solve;

pub use sign::Sign;
pub use magnitude::Magnitude;
pub use number::{PleccError, PleccInt, PleccReal, Pleccative};
pub use solve::solve_int;
