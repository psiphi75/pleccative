use crate::{Sign, PleccInt};

/// Finds every `x` with magnitude at most `max_mag` such that `f(x) == +0`.
///
/// This is the post's guess-and-check method. Addition is not associative,
/// so rearranging an equation can add spurious solutions; checking every
/// candidate directly avoids that.
pub fn solve_int(f: impl Fn(PleccInt) -> PleccInt, max_mag: u64) -> impl Iterator<Item = PleccInt> {
    let candidates = core::iter::once(PleccInt::zero()).chain(
        (1..=max_mag).flat_map(|m| Sign::ALL.into_iter().map(move |k| PleccInt::new(k, m))),
    );
    candidates.filter(move |&x| f(x).is_zero())
}
