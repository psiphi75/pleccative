use pleccative::{Sign, Magnitude, PleccError, PleccInt, PleccReal, Pleccative, solve_int};
use proptest::prelude::*;

fn p(s: &str) -> PleccInt {
    s.parse().unwrap()
}

fn poly<M: Magnitude>(x: Pleccative<M>) -> Pleccative<M> {
    let minus_two = Pleccative::new(Sign::Minus, M::one() + M::one());
    (x * x + minus_two * x) + Pleccative::one()
}

#[test]
fn sign_multiplication_table() {
    use Sign::*;
    let table = [
        [Plus, Minus, Bar],
        [Minus, Bar, Plus],
        [Bar, Plus, Minus],
    ];
    for (a, row) in Sign::ALL.iter().zip(table) {
        for (b, expected) in Sign::ALL.iter().zip(row) {
            assert_eq!(*a * *b, expected, "{a} × {b}");
        }
    }
}

#[test]
fn minus_one_has_order_three() {
    let m1 = p("-1");
    assert_eq!(m1 * m1, p("|1"));
    assert_eq!(m1.pow(3), PleccInt::one());
}

#[test]
fn addition_rules() {
    assert_eq!(p("-2") + p("-3"), p("-5"));
    assert_eq!(p("+5") + p("|3"), p("+2"));
    assert_eq!(p("+3") + p("|5"), p("|2"));
    assert_eq!(p("+1") + p("-1"), PleccInt::zero());
    assert_eq!(p("-1") + p("|1"), PleccInt::zero());
}

#[test]
fn zero_is_canonical() {
    assert_eq!(PleccInt::new(Sign::Bar, 0), PleccInt::zero());
    assert_eq!(PleccInt::new(Sign::Minus, 0).sign(), Sign::Plus);
    assert_eq!(p("-1") * p("+0"), PleccInt::zero());
    assert_eq!(p("|0").to_string(), "+0");
}

#[test]
fn addition_is_not_associative() {
    let (a, b, c) = (p("+1"), p("-1"), p("|1"));
    assert_eq!((a + b) + c, p("|1"));
    assert_eq!(a + (b + c), p("+1"));
}

#[test]
fn additive_inverses() {
    let [x, y] = p("-4").additive_inverses();
    assert_eq!([x, y], [p("|4"), p("+4")]);
    assert_eq!(p("-4") + x, PleccInt::zero());
    assert_eq!(p("-4") + y, PleccInt::zero());
}

#[test]
fn polynomial_worked_examples() {
    assert_eq!(poly(p("+1")), p("+0"));
    assert_eq!(poly(p("-1")), p("|2"));
    assert_eq!(poly(p("|1")), p("+2"));
    assert_eq!(solve_int(poly, 1000).collect::<Vec<_>>(), vec![p("+1")]);
}

#[test]
fn polynomial_real_root() {
    let x = PleccReal::new(Sign::Bar, 1.0 + 2f64.sqrt());
    assert!(poly(x).magnitude() < 1e-9, "f({x}) = {}", poly(x));
}

#[test]
fn sqrt_is_unique_root() {
    for k in Sign::ALL {
        for n in 1..=20u64 {
            let x = PleccInt::new(k, n * n);
            let r = x.sqrt().unwrap();
            assert_eq!(r * r, x);
            let roots: Vec<_> = Sign::ALL
                .iter()
                .map(|&j| PleccInt::new(j, n))
                .filter(|&c| c * c == x)
                .collect();
            assert_eq!(roots, vec![r]);
        }
    }
    assert_eq!(p("|5").sqrt(), None);
}

#[test]
fn parse_errors() {
    assert_eq!("".parse::<PleccInt>(), Err(PleccError::Empty));
    assert_eq!("x3".parse::<PleccInt>(), Err(PleccError::BadSign('x')));
    assert_eq!("+".parse::<PleccInt>(), Err(PleccError::BadMagnitude));
    assert_eq!(
        PleccReal::try_new(Sign::Bar, -1.0),
        Err(PleccError::InvalidMagnitude)
    );
    assert_eq!(
        PleccReal::try_new(Sign::Bar, f64::NAN),
        Err(PleccError::InvalidMagnitude)
    );
    assert_eq!("|2.5".parse::<PleccReal>().unwrap().to_string(), "|2.5");
}

fn plecc() -> impl Strategy<Value = PleccInt> {
    (0u8..3, 0u64..200).prop_map(|(k, m)| PleccInt::new(Sign::from_index(k), m))
}

proptest! {
    #[test]
    fn add_commutes(a in plecc(), b in plecc()) {
        prop_assert_eq!(a + b, b + a);
    }

    #[test]
    fn mul_commutes(a in plecc(), b in plecc()) {
        prop_assert_eq!(a * b, b * a);
    }

    #[test]
    fn mul_associates(a in plecc(), b in plecc(), c in plecc()) {
        prop_assert_eq!((a * b) * c, a * (b * c));
    }

    #[test]
    fn identities(a in plecc()) {
        prop_assert_eq!(a + PleccInt::zero(), a);
        prop_assert_eq!(a * PleccInt::one(), a);
    }

    #[test]
    fn distributes(a in plecc(), b in plecc(), c in plecc()) {
        prop_assert_eq!(a * (b + c), a * b + a * c);
    }

    #[test]
    fn associates_when_two_signs_match(a in plecc(), b in plecc(), c in plecc()) {
        let signs = [a.sign(), b.sign(), c.sign()];
        prop_assume!(signs[0] == signs[1] || signs[1] == signs[2] || signs[0] == signs[2]);
        prop_assert_eq!((a + b) + c, a + (b + c));
    }

    #[test]
    fn display_round_trips(a in plecc()) {
        prop_assert_eq!(a.to_string().parse::<PleccInt>().unwrap(), a);
    }
}

#[test]
fn other_magnitude_types() {
    fn check<M: Magnitude>(two: M, three: M) {
        let a = Pleccative::new(Sign::Minus, three);
        let b = Pleccative::new(Sign::Bar, two);
        assert_eq!((a + b).sign(), Sign::Minus);
        assert_eq!((a * a).sign(), Sign::Bar);
        assert_eq!(a.pow(3).sign(), Sign::Plus);
    }
    check(2u8, 3u8);
    check(2u16, 3u16);
    check(2u32, 3u32);
    check(2u128, 3u128);
    check(2usize, 3usize);
    check(2i8, 3i8);
    check(2i32, 3i32);
    check(2i64, 3i64);
    check(2isize, 3isize);
    check(2.0f32, 3.0f32);

    let x: Pleccative<u32> = "-7".parse().unwrap();
    assert_eq!(x + "|3".parse().unwrap(), "-4".parse().unwrap());
    assert_eq!("|9".parse::<Pleccative<i32>>().unwrap().sqrt().unwrap().to_string(), "-3");
}

#[test]
fn signed_magnitudes_must_be_non_negative() {
    assert_eq!(Pleccative::try_new(Sign::Plus, -1i32), Err(PleccError::InvalidMagnitude));
    assert_eq!(Pleccative::try_new(Sign::Plus, -0.5f32), Err(PleccError::InvalidMagnitude));
    assert_eq!((-4i64).sqrt_exact(), None);
}

#[test]
#[cfg(any(feature = "std", feature = "libm"))]
fn float_sqrt() {
    let r = "|6.25".parse::<PleccReal>().unwrap().sqrt().unwrap();
    assert_eq!(r.to_string(), "-2.5");
    assert_eq!(Pleccative::new(Sign::Minus, 9.0f32).sqrt().unwrap().to_string(), "|3");
}

#[test]
#[cfg(not(any(feature = "std", feature = "libm")))]
fn float_sqrt_needs_std_or_libm() {
    assert_eq!("|6.25".parse::<PleccReal>().unwrap().sqrt(), None);
}
