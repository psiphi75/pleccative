//! The post's worked example: f(x) = (x·x + (-2)·x) + (+1).

use pleccative::{Sign, Magnitude, Pleccative, solve_int};

fn f<M: Magnitude>(x: Pleccative<M>) -> Pleccative<M> {
    let minus_two = Pleccative::new(Sign::Minus, M::one() + M::one());
    (x * x + minus_two * x) + Pleccative::one()
}

fn main() {
    println!("f(x) = (x·x + (-2)·x) + (+1)\n");

    for s in ["+1", "-1", "|1", "+0", "|3"] {
        let x: pleccative::PleccInt = s.parse().unwrap();
        println!("f({x}) = {}", f(x));
    }

    let roots: Vec<_> = solve_int(f, 1000).collect();
    let shown: Vec<String> = roots.iter().map(ToString::to_string).collect();
    println!("\nInteger roots with magnitude ≤ 1000: {}", shown.join(", "));

    let x = Pleccative::new(Sign::Bar, 1.0 + 2f64.sqrt());
    println!("\nReal root: f({x}) = {}", f(x));
}
