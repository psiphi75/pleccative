# pleccative

A Rust library for **pleccative numbers**, following the rules worked out in the LessWrong post ["Let's do the pleccatives"](https://www.lesswrong.com/posts/eSy2u8CHaXKtRaQXH/lets-do-the-pleccatives).

Pleccative numbers started as an internet meme and have no agreed definition. This crate implements one consistent version of them. It is `#![no_std]`, never allocates, and has an optional SIMD feature for batch work.

## What a pleccative number is

A pleccative number has a **sign** and a non-negative **magnitude**. There are three signs: `+` (positive), `-` (negative) and `|` (pleccative, neither positive nor negative). Numbers are written sign first, like `+3`, `-1` or `|2`.

**Multiplication:** signs combine like rotating through three positions, and magnitudes multiply.

| ×   | `+` | `-` | `\|` |
|-----|-----|-----|-----|
| `+` | `+` | `-` | `\|` |
| `-` | `-` | `\|` | `+` |
| `\|` | `\|` | `+` | `-` |

So `-1 × -1 = |1`, and it takes three `-1`s to get back to `+1`. Multiplication is associative and commutative, and `+1` is its identity.

**Addition:**
- **Same sign:** the magnitudes add, so `-2 + -3 = -5`.
- **Different signs:** the larger magnitude wins and the magnitudes subtract, so `+5 + |3 = +2`.
- **Different signs, equal magnitudes:** they cancel, so `+1 + -1 = +0`.

Addition is commutative but **not associative**: `(+1 + -1) + |1 = |1`, but `+1 + (-1 + |1) = +1`. The grouping only stops mattering when two of the three numbers share a sign. Multiplication distributes over addition.

**Choices where the post is silent:**
- **Zero:** a zero magnitude always has sign `+`, so `+0` is the only zero.
- **Negation:** every nonzero number has two opposites (`-4` is cancelled by both `+4` and `|4`). So there is no `-x` or `a - b`; `additive_inverses()` returns both opposites.
- **Ordering:** none is defined, so numbers can't be compared with `<`.

## Usage

```toml
[dependencies]
pleccative = "0.1"
```

```rust
use pleccative::{PleccInt, Pleccative, Sign};

let a: PleccInt = "-1".parse().unwrap();
assert_eq!((a * a).to_string(), "|1");
assert_eq!(a.pow(3), PleccInt::one());

let b = Pleccative::new(Sign::Bar, 3u32);   // any built-in number type works
assert_eq!(b.sign(), Sign::Bar);
assert_eq!(b.magnitude(), 3);

// Every number whose magnitude is a perfect square has exactly one square root.
let x: PleccInt = "|9".parse().unwrap();
assert_eq!(x.sqrt().unwrap().to_string(), "-3");

// Both opposites of -4.
let [p, q] = "-4".parse::<PleccInt>().unwrap().additive_inverses();
assert_eq!((p.to_string(), q.to_string()), ("|4".into(), "+4".into()));
```

### Magnitude types

`Pleccative<M>` works with every built-in integer and float type (`u8` to `u128`, `usize`, `i8` to `i128`, `isize`, `f32`, `f64`). `PleccInt` is shorthand for `Pleccative<u64>`, and `PleccReal` for `Pleccative<f64>`.

For signed and float types, the magnitude must be zero or more (and not NaN). `Pleccative::try_new` returns an error for a negative magnitude, and `Pleccative::new` panics. Overflow works like Rust's own integers: debug builds panic and release builds wrap.

### Solving equations

The post shows that rearranging pleccative equations can create false solutions. So `solve_int` uses the post's own method: it tries every candidate up to a magnitude limit.

```rust
use pleccative::{PleccInt, solve_int};

// The post's example polynomial: x·x + (-2)·x + (+1)
let f = |x: PleccInt| (x * x + "-2".parse::<PleccInt>().unwrap() * x) + PleccInt::one();
let roots: Vec<_> = solve_int(f, 1000).collect();
assert_eq!(roots, ["+1".parse().unwrap()]);
```

It also has a root that isn't a whole number: `|(1+√2)`. Run `cargo run --example polynomial` to see it.

### Batch operations

`batch::add`, `batch::mul` and `batch::product` work on whole slices at once:

```rust
use pleccative::{Pleccative, batch};

let a: Vec<Pleccative<u32>> = ["+5", "-2", "|7"].iter().map(|s| s.parse().unwrap()).collect();
let b: Vec<Pleccative<u32>> = ["|3", "-2", "+7"].iter().map(|s| s.parse().unwrap()).collect();
let mut out = vec![Pleccative::zero(); 3];
batch::add(&a, &b, &mut out);
assert_eq!(out.iter().map(ToString::to_string).collect::<Vec<_>>(), ["+2", "-4", "+0"]);
assert_eq!(batch::product(&a).to_string(), "+70");   // + · - · | = +
```

There is no `batch::sum`: because addition isn't associative, the order of a sum changes its answer, and a parallel sum would add in a different order.

## Features

| Feature | Default | What it does |
|---|---|---|
| `std` | on | Uses the standard library for float square roots. |
| `libm` | off | Float square roots without `std`, through the `libm` crate. |
| `simd` | off | Uses SIMD (through the [`wide`](https://crates.io/crates/wide) crate) in the batch operations. |

Without `std` or `libm`, float `sqrt()` returns `None`. Integer square roots always work.

For an embedded or other `no_std` target:

```toml
pleccative = { version = "0.1", default-features = false, features = ["libm"] }
```

### SIMD performance

SIMD is only used where it measured faster than a plain loop. These are speed-ups of the batch functions over a plain loop, for 1M elements on an AVX2 machine built with `-C target-cpu=native`:

| Type | `add` | `mul` | `product` |
|---|---|---|---|
| u8 | 1.0× | 1.05× | **11.4×** |
| u16 | **2.0×** | 0.96× | **6.4×** |
| u32 | **3.0×** | 0.99× | **10.4×** |
| i32 | **3.5×** | 0.98× | **7.1×** |
| u64 | 0.99× | 0.76× | **3.1×** |
| f32 | **2.4×** | 1.04× | **6.9×** |
| f64 | **1.7×** | 1.01× | **3.2×** |

`mul` never uses SIMD, because the compiler already vectorizes the plain loop. `add` uses SIMD only for 16- and 32-bit integers and floats. With or without the feature, the results are identical to the normal operators, with one exception: a float `product` can round slightly differently from multiplying left to right.

`wide` chooses its instructions at compile time. To get the full speed-up on x86, enable AVX2, for example with `RUSTFLAGS="-C target-cpu=native"`.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.

## Development

```sh
cargo test                          # default features
cargo test --features simd          # checks the SIMD paths against the scalar ones
cargo test --no-default-features    # no_std build
cargo run --example polynomial      # the post's worked example
RUSTFLAGS="-C target-cpu=native" cargo bench --bench batch --features simd
```

The README's code examples run as doc tests.
