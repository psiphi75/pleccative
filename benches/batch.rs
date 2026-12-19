//! Compare `batch::add` / `batch::mul` with a plain loop over the scalar
//! operators. Run with and without `--features simd`, ideally with
//! `RUSTFLAGS="-C target-cpu=native"`.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use pleccative::{Magnitude, Pleccative, Sign, batch};

const LEN: usize = 1 << 20;

fn data<M: Magnitude>(seed: u64, conv: impl Fn(u64) -> M) -> Vec<Pleccative<M>> {
    // Small xorshift so the data is varied but the benchmark has no RNG deps.
    let mut x = seed;
    (0..LEN)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            Pleccative::new(Sign::from_index((x % 3) as u8), conv((x >> 8) % 1000))
        })
        .collect()
}

fn bench_type<M: Magnitude>(c: &mut Criterion, name: &str, conv: impl Fn(u64) -> M + Copy) {
    let a = data(1, conv);
    let b = data(2, conv);
    let mut out = vec![Pleccative::<M>::zero(); LEN];

    let mut g = c.benchmark_group(format!("batch/{name}"));
    g.throughput(Throughput::Elements(LEN as u64));
    g.bench_function(BenchmarkId::new("add", "batch"), |bn| {
        bn.iter(|| batch::add(black_box(&a), black_box(&b), &mut out))
    });
    g.bench_function(BenchmarkId::new("add", "loop"), |bn| {
        bn.iter(|| {
            for ((o, &x), &y) in out.iter_mut().zip(black_box(&a)).zip(black_box(&b)) {
                *o = x + y;
            }
        })
    });
    g.bench_function(BenchmarkId::new("mul", "batch"), |bn| {
        bn.iter(|| batch::mul(black_box(&a), black_box(&b), &mut out))
    });
    g.bench_function(BenchmarkId::new("mul", "loop"), |bn| {
        bn.iter(|| {
            for ((o, &x), &y) in out.iter_mut().zip(black_box(&a)).zip(black_box(&b)) {
                *o = x * y;
            }
        })
    });
    // Magnitude 1 with mixed signs, so a product of a million values can't
    // overflow.
    let units: Vec<_> = a.iter().map(|x| Pleccative::new(x.sign(), M::one())).collect();
    g.bench_function(BenchmarkId::new("product", "batch"), |bn| {
        bn.iter(|| batch::product(black_box(&units)))
    });
    g.bench_function(BenchmarkId::new("product", "loop"), |bn| {
        bn.iter(|| black_box(&units).iter().fold(Pleccative::one(), |acc, &x| acc * x))
    });
    g.finish();
}

fn benches(c: &mut Criterion) {
    bench_type(c, "u8", |x| (x % 16) as u8);
    bench_type(c, "u16", |x| x as u16);
    bench_type(c, "i32", |x| x as i32);
    bench_type(c, "u32", |x| x as u32);
    bench_type(c, "u64", |x| x);
    bench_type(c, "f32", |x| x as f32);
    bench_type(c, "f64", |x| x as f64);
}

criterion_group!(batch_benches, benches);
criterion_main!(batch_benches);
