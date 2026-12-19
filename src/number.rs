use core::fmt;
use core::ops::{Add, AddAssign, Mul, MulAssign};
use core::str::FromStr;

use crate::{Sign, Magnitude};

/// A pleccative number: a [`Sign`] together with a non-negative magnitude.
///
/// Any value with zero magnitude is stored as `+0`, so `+0` is the single
/// additive identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pleccative<M: Magnitude> {
    sign: Sign,
    mag: M,
}

/// Pleccative numbers with natural-number magnitudes.
pub type PleccInt = Pleccative<u64>;

/// Pleccative numbers with non-negative real magnitudes.
pub type PleccReal = Pleccative<f64>;

/// Errors from building or parsing a pleccative number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PleccError {
    /// The magnitude was negative or NaN.
    InvalidMagnitude,
    /// The input was empty.
    Empty,
    /// The first character was not `+`, `-` or `|`.
    BadSign(char),
    /// The magnitude part could not be parsed.
    BadMagnitude,
}

impl fmt::Display for PleccError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PleccError::InvalidMagnitude => write!(f, "magnitude must be non-negative"),
            PleccError::Empty => write!(f, "empty input"),
            PleccError::BadSign(c) => write!(f, "unknown sign {c:?}, expected '+', '-' or '|'"),
            PleccError::BadMagnitude => write!(f, "invalid magnitude"),
        }
    }
}

impl core::error::Error for PleccError {}

impl<M: Magnitude> Pleccative<M> {
    /// Builds a pleccative number, rejecting negative or NaN magnitudes.
    pub fn try_new(sign: Sign, mag: M) -> Result<Self, PleccError> {
        if !mag.is_valid() {
            return Err(PleccError::InvalidMagnitude);
        }
        let sign = if mag.is_zero() { Sign::Plus } else { sign };
        Ok(Pleccative { sign, mag })
    }

    /// Builds a pleccative number.
    ///
    /// # Panics
    /// If the magnitude is negative or NaN.
    pub fn new(sign: Sign, mag: M) -> Self {
        Self::try_new(sign, mag).expect("pleccative magnitude must be non-negative")
    }

    /// Builds from parts that are already canonical (zero magnitude means
    /// sign `+`). Used by the batch kernels.
    #[cfg(feature = "simd")]
    pub(crate) const fn from_parts(sign: Sign, mag: M) -> Self {
        Pleccative { sign, mag }
    }

    /// `+0`, the additive identity.
    pub fn zero() -> Self {
        Pleccative { sign: Sign::Plus, mag: M::zero() }
    }

    /// `+1`, the multiplicative identity.
    pub fn one() -> Self {
        Pleccative { sign: Sign::Plus, mag: M::one() }
    }

    pub fn sign(&self) -> Sign {
        self.sign
    }

    pub fn magnitude(&self) -> M {
        self.mag
    }

    pub fn is_zero(&self) -> bool {
        self.mag.is_zero()
    }

    /// Both additive inverses: the other two signs with the same magnitude.
    ///
    /// Additive inverses are not unique, so this crate gives no `Neg` or
    /// `Sub` impl. For `+0` both entries are `+0`.
    pub fn additive_inverses(&self) -> [Self; 2] {
        let k = self.sign.index();
        [
            Self::new(Sign::from_index(k + 1), self.mag),
            Self::new(Sign::from_index(k + 2), self.mag),
        ]
    }

    /// Raises to a non-negative integer power by repeated multiplication.
    pub fn pow(self, exp: u32) -> Self {
        (0..exp).fold(Self::one(), |acc, _| acc * self)
    }

    /// The unique square root, if the magnitude has an exact square root.
    ///
    /// The root's sign `j` solves `2j ≡ k (mod 3)`, so `j = 2k mod 3`.
    pub fn sqrt(&self) -> Option<Self> {
        let root = self.mag.sqrt_exact()?;
        Some(Self::new(Sign::from_index(2 * self.sign.index()), root))
    }
}

impl<M: Magnitude> Add for Pleccative<M> {
    type Output = Self;

    /// Same sign: magnitudes add. Different signs: the larger magnitude's sign
    /// wins and the magnitudes subtract; equal magnitudes cancel to `+0`.
    fn add(self, rhs: Self) -> Self {
        if self.sign == rhs.sign {
            Self::new(self.sign, self.mag + rhs.mag)
        } else if self.mag > rhs.mag {
            Self::new(self.sign, self.mag - rhs.mag)
        } else if rhs.mag > self.mag {
            Self::new(rhs.sign, rhs.mag - self.mag)
        } else {
            Self::zero()
        }
    }
}

impl<M: Magnitude> Mul for Pleccative<M> {
    type Output = Self;

    /// Signs multiply in Z/3; magnitudes multiply.
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.sign * rhs.sign, self.mag * rhs.mag)
    }
}

impl<M: Magnitude> AddAssign for Pleccative<M> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<M: Magnitude> MulAssign for Pleccative<M> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<M: Magnitude> fmt::Display for Pleccative<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.sign, self.mag)
    }
}

impl<M: Magnitude> FromStr for Pleccative<M> {
    type Err = PleccError;

    /// Parses `+3`, `-2`, `|2` or `|2.5`.
    fn from_str(s: &str) -> Result<Self, PleccError> {
        let mut chars = s.chars();
        let c = chars.next().ok_or(PleccError::Empty)?;
        let sign = Sign::from_symbol(c).ok_or(PleccError::BadSign(c))?;
        let rest = chars.as_str();
        let mag = rest
            .parse::<M>()
            .map_err(|_| PleccError::BadMagnitude)?;
        Self::try_new(sign, mag)
    }
}
