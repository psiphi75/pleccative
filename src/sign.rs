use core::fmt;
use core::ops::Mul;

/// The sign of a pleccative number: `+`, `-` or `|`.
///
/// Signs multiply like the cyclic group Z/3 (indices add mod 3):
///
/// | ×    | `+` | `-`  | `|` |
/// |------|-----|------|-----|
/// | `+`  | `+` | `-`  | `|` |
/// | `-`  | `-` | `|`  | `+` |
/// | `|`  | `|` | `+`  | `-` |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sign {
    /// `+`, index 0 (the multiplicative identity). Positive.
    Plus,
    /// `-`, index 1. Negative.
    Minus,
    /// `|`, index 2. Pleccative (neither positive nor negative).
    Bar,
}

impl Sign {
    /// All three signs, in index order.
    pub const ALL: [Sign; 3] = [Sign::Plus, Sign::Minus, Sign::Bar];

    /// The sign's index in Z/3.
    pub const fn index(self) -> u8 {
        match self {
            Sign::Plus => 0,
            Sign::Minus => 1,
            Sign::Bar => 2,
        }
    }

    /// The sign with index `i mod 3`.
    pub const fn from_index(i: u8) -> Sign {
        match i % 3 {
            0 => Sign::Plus,
            1 => Sign::Minus,
            _ => Sign::Bar,
        }
    }

    /// The symbol used when printing: `+`, `-` or `|`.
    pub const fn symbol(self) -> char {
        match self {
            Sign::Plus => '+',
            Sign::Minus => '-',
            Sign::Bar => '|',
        }
    }

    /// Parses a sign symbol.
    pub const fn from_symbol(c: char) -> Option<Sign> {
        match c {
            '+' => Some(Sign::Plus),
            '-' => Some(Sign::Minus),
            '|' => Some(Sign::Bar),
            _ => None,
        }
    }
}

impl Mul for Sign {
    type Output = Sign;

    // Multiplying signs is adding their indices mod 3.
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Sign) -> Sign {
        Sign::from_index(self.index() + rhs.index())
    }
}

impl fmt::Display for Sign {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.symbol())
    }
}
