//! Job vocabulary shared by the two searches: stackings, ports and input waveforms.

use serde::Deserialize;

pub type RawBlock = (i32, i32, i32, String, String, u8);

/// One other copy of the module: its number, whether it is reflected along x and z, and where the origin goes.
pub type CopyJob = (i8, bool, bool, [i32; 3]);

#[derive(Deserialize, Clone, Default)]
pub struct TilingJob {
    /// all copies that can touch the module
    #[serde(default)]
    pub copies: Vec<CopyJob>,
    /// from one copy to the next
    #[serde(default)]
    pub step: [i32; 3],
}
#[derive(Deserialize, Clone)]
pub struct PortJob {
    pub name: String,
    /// allowed cells; null = anywhere
    pub cells: Option<Vec<[i32; 3]>>,
    /// outputs only: "toggle" (flips when the expected bit flips), "bool" or "level"
    #[serde(default)]
    pub mode: String,
    /// outputs only: accept dust cells only
    #[serde(default)]
    pub dust_only: bool,
}
#[derive(Deserialize, Clone)]
pub struct Seg {
    pub lv: Vec<u8>,
    pub gt: u32,
    /// expected output levels at the end of the segment (null = do not care)
    pub expect: Vec<Option<u8>>,
}
#[derive(Deserialize, Clone)]
pub struct Run {
    pub init: Vec<u8>,
    pub settle: u32,
    pub segs: Vec<Seg>,
}

/// cost of an output that is wrong at one check, and of one that is right but inverted
pub const MISS: i32 = 10;
pub const INVERTED: i32 = 6;
/// ticks that may fire in one stretch of constant inputs before a layout counts as oscillating
pub const BUDGET: u32 = 3000;

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Toggle,
    Bool,
    Level,
}

pub fn mode(s: &str) -> Mode {
    match s {
        "toggle" => Mode::Toggle,
        "level" => Mode::Level,
        _ => Mode::Bool,
    }
}
