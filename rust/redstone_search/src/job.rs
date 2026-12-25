//! Job vocabulary shared by the two searches: stackings, ports and input waveforms.

use crate::world::Tiling;
use serde::Deserialize;

pub type RawBlock = (i32, i32, i32, String, String, u8);

#[derive(Deserialize, Clone)]
pub struct TilingJob {
    pub kind: String,
    #[serde(default)]
    pub pitch: i32,
    #[serde(default)]
    pub dy: i32,
    #[serde(default)]
    pub dz: i32,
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

pub fn tiling(j: &TilingJob) -> Tiling {
    match j.kind.as_str() {
        "none" => Tiling::None,
        "shift" => Tiling::Shift { pitch: j.pitch, dy: j.dy, dz: j.dz },
        "mirror_x" => Tiling::Mirror { pitch: j.pitch, dy: j.dy, dz: j.dz, axis_x: true },
        "mirror_z" => Tiling::Mirror { pitch: j.pitch, dy: j.dy, dz: j.dz, axis_x: false },
        k => panic!("unknown tiling {k}"),
    }
}
