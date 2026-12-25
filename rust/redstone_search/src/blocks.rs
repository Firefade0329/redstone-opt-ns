//! Block codes and direction arithmetic. +x east, +y up, +z south.

pub const N: usize = 0;
pub const S: usize = 1;
pub const E: usize = 2;
pub const W: usize = 3;
pub const U: usize = 4;
pub const D: usize = 5;
pub const OPP: [usize; 6] = [S, N, W, E, D, U];
pub const VEC: [[i32; 3]; 6] = [[0, 0, -1], [0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]];
/// The two horizontal directions perpendicular to a horizontal one.
pub const SIDES: [[usize; 2]; 4] = [[E, W], [E, W], [N, S], [N, S]];

pub const AIR: u8 = 0;
pub const SOLID: u8 = 1;
pub const GLASS: u8 = 2;
pub const SLAB: u8 = 3;
pub const DUST: u8 = 4;
pub const TORCH0: u8 = 5; // + direction N,S,E,W,U
pub const REP0: u8 = 10; // + 4*direction + delay-1
pub const CMP0: u8 = 26; // + direction
pub const SUB0: u8 = 30;
pub const TARGET: u8 = 34;
pub const RSB: u8 = 35;
pub const N_CODES: usize = 36;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Kind {
    Torch,
    Rep,
    Cmp,
    Sub,
}

#[inline]
pub fn is_torch(b: u8) -> bool {
    (TORCH0..REP0).contains(&b)
}
#[inline]
pub fn is_diode(b: u8) -> bool {
    (REP0..TARGET).contains(&b)
}
#[inline]
pub fn is_rep(b: u8) -> bool {
    (REP0..CMP0).contains(&b)
}
#[inline]
pub fn is_comp(b: u8) -> bool {
    (CMP0..TARGET).contains(&b)
}
#[inline]
pub fn conducts(b: u8) -> bool {
    b == SOLID || b == TARGET
}
/// Can carry dust, repeaters and comparators.
#[inline]
pub fn is_floor(b: u8) -> bool {
    matches!(b, SOLID | GLASS | SLAB | TARGET | RSB)
}
#[inline]
pub fn timed(b: u8) -> bool {
    is_torch(b) || is_diode(b)
}
#[inline]
pub fn dir(b: u8) -> usize {
    if is_torch(b) {
        (b - TORCH0) as usize
    } else if is_rep(b) {
        ((b - REP0) / 4) as usize
    } else if b >= SUB0 {
        (b - SUB0) as usize
    } else {
        (b - CMP0) as usize
    }
}
pub fn kind(b: u8) -> Kind {
    if is_torch(b) {
        Kind::Torch
    } else if is_rep(b) {
        Kind::Rep
    } else if b >= SUB0 {
        Kind::Sub
    } else {
        Kind::Cmp
    }
}
#[inline]
pub fn delay_gt(b: u8) -> u8 {
    if is_rep(b) {
        2 * ((b - REP0) % 4 + 1)
    } else {
        2
    }
}
pub fn with_dir(b: u8, d: usize) -> u8 {
    if is_torch(b) {
        TORCH0 + d as u8
    } else if is_rep(b) {
        REP0 + 4 * d as u8 + (b - REP0) % 4
    } else if is_comp(b) {
        if b >= SUB0 {
            SUB0 + d as u8
        } else {
            CMP0 + d as u8
        }
    } else {
        b
    }
}
/// Mirror a block along x (swap E/W) or z (swap N/S).
pub fn mirror(b: u8, axis_x: bool) -> u8 {
    if !timed(b) {
        return b;
    }
    let d = dir(b);
    let flip = if axis_x { d == E || d == W } else { d == N || d == S };
    if flip {
        with_dir(b, OPP[d])
    } else {
        b
    }
}

const DIR_NAMES: [&str; 5] = ["N", "S", "E", "W", "U"];

/// (type name, direction, delay) as used by the Python side.
pub fn describe(b: u8) -> (&'static str, &'static str, u8) {
    match b {
        AIR => ("AIR", "U", 1),
        SOLID => ("SOLID", "U", 1),
        GLASS => ("GLASS", "U", 1),
        SLAB => ("SLAB_TOP", "U", 1),
        DUST => ("DUST", "U", 1),
        TARGET => ("TARGET", "U", 1),
        RSB => ("RS_BLOCK", "U", 1),
        _ => {
            let d = DIR_NAMES[dir(b)];
            match kind(b) {
                Kind::Torch => ("TORCH", d, 1),
                Kind::Rep => ("REPEATER", d, (b - REP0) % 4 + 1),
                Kind::Cmp => ("COMP_CMP", d, 1),
                Kind::Sub => ("COMP_SUB", d, 1),
            }
        }
    }
}
pub fn parse(name: &str, d: &str, delay: u8) -> u8 {
    let di = DIR_NAMES.iter().position(|x| *x == d).unwrap_or(4) as u8;
    match name {
        "AIR" => AIR,
        "SOLID" => SOLID,
        "GLASS" => GLASS,
        "SLAB_TOP" => SLAB,
        "DUST" => DUST,
        "TARGET" => TARGET,
        "RS_BLOCK" => RSB,
        "TORCH" => TORCH0 + di,
        "REPEATER" => REP0 + 4 * di + delay - 1,
        "COMP_CMP" => CMP0 + di,
        "COMP_SUB" => SUB0 + di,
        _ => panic!("unknown block {name}"),
    }
}
