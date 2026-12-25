//! Plays redstone layouts in the MCHPRS world model (its plain block-by-block implementation, not
//! the redpiler) and prints the level of every dust, torch, repeater and comparator.
//!
//! stdin:  one JSON case per line, see `Case`.
//! stdout: one JSON line per case: `[[level, ...], ...]`, outer index = step (2 gt), inner index =
//!         timed/dust blocks in the order they appear in `blocks`.

use mchprs_blocks::block_entities::BlockEntity;
use mchprs_blocks::blocks::{
    Block, Comparator, ComparatorMode, LeverFace, RedstoneWire, Repeater, SlabType,
};
use mchprs_blocks::{BlockDirection, BlockPos};
use mchprs_redstone::wire;
use mchprs_world::{World, testing::TestWorld};
use serde::Deserialize;
use std::io::{BufRead, Write};

#[derive(Deserialize)]
struct Case {
    /// x, y, z, kind, output direction, delay, dot
    blocks: Vec<(i32, i32, i32, String, String, u8, u8)>,
    /// floor levers, all off at the start
    levers: Vec<(i32, i32, i32)>,
    /// per step: indices of the levers to flip
    flips: Vec<Vec<usize>>,
    /// steps to run before step 0
    settle: usize,
}

/// MCHPRS stores the direction from a diode towards its input.
fn facing(output: &str) -> BlockDirection {
    match output {
        "N" => BlockDirection::South,
        "S" => BlockDirection::North,
        "E" => BlockDirection::West,
        "W" => BlockDirection::East,
        _ => panic!("no horizontal direction: {output}"),
    }
}

fn to_block(kind: &str, dir: &str, delay: u8, dot: u8) -> Block {
    match kind {
        "SOLID" => Block::Sandstone,
        "GLASS" => Block::Glass,
        "SLAB_TOP" => Block::SmoothStoneSlab { ty: SlabType::Top, waterlogged: false },
        "TARGET" => Block::Target { power: 0 },
        "RS_BLOCK" => Block::RedstoneBlock,
        "DUST" if dot == 1 => Block::RedstoneWire(RedstoneWire::default()),
        "DUST" => Block::RedstoneWire(wire::make_cross(0)),
        "TORCH" if dir == "U" => Block::RedstoneTorch { lit: true },
        "TORCH" => Block::RedstoneWallTorch { lit: true, facing: facing(dir).opposite() },
        "REPEATER" => Block::Repeater(Repeater {
            delay,
            facing: facing(dir),
            locked: false,
            powered: false,
        }),
        "COMP_CMP" => Block::Comparator(Comparator::new(facing(dir), ComparatorMode::Compare, false)),
        "COMP_SUB" => Block::Comparator(Comparator::new(facing(dir), ComparatorMode::Subtract, false)),
        _ => panic!("unknown block {kind}"),
    }
}

/// One redstone tick, same loop as the MCHPRS test runner.
fn tick(world: &mut TestWorld) {
    world.to_be_ticked.sort_by_key(|e| (e.ticks_left, e.tick_priority));
    for e in &mut world.to_be_ticked {
        e.ticks_left = e.ticks_left.saturating_sub(1);
    }
    while world.to_be_ticked.first().is_some_and(|e| e.ticks_left == 0) {
        let e = world.to_be_ticked.remove(0);
        mchprs_redstone::tick(world.get_block(e.pos), world, e.pos);
    }
}

fn level(world: &TestWorld, pos: BlockPos) -> Option<u8> {
    Some(match world.get_block(pos) {
        Block::RedstoneWire(w) => w.power,
        Block::RedstoneTorch { lit } | Block::RedstoneWallTorch { lit, .. } => 15 * lit as u8,
        Block::Repeater(r) => 15 * r.powered as u8,
        Block::Comparator(_) => match world.get_block_entity(pos) {
            Some(BlockEntity::Comparator { output_strength }) => *output_strength,
            _ => 0,
        },
        _ => return None,
    })
}

fn play(case: &Case) -> Vec<Vec<u8>> {
    let mut world = TestWorld::new(2, 1, 2);
    let at = |x: i32, y: i32, z: i32| BlockPos::new(x + 8, y + 4, z + 8);
    for (x, y, z, kind, dir, delay, dot) in &case.blocks {
        world.set_block(at(*x, *y, *z), to_block(kind, dir, *delay, *dot));
    }
    for &(x, y, z) in &case.levers {
        let lever = Block::Lever { face: LeverFace::Floor, facing: BlockDirection::West, powered: false };
        world.set_block(at(x, y, z), lever);
    }
    let cells: Vec<BlockPos> = case.blocks.iter().map(|b| at(b.0, b.1, b.2)).collect();
    for &p in &cells {
        mchprs_redstone::update(world.get_block(p), &mut world, p);
    }
    for _ in 0..case.settle {
        tick(&mut world);
    }
    let mut out = Vec::new();
    for flips in &case.flips {
        tick(&mut world);
        for &i in flips {
            let (x, y, z) = case.levers[i];
            let p = at(x, y, z);
            mchprs_redstone::on_use(world.get_block(p), &mut world, p);
        }
        out.push(cells.iter().filter_map(|&p| level(&world, p)).collect());
    }
    out
}

fn main() {
    let stdout = std::io::stdout();
    let mut stdout = stdout.lock();
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("stdin");
        if line.trim().is_empty() {
            continue;
        }
        let case: Case = serde_json::from_str(&line).expect("bad case");
        writeln!(stdout, "{}", serde_json::to_string(&play(&case)).unwrap()).unwrap();
    }
}
