//! Job format, cost function and simulated annealing.
//!
//! The cost never names a fixed output cell: every dust and part is scored against the wanted output
//! and the best one counts, so a layout that computes the right signal anywhere is already good.

use crate::blocks::*;
use crate::sim::*;
use crate::world::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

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
#[derive(Deserialize, Clone)]
pub struct Job {
    dims: [i32; 3],
    tiling: TilingJob,
    palette: BTreeMap<String, f64>,
    inputs: Vec<PortJob>,
    outputs: Vec<PortJob>,
    /// (output, input): the output must drive that input of the next copy
    #[serde(default)]
    link: Option<(usize, usize)>,
    runs: Vec<Run>,
    #[serde(default)]
    fixed: Vec<RawBlock>,
    #[serde(default)]
    start: Vec<RawBlock>,
    #[serde(default)]
    start_ports: Vec<[i32; 3]>,
    #[serde(default = "d_seconds")]
    seconds: f64,
    #[serde(default = "d_threads")]
    threads: usize,
    #[serde(default)]
    seed: u64,
    #[serde(default = "d_t_hi")]
    t_hi: f64,
    #[serde(default = "d_t_lo")]
    t_lo: f64,
    #[serde(default = "d_sweep")]
    sweep: u64,
    #[serde(default = "d_robust")]
    robust: u64,
    /// stop all threads after this many distinct improvements (0 = run until time is up)
    #[serde(default)]
    stop_after: u64,
    #[serde(default = "d_wblock")]
    w_block: f64,
    #[serde(default = "d_wpart")]
    w_part: f64,
    #[serde(default)]
    w_latency: f64,
    /// weight per block on the outer layers (x-, x+, y-, y+, z-, z+), to push layouts into a smaller box
    #[serde(default)]
    w_edge: [f64; 6],
    /// stop at the first solution that leaves all weighted layers empty
    #[serde(default)]
    stop_when_clear: bool,
    #[serde(default)]
    verbose: bool,
}
fn d_seconds() -> f64 { 60.0 }
fn d_threads() -> usize { 4 }
fn d_t_hi() -> f64 { 12.0 }
fn d_t_lo() -> f64 { 0.6 }
fn d_sweep() -> u64 { 400_000 }
fn d_robust() -> u64 { 6 }
fn d_wblock() -> f64 { 0.05 }
fn d_wpart() -> f64 { 0.15 }

pub const MISS: i32 = 10;
pub const INVERTED: i32 = 6;
const ELSEWHERE: i32 = 7;
pub const BUDGET: u32 = 3000;
const CACHE_BITS: u32 = 18;

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Toggle,
    Bool,
    Level,
}

struct Prepared {
    job: Job,
    geo: Geometry,
    modes: Vec<Mode>,
    in_cells: Vec<Vec<usize>>,
    out_ok: Vec<Vec<bool>>,
    fixed: Vec<Option<u8>>,
    pal: Vec<(u8, f64)>,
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

fn prepare(job: Job) -> Prepared {
    let geo = Geometry::new(job.dims, tiling(&job.tiling));
    let n = geo.n();
    let modes = job.outputs.iter().map(|o| mode(&o.mode)).collect();
    let in_cells = job.inputs.iter().map(|p| match &p.cells {
        Some(c) => c.iter().map(|&c| geo.index(c).expect("port cell outside the box")).collect(),
        None => (0..n).filter(|&v| geo.coord(v)[1] > 0).collect(),
    }).collect();
    let out_ok = job.outputs.iter().map(|p| match &p.cells {
        Some(c) => {
            let mut ok = vec![false; n];
            for &c in c {
                ok[geo.index(c).expect("port cell outside the box")] = true;
            }
            ok
        }
        None => vec![true; n],
    }).collect();
    let mut fixed = vec![None; n];
    for (x, y, z, t, d, k) in &job.fixed {
        fixed[geo.index([*x, *y, *z]).expect("fixed block outside the box")] = Some(parse(t, d, *k));
    }
    let mut pal = vec![];
    for (name, &w) in &job.palette {
        if w <= 0.0 {
            continue;
        }
        let codes: Vec<u8> = match name.as_str() {
            "TORCH" => (0..5).map(|d| TORCH0 + d).collect(),
            "REPEATER" | "REPEATER1" => (0..4).map(|d| REP0 + 4 * d).collect(),
            "REPEATER2" => (0..4).map(|d| REP0 + 4 * d + 1).collect(),
            "REPEATER3" => (0..4).map(|d| REP0 + 4 * d + 2).collect(),
            "REPEATER4" => (0..4).map(|d| REP0 + 4 * d + 3).collect(),
            "COMP_CMP" => (0..4).map(|d| CMP0 + d).collect(),
            "COMP_SUB" => (0..4).map(|d| SUB0 + d).collect(),
            other => vec![parse(other, "U", 1)],
        };
        for c in &codes {
            pal.push((*c, w / codes.len() as f64));
        }
    }
    let total: f64 = pal.iter().map(|p| p.1).sum();
    let mut acc = 0.0;
    for p in pal.iter_mut() {
        acc += p.1 / total;
        p.1 = acc;
    }
    Prepared { geo, modes, in_cells, out_ok, fixed, pal, job }
}

pub struct Score {
    pub func: i32,
    pub latency: u32,
    pub out_cell: Vec<usize>,
    pub exact: bool,
}

struct Searcher<'p> {
    p: &'p Prepared,
    world: World<'p>,
    ports: Vec<usize>,
    net: Net,
    sim: Sim,
    rng: Rng,
    pos: Vec<Vec<i32>>,
    neg: Vec<Vec<i32>>,
    prev: Vec<Vec<u8>>,
    nodes: Vec<(usize, u8)>, // (unit voxel, kind of id)
    elig: Vec<Vec<(usize, i32)>>,
    /// key -> (functional cost, exact?); a rejected layout leaves its lower bound
    cache: Vec<(u64, i32, bool, u32)>,
    needs_loop: bool,
    edge: f64,
    combinational: bool,
    bits: Vec<u64>,
    want: Vec<(u64, u64)>,
    flat_cost: i32,
}

impl<'p> Searcher<'p> {
    fn new(p: &'p Prepared, seed: u64) -> Self {
        let k = p.job.outputs.len();
        Searcher { p, world: World::new(&p.geo), ports: vec![], net: Net::new(), sim: Sim::new(), rng: Rng::new(seed),
                   pos: vec![vec![]; k], neg: vec![vec![]; k], prev: vec![vec![]; k], nodes: vec![],
                   elig: vec![vec![]; k], cache: vec![(0, 0, false, 0); 1 << CACHE_BITS],
                   edge: 0.0, bits: vec![], want: vec![(0, 0); k],
                   combinational: p.modes.iter().all(|&m| m == Mode::Bool)
                       && p.job.runs.iter().map(|r| r.segs.iter().filter(|s| s.expect.iter().any(|e| e.is_some())).count()).sum::<usize>() <= 64,
                   needs_loop: p.modes.iter().all(|&m| m == Mode::Toggle),
                   flat_cost: MISS * p.job.runs.iter().flat_map(|r| &r.segs).map(|s| s.expect.iter().flatten().count() as i32).sum::<i32>() }
    }

    fn pick(&mut self) -> u8 {
        let u = self.rng.unit();
        for &(c, a) in &self.p.pal {
            if u < a {
                return c;
            }
        }
        self.p.pal.last().unwrap().0
    }

    fn randomise(&mut self) {
        let n = self.p.geo.n();
        for v in 0..n {
            let b = match self.p.fixed[v] {
                Some(b) => b,
                None => {
                    let b = self.pick();
                    if self.rng.unit() < 0.45 { AIR } else { b }
                }
            };
            self.world.set(v, b);
        }
        self.ports.clear();
        for k in 0..self.p.in_cells.len() {
            loop {
                let c = self.p.in_cells[k][self.rng.below(self.p.in_cells[k].len())];
                if !self.ports.contains(&c) {
                    self.ports.push(c);
                    self.world.set(c, DUST);
                    break;
                }
            }
        }
    }

    fn load(&mut self, blocks: &[u8], ports: &[usize]) {
        for (v, &b) in blocks.iter().enumerate() {
            self.world.set(v, b);
        }
        self.ports = ports.to_vec();
    }

    /// Choose the nodes to score: allowed cells at face value, every other part with a handicap so
    /// that a signal computed in the wrong place still shows the way.
    fn choose_nodes(&mut self) {
        let nd = self.net.dust_cell.len();
        for o in 0..self.p.job.outputs.len() {
            self.elig[o].clear();
            for i in 0..self.nodes.len() {
                let v = self.nodes[i].0;
                let ok = match self.p.job.link {
                    Some((k, _)) if k == o => self.net.link_src.contains(&v),
                    _ => self.p.out_ok[o][v] && !(self.p.job.outputs[o].dust_only && i >= nd),
                };
                if ok {
                    self.elig[o].push((i, 0));
                } else if i >= nd {
                    self.elig[o].push((i, ELSEWHERE));
                }
            }
        }
    }

    #[inline]
    fn read(&self, i: usize) -> u8 {
        let nd = self.net.dust_cell.len();
        if i < nd { self.net.dust[i].eval(&self.sim.lv) } else { self.sim.lv[i - nd] }
    }

    /// Mismatch summed over all runs; stops early above `limit`.
    #[inline(never)]
    fn functional(&mut self, order: Option<u64>, limit: f64) -> Score {
        let p = self.p;
        let k_out = p.job.outputs.len();
        for o in 0..k_out {
            self.pos[o].clear();
            self.neg[o].clear();
            self.prev[o].clear();
            for j in 0..self.elig[o].len() {
                let h = self.elig[o][j].1;
                self.pos[o].push(h);
                self.neg[o].push(if p.modes[o] == Mode::Toggle { 1 << 20 } else { h + INVERTED });
            }
            self.prev[o].resize(self.elig[o].len(), 0);
        }
        self.sim.rng = order.map(Rng::new);
        let mut extra = 0;
        let mut latency = 0;
        let mut sample = 0;
        if self.combinational {
            self.bits.clear();
            self.bits.resize(self.net.nc + self.net.np, 0);
            self.want.fill((0, 0));
        }
        for run in &p.job.runs {
            self.sim.reset(&self.net, &run.init);
            let mut ok = self.sim.play(&self.net, &run.init, run.settle, BUDGET);
            let mut last_bit = [None; 16];
            for o in 0..k_out {
                if p.modes[o] == Mode::Toggle {
                    for j in 0..self.elig[o].len() {
                        self.prev[o][j] = self.read(self.elig[o][j].0);
                    }
                }
            }
            for (si, seg) in run.segs.iter().enumerate() {
                let t0 = self.sim.t + 1;
                ok = ok && self.sim.play(&self.net, &seg.lv, seg.gt, BUDGET);
                if !ok {
                    let left: i32 = run.segs[si..].iter().map(|s| s.expect.iter().flatten().count() as i32).sum();
                    extra += left * MISS / 2 + MISS;
                    break;
                }
                if seg.expect.iter().all(|e| e.is_none()) {
                    continue;
                }
                if self.sim.pending != 0 {
                    extra += MISS / 2;
                }
                if self.sim.last_change >= t0 {
                    latency = latency.max(self.sim.last_change - t0);
                }
                let mut sofar = extra;
                if self.combinational {
                    for i in 0..self.net.nc + self.net.np {
                        self.bits[i] |= ((self.sim.lv[i] > 0) as u64) << sample;
                    }
                    for o in 0..k_out {
                        if let Some(e) = seg.expect[o] {
                            self.want[o].0 |= 1 << sample;
                            self.want[o].1 |= ((e > 0) as u64) << sample;
                        }
                    }
                    sample += 1;
                }
                for o in 0..k_out {
                    if let Some(e) = seg.expect[o] {
                        let flip = last_bit[o].map_or(e > 0, |l: bool| l != (e > 0));
                        last_bit[o] = Some(e > 0);
                        for j in 0..self.elig[o].len() {
                            let x = self.read(self.elig[o][j].0);
                            match p.modes[o] {
                                Mode::Bool => {
                                    if (x > 0) != (e > 0) { self.pos[o][j] += MISS } else { self.neg[o][j] += MISS }
                                }
                                Mode::Level => {
                                    self.pos[o][j] += (x as i32 - e as i32).abs().min(5) * 2;
                                    self.neg[o][j] += (15 - x as i32 - e as i32).abs().min(5) * 2;
                                }
                                Mode::Toggle => {
                                    if ((x > 0) != (self.prev[o][j] > 0)) != flip {
                                        self.pos[o][j] += MISS;
                                    }
                                    self.prev[o][j] = x;
                                }
                            }
                        }
                    }
                    sofar += self.pos[o].iter().chain(&self.neg[o]).copied().min().unwrap_or(1000).min(100_000);
                }
                if sofar as f64 > limit && !self.combinational {
                    return Score { func: sofar, latency, out_cell: vec![], exact: false };
                }
            }
        }
        let mut func = extra;
        let mut out_cell = vec![];
        for o in 0..k_out {
            let mut m = self.pos[o].iter().chain(&self.neg[o]).copied().min().unwrap_or(1000).min(100_000);
            if self.combinational {
                m = m.min(self.cover(o));
            }
            func += m;
            let j = self.pos[o].iter().enumerate().min_by_key(|x| *x.1).map_or(usize::MAX, |x| x.0);
            out_cell.push(if j == usize::MAX { 0 } else { self.nodes[self.elig[o][j].0].0 });
        }
        Score { func, latency, out_cell, exact: true }
    }

    /// Credit for having the parts of a two-level form: the wanted output as an OR (or NOR) of
    /// signals that already exist somewhere. Missing samples and extra terms cost.
    fn cover(&self, o: usize) -> i32 {
        let (care, want) = self.want[o];
        let nc = self.net.nc;
        let at = |i: usize| {
            let g = &self.p.geo;
            g.coord(if i < nc { g.owner[self.net.comp_cell[i]] } else { self.ports[i - nc] })
        };
        let mut best = i32::MAX;
        for (t, base) in [(want, 0), (!want & care, 4)] {
            let mut left = t;
            let mut cost = base + 2;
            let mut used: [usize; 8] = [0; 8];
            let mut n = 0;
            while left != 0 && n < 8 {
                // the most useful term, and among equals the one closest to those already taken
                let mut pick = (0u32, 0i32, 0usize);
                for (i, &b) in self.bits.iter().enumerate() {
                    if b & care & !t == 0 {
                        let g = (b & left).count_ones();
                        if g == 0 || g < pick.0 {
                            continue;
                        }
                        let c = at(i);
                        let d = used[..n].iter().map(|&j| {
                            let q = at(j);
                            (0..3).map(|a| (c[a] - q[a]).abs()).sum::<i32>()
                        }).min().unwrap_or(0);
                        if g > pick.0 || d < pick.1 {
                            pick = (g, d, i);
                        }
                    }
                }
                if pick.0 == 0 {
                    break;
                }
                left &= !self.bits[pick.2];
                used[n] = pick.2;
                n += 1;
                cost += 2 + pick.1;
            }
            best = best.min(cost + MISS * left.count_ones() as i32);
        }
        best
    }

    /// Hash of everything `functional` depends on.
    fn key(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut add = |x: u64| h = (h ^ x).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23);
        let reads = |r: &Reads, add: &mut dyn FnMut(u64)| {
            add((r.cons as u64) << 8 | r.n as u64);
            for c in r.item[..r.n as usize].chunks(4) {
                add(c.iter().fold(0, |a, x| a << 16 | (x.0 as u64) << 8 | x.1 as u64));
            }
        };
        let net = &self.net;
        for i in 0..net.nc {
            add((net.kind[i] as u64) << 16 | (net.delay[i] as u64) << 8 | net.faces[i] as u64);
            reads(&net.rear[i], &mut add);
            reads(&net.side[i], &mut add);
        }
        let nd = net.dust_cell.len();
        for (o, el) in self.elig.iter().enumerate() {
            for &(i, w) in el {
                add((o as u64) << 32 | (w as u64) << 16 | if i < nd { 0 } else { i - nd + 1 } as u64);
                if i < nd {
                    reads(&net.dust[i], &mut add);
                }
            }
        }
        h
    }

    /// Without a feedback loop a circuit forgets everything, so no node can toggle.
    fn has_loop(&self) -> bool {
        let net = &self.net;
        let mut alive = if net.nc == 0 { 0 } else { u64::MAX >> (64 - net.nc) };
        loop {
            // drop parts that no live part reads
            let mut next = 0u64;
            for i in 0..net.nc {
                if net.deps[i] & alive != 0 {
                    next |= 1 << i;
                }
            }
            next &= alive;
            if next == alive {
                return alive != 0;
            }
            alive = next;
        }
    }

    #[inline(never)]
    fn static_cost(&mut self) -> f64 {
        let link = self.p.job.link.map(|l| self.ports[l.1]);
        self.world.compile(&self.ports, link, &mut self.net);
        if self.net.too_big {
            return f64::INFINITY;
        }
        let g = &self.p.geo;
        self.nodes.clear();
        let mut blocks = 0;
        let mut edge = 0.0;
        let w = self.p.job.w_edge;
        for v in 0..g.n() {
            let b = self.world.unit[v];
            if b != AIR {
                blocks += 1;
                if w != [0.0; 6] {
                    let c = g.coord(v);
                    for i in 0..3 {
                        if c[i] == 0 {
                            edge += w[2 * i];
                        }
                        if c[i] == g.dims[i] - 1 {
                            edge += w[2 * i + 1];
                        }
                    }
                }
            }
            if b == DUST {
                self.nodes.push((v, 0));
            }
        }
        for v in 0..g.n() {
            if timed(self.world.unit[v]) {
                self.nodes.push((v, 1));
            }
        }
        let mut clash = 0;
        for &(a, b) in &g.overlap {
            if self.world.unit[a] != AIR && self.world.unit[b] != AIR {
                clash += 1;
            }
        }
        let parts = self.net.nc + self.net.dust_cell.len();
        self.edge = edge;
        self.net.couplings as f64 * 5.0 + self.net.unsupported as f64 * 3.0 + clash as f64 * 6.0
            + blocks as f64 * self.p.job.w_block + parts as f64 * self.p.job.w_part + edge
    }

    /// Full cost, or infinity as soon as it is known to exceed `limit`.
    fn cost(&mut self, limit: f64) -> (f64, Option<Score>) {
        let st = self.static_cost();
        if st > limit {
            return (f64::INFINITY, None);
        }
        if self.needs_loop && !self.has_loop() {
            let e = st + self.flat_cost as f64;
            return (if e > limit { f64::INFINITY } else { e }, None);
        }
        self.choose_nodes();
        let key = self.key();
        let slot = (key >> (64 - CACHE_BITS)) as usize;
        let hit = self.cache[slot];
        let s = if hit.0 == key && (hit.1 > 0 && hit.2 || hit.1 as f64 > limit - st) {
            Score { func: hit.1, latency: hit.3, out_cell: vec![], exact: hit.2 }
        } else {
            let s = self.functional(None, limit - st);
            self.cache[slot] = (key, s.func, s.exact, s.latency);
            s
        };
        let mut e = st + s.func as f64;
        if e > limit {
            return (f64::INFINITY, None);
        }
        let clean = self.net.couplings == 0 && self.net.unsupported == 0;
        e += s.latency as f64 * self.p.job.w_latency;
        if s.func == 0 {
            let mut bad = 0;
            for r in 0..self.p.job.robust {
                let seed = self.rng.next() ^ r;
                let q = self.functional(Some(seed), f64::INFINITY);
                // the chosen output cells must work for every order
                let miss: i32 = (0..s.out_cell.len()).map(|o| {
                    let j = self.elig[o].iter().position(|n| self.nodes[n.0].0 == s.out_cell[o]).unwrap();
                    self.pos[o][j].min(100)
                }).sum();
                bad += miss.max(q.func);
                if bad > 0 && r > 1 {
                    break;
                }
            }
            if bad > 0 {
                return (e + (bad as f64).min(15.0), None);
            }
            if clean {
                return (e, Some(s));
            }
        }
        (e, None)
    }

    fn propose(&mut self, undo: &mut Vec<(usize, u8)>, port_undo: &mut Option<(usize, usize)>) {
        let n = self.p.geo.n();
        let u = self.rng.unit();
        let free = |s: &Self, v: usize| s.p.fixed[v].is_none() && !s.ports.contains(&v);
        let put = |s: &mut Self, v: usize, b: u8, undo: &mut Vec<(usize, u8)>| {
            undo.push((v, s.world.unit[v]));
            s.world.set(v, b);
        };
        if u < 0.45 {
            let v = self.rng.below(n);
            if free(self, v) {
                let b = self.pick();
                put(self, v, b, undo);
            }
        } else if u < 0.60 {
            let a = self.rng.below(n);
            let c = self.p.geo.coord(a);
            let d = VEC[self.rng.below(6)];
            if let Some(b) = self.p.geo.index([c[0] + d[0], c[1] + d[1], c[2] + d[2]]) {
                if free(self, a) && free(self, b) {
                    let (x, y) = (self.world.unit[a], self.world.unit[b]);
                    put(self, a, y, undo);
                    put(self, b, x, undo);
                }
            }
        } else if u < 0.72 {
            let v = self.rng.below(n);
            let b = self.world.unit[v];
            if free(self, v) && timed(b) {
                let d = self.rng.below(if is_torch(b) { 5 } else { 4 });
                put(self, v, with_dir(b, d), undo);
            }
        } else if u < 0.90 {
            let v = self.rng.below(n);
            let c = self.p.geo.coord(v);
            if let Some(b) = self.p.geo.index([c[0], c[1] - 1, c[2]]) {
                if free(self, v) && free(self, b) {
                    let x = self.pick();
                    put(self, v, x, undo);
                    let below = [SOLID, SOLID, GLASS][self.rng.below(3)];
                    put(self, b, below, undo);
                }
            }
        } else if u < 0.95 {
            for _ in 0..2 {
                let v = self.rng.below(n);
                if free(self, v) {
                    let b = self.pick();
                    put(self, v, b, undo);
                }
            }
        } else if !self.ports.is_empty() {
            let k = self.rng.below(self.ports.len());
            let c = self.p.in_cells[k][self.rng.below(self.p.in_cells[k].len())];
            if !self.ports.contains(&c) && self.p.fixed[c].is_none() {
                *port_undo = Some((k, self.ports[k]));
                self.ports[k] = c;
                put(self, c, DUST, undo);
            }
        }
    }
}

fn to_json(p: &Prepared, unit: &[u8], ports: &[usize], s: &Score, e: f64, stats: &str) -> String {
    let mut blocks = vec![];
    for (v, &b) in unit.iter().enumerate() {
        if b != AIR {
            let c = p.geo.coord(v);
            let (t, d, k) = describe(b);
            blocks.push(format!("[{},{},{},\"{}\",\"{}\",{},0]", c[0], c[1], c[2], t, d, k));
        }
    }
    let at = |names: &[PortJob], cells: &[usize]| {
        names.iter().zip(cells).map(|(n, &v)| {
            let c = p.geo.coord(v);
            format!("\"{}\":[{},{},{}]", n.name, c[0], c[1], c[2])
        }).collect::<Vec<_>>().join(",")
    };
    format!("{{\"cost\":{:.3},\"latency_gt\":{},\"inputs\":{{{}}},\"outputs\":{{{}}},\"blocks\":[{}],{}}}", e, s.latency,
            at(&p.job.inputs, ports), at(&p.job.outputs, &s.out_cell), blocks.join(","), stats)
}

fn raw_blocks(p: &Prepared, raw: &[RawBlock]) -> Vec<u8> {
    let mut b = vec![AIR; p.geo.n()];
    for (x, y, z, t, d, k) in raw {
        b[p.geo.index([*x, *y, *z]).expect("start block outside the box")] = parse(t, d, *k);
    }
    b
}

pub fn run_file(path: &str) {
    let job: Job = serde_json::from_str(&std::fs::read_to_string(path).expect("cannot read job")).expect("bad job");
    let p = prepare(job);
    let stop = AtomicBool::new(false);
    let evals = AtomicU64::new(0);
    let found = AtomicU64::new(0);
    let best = Mutex::new(f64::INFINITY);
    let t0 = Instant::now();
    let limit = Duration::from_secs_f64(p.job.seconds);
    std::thread::scope(|sc| {
        for th in 0..p.job.threads {
            let (p, stop, evals, found, best) = (&p, &stop, &evals, &found, &best);
            sc.spawn(move || worker(p, th as u64, stop, evals, found, best, t0, limit));
        }
    });
    eprintln!("done: {} evaluations, {:.1} s, {} solutions", evals.load(Ordering::Relaxed),
              t0.elapsed().as_secs_f64(), found.load(Ordering::Relaxed));
}

#[allow(clippy::too_many_arguments)]
fn worker(p: &Prepared, th: u64, stop: &AtomicBool, evals: &AtomicU64, found: &AtomicU64, best: &Mutex<f64>,
          t0: Instant, limit: Duration) {
    let mut s = Searcher::new(p, p.job.seed * 1000 + th + 1);
    let start = (!p.job.start.is_empty()).then(|| raw_blocks(p, &p.job.start));
    let start_ports: Vec<usize> = p.job.start_ports.iter().map(|&c| p.geo.index(c).unwrap()).collect();
    let mut undo = vec![];
    let mut round = 0u64;
    let mut elite: Option<(f64, Vec<u8>, Vec<usize>)> = None;
    while !stop.load(Ordering::Relaxed) {
        round += 1;
        let mut hot = p.job.t_hi;
        match (&elite, &start) {
            (Some((_, b, q)), _) if round % 2 == 0 => {
                let (b, q) = (b.clone(), q.clone());
                s.load(&b, &q);
                hot = p.job.t_hi * 0.4;
            }
            (_, Some(b)) => s.load(b, &start_ports),
            _ => s.randomise(),
        }
        let mut cur = s.cost(f64::INFINITY).0;
        let mut low = cur;
        let cool = (p.job.t_lo / hot).powf(1.0 / p.job.sweep as f64);
        let mut temp = hot;
        for it in 0..p.job.sweep {
            temp *= cool;
            if it & 1023 == 0 {
                evals.fetch_add(1024, Ordering::Relaxed);
                if stop.load(Ordering::Relaxed) || t0.elapsed() > limit {
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
            }
            undo.clear();
            let mut port_undo = None;
            s.propose(&mut undo, &mut port_undo);
            if undo.is_empty() {
                continue;
            }
            let bound = if cur.is_finite() { cur - temp * s.rng.unit().max(1e-12).ln() } else { f64::INFINITY };
            let (e, sol) = s.cost(bound);
            if e <= bound && e.is_finite() {
                cur = e;
                low = low.min(e);
                if let Some(sc) = sol {
                    if elite.as_ref().map_or(true, |x| e < x.0 - 1e-9) {
                        elite = Some((e, s.world.unit.clone(), s.ports.clone()));
                    }
                    let mut b = best.lock().unwrap();
                    if e < *b - 1e-9 {
                        *b = e;
                        println!("{}", to_json(p, &s.world.unit, &s.ports, &sc, e, &format!(
                            "\"seconds\":{:.1},\"evaluations\":{},\"thread\":{},\"round\":{}",
                            t0.elapsed().as_secs_f64(), evals.load(Ordering::Relaxed), th, round)));
                        let k = found.fetch_add(1, Ordering::Relaxed) + 1;
                        if p.job.stop_after > 0 && k >= p.job.stop_after || p.job.stop_when_clear && s.edge == 0.0 {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                }
            } else {
                for &(v, b) in undo.iter().rev() {
                    s.world.set(v, b);
                }
                if let Some((k, old)) = port_undo {
                    s.ports[k] = old;
                }
            }
        }
        if p.job.verbose {
            eprintln!("[{th}] round {round}: final {cur:.2}, lowest {low:.2}, {:.0} s", t0.elapsed().as_secs_f64());
        }
    }
}

/// Cost breakdown of the start layout (for debugging job files).
pub fn score_file(path: &str) {
    let job: Job = serde_json::from_str(&std::fs::read_to_string(path).expect("cannot read job")).expect("bad job");
    let p = prepare(job);
    let mut s = Searcher::new(&p, 1);
    let ports: Vec<usize> = p.job.start_ports.iter().map(|&c| p.geo.index(c).unwrap()).collect();
    s.load(&raw_blocks(&p, &p.job.start), &ports);
    let st = s.static_cost();
    s.choose_nodes();
    let f = s.functional(None, f64::INFINITY);
    let (e, sol) = s.cost(f64::INFINITY);
    println!("{{\"static\":{st:.2},\"couplings\":{},\"unsupported\":{},\"functional\":{},\"latency_gt\":{},\"cost\":{e:.2},\"solved\":{}}}",
             s.net.couplings, s.net.unsupported, f.func, f.latency, sol.is_some());
}

/// Print, for every gt of every run, the level of each dust and part (deterministic order).
pub fn trace_file(path: &str) {
    let job: Job = serde_json::from_str(&std::fs::read_to_string(path).expect("cannot read job")).expect("bad job");
    let p = prepare(job);
    let mut s = Searcher::new(&p, 1);
    let ports: Vec<usize> = p.job.start_ports.iter().map(|&c| p.geo.index(c).unwrap()).collect();
    s.load(&raw_blocks(&p, &p.job.start), &ports);
    s.static_cost();
    println!("{{\"couplings\":{},\"unsupported\":{}}}", s.net.couplings, s.net.unsupported);
    for run in &p.job.runs {
        s.sim.reset(&s.net, &run.init);
        let mut segs = vec![(run.init.clone(), run.settle)];
        segs.extend(run.segs.iter().map(|x| (x.lv.clone(), x.gt)));
        for (lv, gt) in segs {
            for _ in 0..gt {
                s.sim.play(&s.net, &lv, 1, u32::MAX);
                let row: Vec<String> = s.nodes.iter().enumerate().map(|(i, &(v, _))| {
                    let c = p.geo.coord(v);
                    let x = s.read(i);
                    format!("[{},{},{},{}]", c[0], c[1], c[2], x)
                }).collect();
                println!("[{}]", row.join(","));
            }
        }
    }
}
