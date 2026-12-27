//! Place and route: find blocks whose compiled netlist is a wanted one.
//!
//! The parts of the netlist are always present; annealing moves them around together with free
//! blocks (solids, glass, dust). Connections that are missing cost their routing distance, unwanted
//! ones cost a fixed fee. A layout with exactly the wanted connections is then judged on behaviour
//! with its real dust losses and update priorities, so the result never relies on the abstract model.

use crate::blocks::*;
use crate::judge::*;
use crate::netlist::{kind_of, RawPart};
use crate::job::{mode, Mode, PortJob, RawBlock, Run, TilingJob};
use crate::sim::Rng;
use crate::world::*;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Deserialize, Clone)]
struct Target {
    parts: Vec<RawPart>,
    /// per output: (source, loss); sources beyond the parts are ports
    outs: Vec<Vec<(u8, u8)>>,
}

#[derive(Deserialize, Clone)]
struct LayoutJob {
    dims: [i32; 3],
    tiling: TilingJob,
    netlists: Vec<Target>,
    inputs: Vec<PortJob>,
    outputs: Vec<PortJob>,
    #[serde(default)]
    link: Vec<(usize, usize)>,
    runs: Vec<Run>,
    #[serde(default)]
    fixed: Vec<RawBlock>,
    #[serde(default)]
    palette: BTreeMap<String, f64>,
    seconds: f64,
    threads: usize,
    #[serde(default)]
    seed: u64,
    sweep: u64,
    t_hi: f64,
    t_lo: f64,
    #[serde(default = "eight")]
    robust: u64,
    #[serde(default)]
    stop_after: u64,
    #[serde(default = "w_block")]
    w_block: f64,
    #[serde(default)]
    w_edge: [f64; 6],
    /// report how close the best round came
    #[serde(default)]
    verbose: bool,
    /// also print the cheapest layout of every round that found no solution
    #[serde(default)]
    near: bool,
}
fn eight() -> u64 { 8 }
fn w_block() -> f64 { 0.05 }

const FREE: u8 = 255;
const MISSING: f64 = 5.0;
const EXTRA: f64 = 6.0;

/// Wanted sources of one pin as a bit set over labels (parts first, then ports).
#[derive(Clone, Default)]
struct Goal {
    kind: Vec<Kind>,
    delay: Vec<u8>,
    rear: Vec<u64>,
    side: Vec<u64>,
    rc: Vec<u8>,
    sc: Vec<u8>,
    outs: Vec<u64>,
    /// wanted dust losses of the comparator pins, a hint only
    loss: Vec<[Vec<(u8, u8)>; 2]>,
}

struct Prepared {
    job: LayoutJob,
    geo: Geometry,
    goals: Vec<Goal>,
    modes: Vec<Mode>,
    in_cells: Vec<Vec<usize>>,
    out_ok: Vec<Vec<bool>>,
    out_at: Vec<Vec<[i32; 3]>>,
    fixed: Vec<Option<u8>>,
    pal: Vec<(u8, f64)>,
}

fn bits(v: &[(u8, u8)]) -> u64 {
    v.iter().fold(0, |a, x| a | 1 << x.0)
}

fn prepare(job: LayoutJob) -> Prepared {
    let geo = Geometry::new(job.dims, &job.tiling.copies);
    let n = geo.n();
    let goals = job.netlists.iter().map(|t| {
        let mut g = Goal::default();
        for p in &t.parts {
            g.kind.push(kind_of(&p.0));
            g.delay.push(p.1);
            g.rear.push(bits(&p.2));
            g.rc.push(p.3);
            g.side.push(bits(&p.4));
            g.sc.push(p.5);
            g.loss.push([p.2.clone(), p.4.clone()]);
        }
        g.outs = t.outs.iter().map(|o| bits(o)).collect();
        g
    }).collect();
    let cells = |p: &PortJob, any: fn(i32) -> bool| -> Vec<usize> {
        match &p.cells {
            Some(c) => c.iter().map(|&c| geo.index(c).expect("port cell outside the box")).collect(),
            None => (0..n).filter(|&v| any(geo.coord(v)[1])).collect(),
        }
    };
    let in_cells = job.inputs.iter().map(|p| cells(p, |y| y > 0)).collect();
    let mut out_ok = vec![];
    let mut out_at = vec![];
    for p in &job.outputs {
        let c = cells(p, |_| true);
        let mut ok = vec![false; n];
        c.iter().for_each(|&v| ok[v] = true);
        out_ok.push(ok);
        out_at.push(c.iter().map(|&v| geo.coord(v)).collect());
    }
    let mut fixed = vec![None; n];
    for (x, y, z, t, d, k) in &job.fixed {
        fixed[geo.index([*x, *y, *z]).expect("fixed block outside the box")] = Some(parse(t, d, *k));
    }
    let mut pal: Vec<(u8, f64)> = job.palette.iter().filter(|p| *p.1 > 0.0).map(|(k, &w)| (parse(k, "U", 1), w)).collect();
    let total: f64 = pal.iter().map(|p| p.1).sum();
    let mut acc = 0.0;
    for p in pal.iter_mut() {
        acc += p.1 / total;
        p.1 = acc;
    }
    let modes = job.outputs.iter().map(|o| mode(&o.mode)).collect();
    Prepared { geo, goals, modes, in_cells, out_ok, out_at, fixed, pal, job }
}

fn dist(a: [i32; 3], b: [i32; 3]) -> i32 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()
}
fn shift(a: [i32; 3], d: usize) -> [i32; 3] {
    [a[0] + VEC[d][0], a[1] + VEC[d][1], a[2] + VEC[d][2]]
}

struct Placer<'p> {
    p: &'p Prepared,
    world: World<'p>,
    label: Vec<u8>,
    at: Vec<usize>,
    ports: Vec<usize>,
    net: Net,
    judge: Judge,
    rng: Rng,
    /// (voxel, block, label) before the current move
    undo: Vec<(usize, u8, u8)>,
    port_undo: Vec<(usize, usize)>,
    // scratch: signals of dusts as label sets, and where each source can be tapped
    dust_bits: Vec<u64>,
    dust_at: Vec<[i32; 3]>,
}

struct Solution {
    out: Vec<usize>,
    latency: u32,
}

impl<'p> Placer<'p> {
    fn new(p: &'p Prepared, seed: u64) -> Self {
        Placer { p, world: World::new(&p.geo), label: vec![FREE; p.geo.n()], at: vec![], ports: vec![], net: Net::new(),
                 judge: Judge::new(p.job.outputs.len()), rng: Rng::new(seed), undo: vec![], port_undo: vec![],
                 dust_bits: vec![], dust_at: vec![] }
    }

    fn set(&mut self, v: usize, b: u8, l: u8) {
        self.world.set(v, b);
        self.label[v] = l;
        if l != FREE {
            self.at[l as usize] = v;
        }
    }
    fn put(&mut self, v: usize, b: u8, l: u8) {
        self.undo.push((v, self.world.unit[v], self.label[v]));
        self.set(v, b, l);
    }
    fn free(&self, v: usize) -> bool {
        self.label[v] == FREE && self.p.fixed[v].is_none() && !self.ports.contains(&v)
    }
    fn pick(&mut self) -> u8 {
        let u = self.rng.unit();
        for &(c, a) in &self.p.pal {
            if u < a {
                return c;
            }
        }
        AIR
    }
    fn code(&mut self, g: &Goal, i: usize) -> u8 {
        match g.kind[i] {
            Kind::Torch => TORCH0 + self.rng.below(5) as u8,
            Kind::Rep => REP0 + 4 * self.rng.below(4) as u8 + g.delay[i] - 1,
            Kind::Cmp => CMP0 + self.rng.below(4) as u8,
            Kind::Sub => SUB0 + self.rng.below(4) as u8,
        }
    }

    /// Random start; false if the box cannot even hold the parts.
    fn randomise(&mut self, g: &Goal) -> bool {
        let n = self.p.geo.n();
        self.ports.clear();
        self.at = vec![0; g.kind.len()];
        for v in 0..n {
            let b = match self.p.fixed[v] {
                Some(b) => b,
                None => self.pick(),
            };
            self.set(v, b, FREE);
        }
        for k in 0..self.p.in_cells.len() {
            for tries in 0.. {
                let c = self.p.in_cells[k][self.rng.below(self.p.in_cells[k].len())];
                if !self.ports.contains(&c) {
                    self.ports.push(c);
                    self.set(c, DUST, FREE);
                    break;
                }
                if tries > 200 {
                    return false;
                }
            }
        }
        for i in 0..g.kind.len() {
            for tries in 0.. {
                let v = self.rng.below(n);
                if self.free(v) {
                    let b = self.code(g, i);
                    self.set(v, b, i as u8);
                    break;
                }
                if tries > 500 {
                    return false;
                }
            }
        }
        true
    }

    fn propose(&mut self, g: &Goal) {
        let n = self.p.geo.n();
        let u = self.rng.unit();
        let near = |s: &mut Self, v: usize| {
            let mut c = s.p.geo.coord(v);
            for _ in 0..1 + s.rng.below(2) {
                c = shift(c, s.rng.below(6));
            }
            s.p.geo.index(c)
        };
        if u < 0.28 && !g.kind.is_empty() {
            // move a part, swapping with whatever is there
            let i = self.rng.below(g.kind.len());
            let old = self.at[i];
            let v = if self.rng.unit() < 0.6 { near(self, old) } else { Some(self.rng.below(n)) };
            let Some(v) = v else { return };
            if self.p.fixed[v].is_some() || self.ports.contains(&v) || v == old {
                return;
            }
            let (b, l) = (self.world.unit[v], self.label[v]);
            let new = if self.rng.unit() < 0.4 { self.world.unit[old] } else { self.code(g, i) };
            let left = if l == FREE && self.rng.unit() < 0.3 { self.pick() } else { b };
            self.put(old, left, l);
            self.put(v, new, i as u8);
            self.hold(v, new);
        } else if u < 0.38 && !g.kind.is_empty() {
            let i = self.rng.below(g.kind.len());
            let v = self.at[i];
            let b = self.code(g, i);
            self.put(v, b, i as u8);
            self.hold(v, b);
        } else if u < 0.68 {
            let v = self.rng.below(n);
            if self.free(v) {
                let b = self.pick();
                self.put(v, b, FREE);
            }
        } else if u < 0.80 {
            let v = self.rng.below(n);
            if self.free(v) {
                self.put(v, DUST, FREE);
                self.hold(v, DUST);
            }
        } else if u < 0.90 {
            let a = self.rng.below(n);
            if let Some(b) = near(self, a) {
                let ok = |s: &Self, v: usize| s.p.fixed[v].is_none() && !s.ports.contains(&v);
                if a != b && ok(self, a) && ok(self, b) {
                    let (x, y) = ((self.world.unit[a], self.label[a]), (self.world.unit[b], self.label[b]));
                    self.put(a, y.0, y.1);
                    self.put(b, x.0, x.1);
                }
            }
        } else if u < 0.95 {
            for _ in 0..2 {
                let v = self.rng.below(n);
                if self.free(v) {
                    let b = self.pick();
                    self.put(v, b, FREE);
                }
            }
        } else if !self.ports.is_empty() {
            let k = self.rng.below(self.ports.len());
            let c = self.p.in_cells[k][self.rng.below(self.p.in_cells[k].len())];
            if !self.ports.contains(&c) && self.p.fixed[c].is_none() {
                let old = self.ports[k];
                let (b, l) = (self.world.unit[c], self.label[c]);
                self.port_undo.push((k, old));
                self.ports[k] = c;
                self.put(old, b, l);
                self.put(c, DUST, FREE);
                self.hold(c, DUST);
            }
        }
    }

    /// Often give a block the support it needs.
    fn hold(&mut self, v: usize, b: u8) {
        if self.rng.unit() < 0.35 {
            return;
        }
        let d = if is_torch(b) { OPP[dir(b)] } else { D };
        if let Some(s) = self.p.geo.index(shift(self.p.geo.coord(v), d)) {
            if self.free(s) && !(if is_torch(b) { conducts(self.world.unit[s]) } else { is_floor(self.world.unit[s]) }) {
                let f = if is_torch(b) || self.rng.unit() < 0.65 { SOLID } else { GLASS };
                self.put(s, f, FREE);
            }
        }
    }

    fn revert(&mut self) {
        while let Some((v, b, l)) = self.undo.pop() {
            self.set(v, b, l);
        }
        while let Some((k, old)) = self.port_undo.pop() {
            self.ports[k] = old;
        }
    }

    /// Sources of `r` as labels.
    fn labels(&self, r: &Reads) -> u64 {
        let nc = self.net.nc;
        let mut b = 0;
        for i in 0..r.n as usize {
            let s = r.item[i].0 as usize;
            b |= if s < nc { 1u64 << self.label[self.p.geo.owner[self.net.comp_cell[s]]] } else { 1 << s };
        }
        b
    }

    /// Smallest detour that would bring source `s` to one of `pins`, using only wires without other signals.
    fn route(&self, s: usize, want: u64, pins: &[[i32; 3]], direct_only: bool) -> f64 {
        let g = &self.p.geo;
        let nc = self.net.nc;
        let mut best = 12;
        let mut near = |c: [i32; 3], add: i32| {
            for &q in pins {
                best = best.min(dist(c, q) + add);
            }
        };
        if s < nc {
            let c = g.coord(self.at[s]);
            let b = self.world.unit[self.at[s]];
            if is_torch(b) {
                near(c, 0);
            } else {
                near(shift(c, dir(b)), 0);
            }
        } else {
            near(g.coord(self.ports[s - nc]), 0);
        }
        if !direct_only {
            for i in 0..self.dust_bits.len() {
                if self.dust_bits[i] >> s & 1 == 1 && self.dust_bits[i] & !want == 0 {
                    near(self.dust_at[i], 0);
                }
            }
        }
        best as f64
    }

    fn pin(&self, have: u64, want: u64, hc: u8, wc: u8, pins: &[[i32; 3]], direct: bool) -> f64 {
        let mut e = EXTRA * (have & !want).count_ones() as f64;
        let mut miss = want & !have;
        while miss != 0 {
            let s = miss.trailing_zeros() as usize;
            miss &= miss - 1;
            e += MISSING + 0.8 * self.route(s, want, pins, direct);
        }
        if hc != wc {
            e += if (hc > 0) == (wc > 0) { 1.0 } else { 4.0 };
        }
        e
    }

    fn cost(&mut self, g: &Goal, limit: f64) -> (f64, Option<Solution>) {
        let p = self.p;
        let geo = &p.geo;
        let nc = g.kind.len();
        let link = p.job.link.first().map(|l| self.ports[l.1]);
        self.world.compile(&self.ports, link, &mut self.net);
        if self.net.too_big {
            return (f64::INFINITY, None);
        }
        let mut e = self.net.couplings as f64 * 5.0 + self.net.unsupported as f64 * 4.0;
        let unit = &self.world.unit;
        let clashes = geo.overlap.iter().filter(|&&(a, b)| unit[a] != AIR && unit[b] != AIR).count();
        e += clashes as f64 * 6.0;
        for v in 0..geo.n() {
            let b = self.world.unit[v];
            if b != AIR {
                e += p.job.w_block * if b == GLASS || b == SLAB { 1.3 } else { 1.0 };
                if p.job.w_edge != [0.0; 6] {
                    let c = geo.coord(v);
                    for i in 0..3 {
                        if c[i] == 0 { e += p.job.w_edge[2 * i] }
                        if c[i] == geo.dims[i] - 1 { e += p.job.w_edge[2 * i + 1] }
                    }
                }
            }
        }
        if e > limit {
            return (f64::INFINITY, None);
        }
        self.dust_bits.clear();
        self.dust_at.clear();
        for i in 0..self.net.dust_cell.len() {
            let b = self.labels(&self.net.dust[i]);
            self.dust_bits.push(b);
            self.dust_at.push(geo.coord(geo.owner[self.net.dust_cell[i]]));
        }
        let mut wrong = 0.0;
        for i in 0..nc {
            let v = self.at[i];
            let b = self.world.unit[v];
            let c = geo.coord(v);
            let id = self.world.node_id(v) as usize;
            let d = dir(b);
            let (rear, side) = (&self.net.rear[id], &self.net.side[id]);
            wrong += self.pin(self.labels(rear), g.rear[i], rear.cons, g.rc[i], &[shift(c, OPP[d])], false);
            if g.kind[i] != Kind::Torch {
                let s = SIDES[d];
                let lock = g.kind[i] == Kind::Rep;
                let pins = if lock { [c, c] } else { [shift(c, s[0]), shift(c, s[1])] };
                wrong += self.pin(self.labels(side), g.side[i], side.cons, g.sc[i], &pins, lock);
            }
            if e + wrong > limit {
                return (f64::INFINITY, None);
            }
        }
        // outputs: a dust or part in an allowed cell carrying exactly the wanted signal
        let mut picks: Vec<Vec<usize>> = vec![];
        for o in 0..g.outs.len() {
            let want = g.outs[o];
            let mut ok: Vec<usize> = vec![];
            let linked = p.job.link.iter().find(|l| l.0 == o);
            if let Some(l) = linked {
                // everything the neighbours feed into the linked port must be this output
                let port = geo.coord(self.ports[l.1]);
                let t = p.job.tiling.step;
                let mut have = 0u64;
                for &v in &self.net.link_src {
                    if self.label[v] != FREE {
                        have |= 1 << self.label[v];
                    } else if let Some(i) = self.dust_at.iter().position(|&c| c == geo.coord(v)) {
                        have |= self.dust_bits[i];
                    }
                    ok.push(v);
                }
                wrong += self.pin(have, want, 0, 0, &[[port[0] + t[0], port[1] + t[1], port[2] + t[2]]], false);
                ok.truncate(1);
            } else {
                let mut far = 12;
                let mut see = |v: usize, c: [i32; 3], add: i32| {
                    if p.out_ok[o][v] && add == 0 {
                        ok.push(v);
                    } else {
                        far = p.out_at[o].iter().map(|&q| dist(c, q) + add).min().unwrap_or(12).min(far);
                    }
                };
                for i in 0..self.dust_bits.len() {
                    if self.dust_bits[i] == want {
                        see(geo.owner[self.net.dust_cell[i]], self.dust_at[i], 0);
                    }
                }
                if want.count_ones() == 1 && (want.trailing_zeros() as usize) < nc {
                    let v = self.at[want.trailing_zeros() as usize];
                    let b = self.world.unit[v];
                    let c = geo.coord(v);
                    // a repeater or comparator can only be tapped in front, so it must point outwards
                    let open = is_torch(b) || geo.index(shift(c, dir(b))).is_none();
                    let hidden = p.job.outputs[o].dust_only || !open;
                    see(v, if is_torch(b) { c } else { shift(c, dir(b)) }, hidden as i32);
                }
                if ok.is_empty() {
                    wrong += MISSING + 0.8 * far as f64;
                    // several sources that are not joined anywhere yet
                    let any = self.dust_bits.iter().any(|&b| b == want);
                    if want.count_ones() > 1 && !any {
                        let mut m = want;
                        let a = m.trailing_zeros() as usize;
                        m &= m - 1;
                        while m != 0 {
                            let s = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let c = if a < nc { geo.coord(self.at[a]) } else { geo.coord(self.ports[a - nc]) };
                            wrong += 1.0 + 0.8 * self.route(s, want, &[c], false);
                        }
                    }
                }
            }
            picks.push(ok);
        }
        e += wrong;
        if e > limit {
            return (f64::INFINITY, None);
        }
        if wrong > 0.0 || picks.iter().any(|q| q.is_empty()) {
            return (e, None);
        }
        // structure is right: does it behave, with these losses and priorities?
        let mut off = 0;
        for i in 0..nc {
            if matches!(g.kind[i], Kind::Cmp | Kind::Sub) {
                let id = self.world.node_id(self.at[i]) as usize;
                for (r, w) in [(&self.net.rear[id], &g.loss[i][0]), (&self.net.side[id], &g.loss[i][1])] {
                    for q in &r.item[..r.n as usize] {
                        let l = if q.0 as usize >= nc { q.0 } else { self.label[geo.owner[self.net.comp_cell[q.0 as usize]]] };
                        off += w.iter().find(|x| x.0 == l).map_or(0, |x| (x.1 as i32 - q.1 as i32).abs());
                    }
                }
            }
        }
        let cands: Vec<Vec<Cand>> = picks.iter().map(|q| q.iter().map(|&v| {
            let id = self.world.node_id(v);
            let r = if self.label[v] != FREE {
                let mut r = Reads::EMPTY;
                r.add(id, 0);
                r
            } else {
                self.net.dust[id as usize]
            };
            (r, 0)
        }).collect()).collect();
        let v = self.judge.run(&self.net, &cands, &p.modes, &p.job.runs, None, f64::INFINITY);
        let mut bad = v.cost;
        if bad == 0 {
            let chosen: Vec<Reads> = cands.iter().zip(&v.pick).map(|(c, &i)| c[i].0).collect();
            bad = self.judge.robust(&self.net, &chosen, &p.modes, &p.job.runs, p.job.robust, &mut self.rng);
        }
        if bad > 0 {
            return (e + 1.0 + (bad as f64 * 0.05).min(3.0) + (off as f64 * 0.4).min(3.0), None);
        }
        if self.net.couplings > 0 || self.net.unsupported > 0 || clashes > 0 {
            return (e, None);
        }
        (e, Some(Solution { out: picks.iter().zip(&v.pick).map(|(q, &i)| q[i]).collect(), latency: v.latency }))
    }
}

pub fn run_file(path: &str) {
    let job: LayoutJob = serde_json::from_str(&std::fs::read_to_string(path).expect("cannot read job")).expect("bad job");
    let p = prepare(job);
    let stop = AtomicBool::new(false);
    let evals = AtomicU64::new(0);
    let best = Mutex::new((f64::INFINITY, 0u64));
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for th in 0..p.job.threads {
            let (p, stop, evals, best) = (&p, &stop, &evals, &best);
            sc.spawn(move || worker(p, th as u64, stop, evals, best, t0));
        }
    });
    eprintln!("done: {} evaluations, {:.1} s, {} solutions", evals.load(Ordering::Relaxed), t0.elapsed().as_secs_f64(),
              best.lock().unwrap().1);
}

fn worker(p: &Prepared, th: u64, stop: &AtomicBool, evals: &AtomicU64, best: &Mutex<(f64, u64)>, t0: Instant) {
    let mut s = Placer::new(p, p.job.seed * 1000 + th + 1);
    let mut round = th as usize;
    // (lowest cost seen, tries) per netlist: half of the rounds go to the most promising ones
    let mut score: Vec<f64> = vec![f64::INFINITY; p.goals.len()];
    while !stop.load(Ordering::Relaxed) {
        let gi = if round / p.job.threads >= p.goals.len().div_ceil(p.job.threads) && round & 1 == 0 {
            (0..4).map(|_| s.rng.below(p.goals.len())).min_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap()
        } else {
            round % p.goals.len()
        };
        round += p.job.threads;
        let g = &p.goals[gi];
        if !s.randomise(g) {
            continue;
        }
        let mut cur = s.cost(g, f64::INFINITY).0;
        let mut low = cur;
        let mut near: Option<(Vec<u8>, Vec<usize>, Vec<usize>)> = None;
        let mut solved = false;
        let cool = (p.job.t_lo / p.job.t_hi).powf(1.0 / p.job.sweep as f64);
        let mut temp = p.job.t_hi;
        for it in 0..p.job.sweep {
            temp *= cool;
            if it & 1023 == 0 {
                evals.fetch_add(1024, Ordering::Relaxed);
                if stop.load(Ordering::Relaxed) || t0.elapsed().as_secs_f64() > p.job.seconds {
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
            }
            s.undo.clear();
            s.port_undo.clear();
            s.propose(g);
            if s.undo.is_empty() {
                continue;
            }
            let bound = if cur.is_finite() { cur - temp * s.rng.unit().max(1e-12).ln() } else { f64::INFINITY };
            let (e, sol) = s.cost(g, bound);
            if e > bound || !e.is_finite() {
                s.revert();
                continue;
            }
            cur = e;
            if p.job.near && e < low && 2 * it > p.job.sweep {
                near = Some((s.world.unit.clone(), s.at.clone(), s.ports.clone()));
            }
            low = low.min(e);
            if let Some(sol) = sol {
                solved = true;
                let mut b = best.lock().unwrap();
                if e < b.0 - 1e-9 {
                    b.0 = e;
                    b.1 += 1;
                    println!("{}", to_json(p, &s.world.unit, &s.ports, &sol, e, &format!(
                        "\"seconds\":{:.1},\"evaluations\":{},\"thread\":{},\"round\":{},\"netlist\":{}",
                        t0.elapsed().as_secs_f64(), evals.load(Ordering::Relaxed), th, round, gi)));
                    if p.job.stop_after > 0 && b.1 >= p.job.stop_after {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        if let (false, Some((unit, at, ports))) = (solved, near) {
            let cells = |v: &[usize]| format!("{:?}", v.iter().map(|&v| p.geo.coord(v)).collect::<Vec<_>>());
            println!("{{\"near\":{low:.3},\"netlist\":{gi},\"parts\":{},\"ports\":{},\"blocks\":[{}]}}", cells(&at),
                     cells(&ports), blocks_json(p, &unit));
        }
        score[gi] = score[gi].min(low);
        if p.job.verbose {
            eprintln!("thread {th} netlist {gi} lowest {low:.1}");
        }
    }
}

fn blocks_json(p: &Prepared, unit: &[u8]) -> String {
    let mut blocks = vec![];
    for (v, &b) in unit.iter().enumerate() {
        if b != AIR {
            let c = p.geo.coord(v);
            let (t, d, k) = describe(b);
            blocks.push(format!("[{},{},{},\"{}\",\"{}\",{},0]", c[0], c[1], c[2], t, d, k));
        }
    }
    blocks.join(",")
}

fn to_json(p: &Prepared, unit: &[u8], ports: &[usize], s: &Solution, e: f64, stats: &str) -> String {
    let at = |names: &[PortJob], cells: &[usize]| {
        names.iter().zip(cells).map(|(n, &v)| {
            let c = p.geo.coord(v);
            format!("\"{}\":[{},{},{}]", n.name, c[0], c[1], c[2])
        }).collect::<Vec<_>>().join(",")
    };
    format!("{{\"cost\":{:.3},\"latency_gt\":{},\"inputs\":{{{}}},\"outputs\":{{{}}},\"blocks\":[{}],{}}}", e, s.latency,
            at(&p.job.inputs, ports), at(&p.job.outputs, &s.out), blocks_json(p, unit), stats)
}
