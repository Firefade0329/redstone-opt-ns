//! The unit cell embedded in its periodic surroundings, and its compilation to a flat netlist.

use crate::blocks::*;
use crate::job::CopyJob;

const R: i32 = 3; // margin around the unit cell seen by redstone reads
pub const MAX_COMPS: usize = 48;
pub const MAX_SRC: usize = 56;

pub struct Geometry {
    pub dims: [i32; 3],
    pub step: [i32; 6],
    /// extended cell -> copy number (0 = home), EMPTY for empty space; the first claim where boxes overlap
    pub copy: Vec<i8>,
    /// extended cell -> unit voxel, likewise
    pub owner: Vec<usize>,
    /// extended cell -> everything that can fill it: (unit voxel, copy, reflected along x, reflected along z)
    pub claims: Vec<Vec<(usize, i8, bool, bool)>>,
    /// unit voxel -> its extended home cell
    pub home: Vec<usize>,
    /// unit voxel -> the extended cells of all its images
    pub images: Vec<Vec<usize>>,
    /// two voxels of different copies fall on the same cell
    pub overlap: Vec<(usize, usize)>,
}

pub const EMPTY: i8 = i8::MAX;

impl Geometry {
    pub fn new(dims: [i32; 3], copies: &[CopyJob]) -> Geometry {
        let ext = [dims[0] + 2 * R, dims[1] + 2 * R, dims[2] + 2 * R];
        let idx = |x: i32, y: i32, z: i32| ((y * ext[2] + z) * ext[0] + x) as usize;
        let step = [-ext[0], ext[0], 1, -1, ext[2] * ext[0], -ext[2] * ext[0]];
        let n_ext = (ext[0] * ext[1] * ext[2]) as usize;
        let n = (dims[0] * dims[1] * dims[2]) as usize;
        let mut g = Geometry {
            dims, step, copy: vec![EMPTY; n_ext], owner: vec![usize::MAX; n_ext], home: vec![0; n], images: vec![vec![]; n],
            claims: vec![vec![]; n_ext], overlap: vec![],
        };
        for &(k, mx, mz, off) in std::iter::once(&(0, false, false, [0; 3])).chain(copies) {
            for v in 0..n {
                let [x, y, z] = g.coord(v);
                let p = [if mx { -x } else { x } + off[0], y + off[1], if mz { -z } else { z } + off[2]];
                let q = [p[0] + R, p[1] + R, p[2] + R];
                if (0..3).any(|i| q[i] < 0 || q[i] >= ext[i]) {
                    continue;
                }
                let e = idx(q[0], q[1], q[2]);
                g.claims[e].push((v, k, mx, mz));
                g.images[v].push(e);
                if g.owner[e] != usize::MAX {
                    if k != 0 {
                        let pair = (g.owner[e].min(v), g.owner[e].max(v));
                        if !g.overlap.contains(&pair) {
                            g.overlap.push(pair);
                        }
                    }
                    continue;
                }
                g.owner[e] = v;
                g.copy[e] = k;
                if k == 0 {
                    g.home[v] = e;
                }
            }
        }
        g
    }
    pub fn n(&self) -> usize {
        self.home.len()
    }
    /// unit voxel index -> coordinates (x fastest, then z, then y)
    pub fn coord(&self, v: usize) -> [i32; 3] {
        let v = v as i32;
        [v % self.dims[0], v / (self.dims[0] * self.dims[2]), v / self.dims[0] % self.dims[2]]
    }
    pub fn index(&self, c: [i32; 3]) -> Option<usize> {
        if (0..3).any(|i| c[i] < 0 || c[i] >= self.dims[i]) {
            return None;
        }
        Some(((c[1] * self.dims[2] + c[2]) * self.dims[0] + c[0]) as usize)
    }
}

/// max(cons, level[src] - loss)
#[derive(Clone, Copy)]
pub struct Reads {
    pub cons: u8,
    pub n: u8,
    pub item: [(u8, u8); 20],
}
impl Reads {
    pub const EMPTY: Reads = Reads { cons: 0, n: 0, item: [(0, 0); 20] };
    #[inline]
    pub fn add(&mut self, src: u8, loss: u8) {
        for i in 0..self.n as usize {
            if self.item[i].0 == src {
                if loss < self.item[i].1 {
                    self.item[i].1 = loss;
                }
                return;
            }
        }
        if (self.n as usize) < self.item.len() {
            self.item[self.n as usize] = (src, loss);
            self.n += 1;
        }
    }
    #[inline]
    pub fn merge(&mut self, o: &Reads, loss: u8) {
        self.cons = self.cons.max(o.cons.saturating_sub(loss));
        for i in 0..o.n as usize {
            self.add(o.item[i].0, o.item[i].1 + loss);
        }
    }
    #[inline]
    pub fn eval(&self, lv: &[u8; MAX_SRC]) -> u8 {
        let mut m = self.cons;
        for i in 0..self.n as usize {
            let (s, l) = self.item[i];
            let v = lv[s as usize].saturating_sub(l);
            if v > m {
                m = v;
            }
        }
        m
    }
}

pub struct Net {
    pub nc: usize,
    pub np: usize,
    pub kind: [Kind; MAX_COMPS],
    pub delay: [u8; MAX_COMPS],
    pub faces: [bool; MAX_COMPS],
    pub rear: Vec<Reads>,
    pub side: Vec<Reads>,
    /// source -> bit set of components reading it
    pub deps: [u64; MAX_SRC],
    pub comp_cell: Vec<usize>,
    pub dust_cell: Vec<usize>,
    pub dust: Vec<Reads>,
    pub couplings: u32,
    /// unit voxels of other copies that drive the linked input port
    pub link_src: Vec<usize>,
    pub unsupported: u32,
    pub too_big: bool,
}

impl Net {
    pub fn new() -> Net {
        Net {
            nc: 0, np: 0, kind: [Kind::Torch; MAX_COMPS], delay: [0; MAX_COMPS], faces: [false; MAX_COMPS],
            rear: vec![], side: vec![], deps: [0; MAX_SRC], comp_cell: vec![], dust_cell: vec![], dust: vec![],
            couplings: 0, link_src: vec![], unsupported: 0, too_big: false,
        }
    }
}

/// Unit blocks plus the painted surroundings.
pub struct World<'g> {
    pub g: &'g Geometry,
    pub unit: Vec<u8>,
    pub w: Vec<u8>,
    /// whose block is in a cell; differs from the geometry's tables only where boxes overlap
    copy: Vec<i8>,
    owner: Vec<usize>,
    id: Vec<u8>,
}

impl<'g> World<'g> {
    pub fn new(g: &'g Geometry) -> World<'g> {
        let n = g.copy.len();
        World { g, unit: vec![AIR; g.n()], w: vec![AIR; n], copy: g.copy.clone(), owner: g.owner.clone(), id: vec![255; n] }
    }
    pub fn set(&mut self, v: usize, b: u8) {
        self.unit[v] = b;
        for &e in &self.g.images[v] {
            let claims = &self.g.claims[e];
            let &(o, k, mx, mz) = if claims.len() == 1 {
                &claims[0]
            } else {
                claims.iter().find(|c| self.unit[c.0] != AIR).unwrap_or(&claims[0])
            };
            let b = self.unit[o];
            let b = if mx { mirror(b, true) } else { b };
            self.w[e] = if mz { mirror(b, false) } else { b };
            self.copy[e] = k;
            self.owner[e] = o;
        }
    }
    #[inline]
    fn at(&self, e: usize, d: usize) -> usize {
        (e as i32 + self.g.step[d]) as usize
    }

    /// Does the block at `e` stand on (or hang at) a block of its own copy? Each slice must also stand alone.
    pub fn supported(&self, e: usize) -> bool {
        let b = self.w[e];
        if b == DUST || is_diode(b) {
            let u = self.at(e, D);
            is_floor(self.w[u]) && self.copy[u] == self.copy[e]
        } else if is_torch(b) {
            let u = self.at(e, OPP[dir(b)]);
            conducts(self.w[u]) && self.copy[u] == self.copy[e]
        } else {
            true
        }
    }

    /// Directions the dust at `e` points to, as a bit mask.
    fn points(&self, e: usize) -> u8 {
        let roof_open = !conducts(self.w[self.at(e, U)]);
        let mut c = 0u8;
        for d in 0..4 {
            let u = self.at(e, d);
            let b = self.w[u];
            let on = b == DUST || b == TARGET || b == RSB || is_torch(b) || is_comp(b)
                || (is_rep(b) && (dir(b) == d || dir(b) == OPP[d]))
                || (roof_open && is_floor(b) && self.w[self.at(u, U)] == DUST)
                || (!conducts(b) && self.w[self.at(u, D)] == DUST);
            if on {
                c |= 1 << d;
            }
        }
        let ns = c & 0b0011;
        let ew = c & 0b1100;
        let mut out = c;
        if ns == 0 {
            out |= 0b1100;
        }
        if ew == 0 {
            out |= 0b0011;
        }
        out
    }

    /// Compile the home copy. `ports` are unit voxels holding dust that is driven from outside.
    /// The dust at `link` (a carry input) is meant to be fed by the neighbouring copy: what drives it
    /// there is listed in `link_src`, and reading it back from outside is not counted as a coupling.
    #[inline(never)]
    pub fn compile(&mut self, ports: &[usize], link: Option<usize>, net: &mut Net) {
        let g = self.g;
        net.comp_cell.clear();
        net.dust_cell.clear();
        net.couplings = 0;
        net.link_src.clear();
        net.unsupported = 0;
        net.too_big = false;
        for v in 0..g.n() {
            let e = g.home[v];
            let b = self.w[e];
            if self.copy[e] == 0 && (b == DUST || timed(b)) {
                if !self.supported(e) {
                    net.unsupported += 1;
                }
                if b == DUST {
                    self.id[e] = net.dust_cell.len() as u8;
                    net.dust_cell.push(e);
                } else {
                    self.id[e] = net.comp_cell.len() as u8;
                    net.comp_cell.push(e);
                }
            }
        }
        net.nc = net.comp_cell.len();
        net.np = ports.len();
        if net.nc > MAX_COMPS || net.dust_cell.len() > 64 {
            net.too_big = true;
            return;
        }
        let nd = net.dust_cell.len();
        let nc = net.nc;
        let mut coup = 0u32;

        // per-dust direct sources, feeding dusts and pointing masks
        let mut direct = [Reads::EMPTY; 64];
        let mut feeds = [0u64; 64];
        let mut mask = [0u8; 64];
        for i in 0..nd {
            let e = net.dust_cell[i];
            mask[i] = self.points(e);
            let mut r = Reads::EMPTY;
            let linked = link.is_some() && link == Some(self.owner[e]);
            for d in 0..6 {
                let u = self.at(e, d);
                let b = self.w[u];
                if b == RSB {
                    r.cons = 15;
                } else if is_torch(b) || (is_diode(b) && d < 4 && dir(b) == OPP[d]) {
                    if self.copy[u] == 0 { r.add(self.id[u], 0) } else if linked { net.link_src.push(self.owner[u]) } else { coup += 1 }
                } else if conducts(b) {
                    self.strong(u, &mut r, &mut coup);
                }
            }
            direct[i] = r;
            let roof_open = !conducts(self.w[self.at(e, U)]);
            let mut f = 0u64;
            for d in 0..4 {
                let u = self.at(e, d);
                let b = self.w[u];
                let mut link = |q: usize| {
                    if self.copy[q] == 0 {
                        f |= 1 << self.id[q]
                    } else if linked {
                        net.link_src.push(self.owner[q])
                    } else if link != Some(self.owner[q]) {
                        coup += 1
                    }
                };
                if b == DUST {
                    link(u);
                }
                if conducts(b) {
                    let hi = self.at(u, U);
                    if roof_open && self.w[hi] == DUST {
                        link(hi);
                    }
                } else {
                    let lo = self.at(u, D);
                    if self.w[lo] == DUST {
                        link(lo);
                    }
                }
            }
            feeds[i] = f;
        }
        for (k, &p) in ports.iter().enumerate() {
            let e = g.home[p];
            if self.w[e] == DUST && self.copy[e] == 0 {
                direct[self.id[e] as usize].add((nc + k) as u8, 0);
            }
        }
        // flatten: level of a dust = max over reachable dusts of (direct source - distance)
        net.dust.clear();
        for i in 0..nd {
            let mut r = direct[i];
            let mut seen = 1u64 << i;
            let mut front = seen;
            let mut dist = 0u8;
            while front != 0 && dist < 14 {
                dist += 1;
                let mut next = 0u64;
                let mut f = front;
                while f != 0 {
                    next |= feeds[f.trailing_zeros() as usize];
                    f &= f - 1;
                }
                next &= !seen;
                seen |= next;
                front = next;
                while next != 0 {
                    r.merge(&direct[next.trailing_zeros() as usize], dist);
                    next &= next - 1;
                }
            }
            net.dust.push(r);
        }

        // components
        net.rear.clear();
        net.side.clear();
        net.deps = [0; MAX_SRC];
        for i in 0..nc {
            let e = net.comp_cell[i];
            let b = self.w[e];
            let d = dir(b);
            let k = kind(b);
            net.kind[i] = k;
            net.delay[i] = delay_gt(b);
            net.faces[i] = false;
            let mut rear = Reads::EMPTY;
            let mut side = Reads::EMPTY;
            let back = self.at(e, OPP[d]);
            if k == Kind::Torch {
                if conducts(self.w[back]) {
                    self.power(back, &mask, net, &mut rear, &mut coup);
                }
            } else {
                let q = self.w[back];
                if conducts(q) {
                    self.power(back, &mask, net, &mut rear, &mut coup);
                } else if q == DUST {
                    if self.copy[back] == 0 { rear.merge(&net.dust[self.id[back] as usize], 0) } else { coup += 1 }
                } else if q == RSB {
                    rear.cons = 15;
                } else if is_torch(q) || (is_diode(q) && dir(q) == d) {
                    if self.copy[back] == 0 { rear.add(self.id[back], 0) } else { coup += 1 }
                }
                for sd in SIDES[d] {
                    let u = self.at(e, sd);
                    let q = self.w[u];
                    if is_diode(q) && dir(q) == OPP[sd] {
                        if self.copy[u] == 0 { side.add(self.id[u], 0) } else { coup += 1 }
                    } else if k != Kind::Rep {
                        if q == DUST {
                            if self.copy[u] == 0 { side.merge(&net.dust[self.id[u] as usize], 0) } else { coup += 1 }
                        } else if q == RSB {
                            side.cons = 15;
                        }
                    }
                }
                let f = self.w[self.at(e, d)];
                net.faces[i] = is_diode(f) && dir(f) != OPP[d];
            }
            for r in [&rear, &side] {
                for j in 0..r.n as usize {
                    net.deps[r.item[j].0 as usize] |= 1 << i;
                }
            }
            net.rear.push(rear);
            net.side.push(side);
        }
        net.couplings = coup;
    }

    /// Strong power in the conductor at `c`.
    #[inline]
    fn strong(&self, c: usize, r: &mut Reads, coup: &mut u32) {
        let below = self.at(c, D);
        if is_torch(self.w[below]) {
            if self.copy[below] == 0 { r.add(self.id[below], 0) } else { *coup += 1 }
        }
        for d in 0..4 {
            let u = self.at(c, d);
            let b = self.w[u];
            if is_diode(b) && dir(b) == OPP[d] {
                if self.copy[u] == 0 { r.add(self.id[u], 0) } else { *coup += 1 }
            }
        }
    }
    /// Strong or weak power in the conductor at `c`.
    fn power(&self, c: usize, mask: &[u8; 64], net: &Net, r: &mut Reads, coup: &mut u32) {
        self.strong(c, r, coup);
        for d in 0..4 {
            let u = self.at(c, d);
            if self.w[u] == DUST {
                if self.copy[u] == 0 {
                    let i = self.id[u] as usize;
                    if mask[i] >> OPP[d] & 1 == 1 {
                        r.merge(&net.dust[i], 0);
                    }
                } else if self.points(u) >> OPP[d] & 1 == 1 {
                    *coup += 1;
                }
            }
        }
        let a = self.at(c, U);
        if self.w[a] == DUST {
            if self.copy[a] == 0 { r.merge(&net.dust[self.id[a] as usize], 0) } else { *coup += 1 }
        }
    }
    pub fn node_id(&self, v: usize) -> u8 {
        self.id[self.g.home[v]]
    }
}
