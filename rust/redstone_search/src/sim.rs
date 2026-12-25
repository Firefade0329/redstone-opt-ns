//! Event-driven simulation of a compiled netlist (same semantics as src/physics/simulator.py).

use crate::blocks::Kind;
use crate::world::*;

#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03)
    }
    #[inline]
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next() >> 32) * n as u64) >> 32) as usize
    }
    #[inline]
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub struct Sim {
    pub lv: [u8; MAX_SRC],
    due: [u32; MAX_COMPS],
    prio: [i8; MAX_COMPS],
    seq: [u32; MAX_COMPS],
    pub pending: u64,
    pub t: u32,
    next_seq: u32,
    /// None: deterministic order. Some: ties, input arrival and glitches are random.
    pub rng: Option<Rng>,
    pub last_change: u32,
    pub fired: u32,
}

const NEVER: u32 = u32::MAX;

impl Sim {
    pub fn new() -> Sim {
        Sim { lv: [0; MAX_SRC], due: [NEVER; MAX_COMPS], prio: [0; MAX_COMPS], seq: [0; MAX_COMPS], pending: 0, t: 0,
              next_seq: 0, rng: None, last_change: 0, fired: 0 }
    }
    pub fn reset(&mut self, net: &Net, ports: &[u8]) {
        self.pending = 0;
        self.t = 0;
        self.next_seq = 0;
        self.last_change = 0;
        self.fired = 0;
        for i in 0..net.nc {
            self.lv[i] = if net.kind[i] == Kind::Torch { 15 } else { 0 };
        }
        for (k, &v) in ports.iter().enumerate() {
            self.lv[net.nc + k] = v;
        }
        self.notify(net, if net.nc == 64 { !0 } else { (1u64 << net.nc) - 1 }, 0);
    }
    #[inline]
    fn target(&self, net: &Net, i: usize) -> u8 {
        let r = net.rear[i].eval(&self.lv);
        match net.kind[i] {
            Kind::Torch => if r > 0 { 0 } else { 15 },
            Kind::Rep => if r > 0 { 15 } else { 0 },
            Kind::Sub => r.saturating_sub(net.side[i].eval(&self.lv)),
            Kind::Cmp => if r >= net.side[i].eval(&self.lv) { r } else { 0 },
        }
    }
    #[inline]
    fn locked(&self, net: &Net, i: usize) -> bool {
        net.kind[i] == Kind::Rep && net.side[i].n > 0 && net.side[i].eval(&self.lv) > 0
    }
    #[inline]
    fn book(&mut self, net: &Net, i: usize, prio: i8) {
        if self.pending >> i & 1 == 0 {
            self.pending |= 1 << i;
            self.due[i] = self.t + net.delay[i] as u32;
            self.prio[i] = prio;
            self.seq[i] = self.next_seq;
            self.next_seq += 1;
        }
    }
    #[inline]
    fn priority(&self, net: &Net, i: usize) -> i8 {
        match net.kind[i] {
            Kind::Rep => if net.faces[i] { -3 } else if self.lv[i] > 0 { -2 } else { -1 },
            Kind::Torch => 0,
            _ => if net.faces[i] { -1 } else { 0 },
        }
    }
    fn notify(&mut self, net: &Net, mut who: u64, waiting: u64) {
        who &= !(waiting | self.pending);
        while who != 0 {
            let i = who.trailing_zeros() as usize;
            who &= who - 1;
            if !self.locked(net, i) && self.target(net, i) != self.lv[i] {
                let p = self.priority(net, i);
                self.book(net, i, p);
            }
        }
    }
    fn change(&mut self, net: &Net, src: usize, v: u8, waiting: u64) {
        let old = self.lv[src];
        self.lv[src] = v;
        self.last_change = self.t;
        let who = net.deps[src];
        if self.rng.is_some() {
            self.glitch(net, src, old, v, waiting);
        }
        self.notify(net, who, waiting);
    }
    /// A part whose rear and side both read the changed source may see only one of them updated.
    fn glitch(&mut self, net: &Net, src: usize, old: u8, new: u8, waiting: u64) {
        let mut who = net.deps[src] & !(waiting | self.pending);
        while who != 0 {
            let i = who.trailing_zeros() as usize;
            who &= who - 1;
            let has = |r: &Reads| (0..r.n as usize).any(|j| r.item[j].0 as usize == src);
            if net.kind[i] == Kind::Torch || !has(&net.rear[i]) || !has(&net.side[i]) {
                continue;
            }
            if self.rng.as_mut().unwrap().next() & 1 == 0 {
                continue;
            }
            for (rl, sl) in [(old, new), (new, old)] {
                self.lv[src] = rl;
                let r = net.rear[i].eval(&self.lv);
                self.lv[src] = sl;
                let s = net.side[i].eval(&self.lv);
                self.lv[src] = new;
                let want = match net.kind[i] {
                    Kind::Rep => if s > 0 { continue } else if r > 0 { 15 } else { 0 },
                    Kind::Sub => r.saturating_sub(s),
                    _ => if r >= s { r } else { 0 },
                };
                if want != self.lv[i] {
                    let p = self.priority(net, i);
                    self.book(net, i, p);
                    break;
                }
            }
        }
    }
    fn fire(&mut self, net: &Net, i: usize, waiting: u64) {
        self.fired += 1;
        let now = self.lv[i];
        match net.kind[i] {
            Kind::Rep => {
                if self.locked(net, i) {
                    return;
                }
                let want = self.target(net, i);
                if now > 0 && want == 0 {
                    self.change(net, i, 0, waiting);
                } else if now == 0 {
                    self.change(net, i, 15, waiting);
                    if want == 0 {
                        self.book(net, i, -2);
                    }
                }
            }
            _ => {
                let want = self.target(net, i);
                if want != now {
                    self.change(net, i, want, waiting);
                }
            }
        }
    }
    /// Apply new port levels at time `t0 = self.t + 1` and run up to and including `t0 + gt - 1`.
    /// Returns false when the event budget is exhausted.
    #[inline(never)]
    pub fn play(&mut self, net: &Net, ports: &[u8], gt: u32, budget: u32) -> bool {
        let start = self.t + 1;
        let end = self.t + gt;
        let mut first = true;
        loop {
            let mut next = NEVER;
            let mut p = self.pending;
            while p != 0 {
                let i = p.trailing_zeros() as usize;
                p &= p - 1;
                next = next.min(self.due[i]);
            }
            if first {
                next = start;
            }
            if next > end {
                break;
            }
            self.t = next;
            let mut due = 0u64;
            let mut p = self.pending;
            while p != 0 {
                let i = p.trailing_zeros() as usize;
                p &= p - 1;
                if self.due[i] == next {
                    due |= 1 << i;
                }
            }
            self.pending &= !due;
            let mut late = 0u64;
            if first {
                first = false;
                if let Some(r) = self.rng.as_mut() {
                    late = r.next();
                }
                for k in 0..net.np {
                    if late >> k & 1 == 0 && self.lv[net.nc + k] != ports[k] {
                        self.change(net, net.nc + k, ports[k], due);
                    }
                }
            }
            while due != 0 {
                let mut best = 64;
                let mut key = (i8::MAX, u32::MAX);
                let mut p = due;
                while p != 0 {
                    let i = p.trailing_zeros() as usize;
                    p &= p - 1;
                    let s = match self.rng.as_mut() {
                        Some(r) => (r.next() >> 33) as u32,
                        None => self.seq[i],
                    };
                    if (self.prio[i], s) < key {
                        key = (self.prio[i], s);
                        best = i;
                    }
                }
                due &= !(1 << best);
                self.fire(net, best, due);
            }
            if late != 0 {
                for k in 0..net.np {
                    if late >> k & 1 == 1 && self.lv[net.nc + k] != ports[k] {
                        self.change(net, net.nc + k, ports[k], 0);
                    }
                }
            }
            if self.fired > budget {
                return false;
            }
        }
        self.t = end;
        true
    }
}
