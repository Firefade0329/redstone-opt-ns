//! Search for abstract netlists: which parts read which, with no geometry at all.

use crate::blocks::Kind;
use crate::judge::*;
use crate::job::*;
use crate::sim::Rng;
use crate::world::*;
use serde::Deserialize;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const ABSENT: u8 = 255;
const MAXN: usize = 24;

#[derive(Deserialize, Clone)]
pub struct NetJob {
    /// number of timed parts
    parts: usize,
    inputs: Vec<String>,
    outputs: Vec<String>,
    modes: Vec<String>,
    runs: Vec<Run>,
    /// relative weights: TORCH, REPEATER, COMP_CMP, COMP_SUB
    kinds: [f64; 4],
    max_delay: u8,
    /// largest dust loss on an edge; 0 = levels do not matter (binary circuits)
    #[serde(default)]
    max_loss: u8,
    /// repeaters without locks, as in stacks two blocks wide
    #[serde(default)]
    no_lock: bool,
    /// no side inputs at all, as in stacks one block wide
    #[serde(default)]
    no_side: bool,
    /// allow constant levels (redstone block behind some dust)
    #[serde(default)]
    consts: bool,
    seconds: f64,
    threads: usize,
    seed: u64,
    sweep: u64,
    t_hi: f64,
    t_lo: f64,
    #[serde(default = "six")]
    robust: u64,
    /// stop after this many different netlists
    want: usize,
    /// print only netlists at most this much more complex than the best one
    #[serde(default = "two")]
    slack: f64,
    #[serde(default)]
    w_latency: f64,
    /// cost of depending on exact dust losses
    #[serde(default = "two")]
    w_yield: f64,
    #[serde(default)]
    start: Option<Vec<RawPart>>,
    #[serde(default)]
    start_out: Vec<Vec<(u8, u8)>>,
    /// a sketch: what is given about the first parts and about the outputs, the rest is free
    #[serde(default)]
    mask: Vec<PartMask>,
    #[serde(default)]
    mask_out: Vec<PinMask>,
}

/// Loss 255 leaves the dust loss of a given wire open.
#[derive(Deserialize, Clone)]
struct PinMask {
    must: Vec<(u8, u8)>,
    /// further sources allowed
    open: bool,
    /// constant level, null = open
    #[serde(default)]
    cons: Option<u8>,
}
#[derive(Deserialize, Clone)]
struct PartMask {
    /// allowed kinds in the order TORCH, REPEATER, COMP_CMP, COMP_SUB
    kinds: [bool; 4],
    /// 0 = open
    delay: u8,
    rear: PinMask,
    side: PinMask,
}
impl PinMask {
    /// Sources are numbered in the job: parts first, then ports.
    fn apply(&self, e: &mut [u8; MAXN], cons: Option<&mut u8>) {
        let mut r = if self.open { *e } else { [ABSENT; MAXN] };
        for &(s, l) in &self.must {
            r[s as usize] = if l != 255 { l } else if e[s as usize] != ABSENT { e[s as usize] } else { 0 };
        }
        *e = r;
        if let (Some(c), Some(w)) = (cons, self.cons) {
            *c = w;
        }
    }
}
/// Put back everything the sketch fixes.
fn enforce(st: &mut State, job: &NetJob) {
    const ORDER: [Kind; 4] = [Kind::Torch, Kind::Rep, Kind::Cmp, Kind::Sub];
    for (p, m) in st.parts.iter_mut().zip(&job.mask) {
        let i = ORDER.iter().position(|k| *k == p.kind).unwrap();
        if !m.kinds[i] {
            p.kind = (1..4).map(|d| (i + d) % 4).find(|&j| m.kinds[j]).map_or(p.kind, |j| ORDER[j]);
        }
        if m.delay > 0 {
            p.delay = m.delay;
        }
        m.rear.apply(&mut p.rear, Some(&mut p.rc));
        m.side.apply(&mut p.side, Some(&mut p.sc));
    }
    for (o, m) in st.outs.iter_mut().zip(&job.mask_out) {
        m.apply(o, None);
    }
}
fn six() -> u64 { 6 }
fn two() -> f64 { 2.0 }

/// (kind, delay, rear [(source, loss)], rear constant, side, side constant)
pub type RawPart = (String, u8, Vec<(u8, u8)>, u8, Vec<(u8, u8)>, u8);

#[derive(Clone, PartialEq)]
struct Part {
    kind: Kind,
    delay: u8,
    rear: [u8; MAXN],
    side: [u8; MAXN],
    rc: u8,
    sc: u8,
}

#[derive(Clone)]
struct State {
    parts: Vec<Part>,
    outs: Vec<[u8; MAXN]>,
}

fn reads(e: &[u8; MAXN], cons: u8, n: usize) -> Reads {
    let mut r = Reads::EMPTY;
    r.cons = cons;
    for s in 0..n {
        if e[s] != ABSENT {
            r.add(s as u8, e[s]);
        }
    }
    r
}

fn build(st: &State, np: usize, net: &mut Net) {
    let nc = st.parts.len();
    let n = nc + np;
    net.nc = nc;
    net.np = np;
    net.rear.clear();
    net.side.clear();
    net.deps = [0; MAX_SRC];
    for (i, p) in st.parts.iter().enumerate() {
        net.kind[i] = p.kind;
        net.delay[i] = 2 * p.delay;
        net.faces[i] = false;
        for s in 0..n {
            if p.rear[s] != ABSENT || p.side[s] != ABSENT {
                net.deps[s] |= 1 << i;
            }
        }
        net.rear.push(reads(&p.rear, p.rc, n));
        net.side.push(reads(&p.side, p.sc, n));
    }
    // a part that locks a repeater points straight at it, which gives its ticks a higher priority
    for (i, lock) in lockers(st, nc).into_iter().enumerate().take(nc) {
        net.faces[i] = lock;
    }
}

fn weight(st: &State, n: usize) -> f64 {
    let mut w = 0.0;
    let mut sets: Vec<u32> = vec![];
    let mut add = |e: &[u8; MAXN], w: &mut f64| {
        let m = (0..n).filter(|&s| e[s] != ABSENT).fold(0u32, |a, s| a | 1 << s);
        let k = m.count_ones();
        *w += 0.25 * k as f64 + 0.05 * (0..n).filter(|&s| e[s] != ABSENT).map(|s| e[s] as f64).sum::<f64>();
        if k > 0 {
            // partly overlapping wires need extra isolation
            for &q in &sets {
                if q & m != 0 && q != m {
                    *w += 0.25;
                }
            }
            sets.push(m);
        }
    };
    for p in &st.parts {
        w += 1.0 + if p.delay > 1 { 0.05 } else { 0.0 } + if p.rc > 0 { 0.6 } else { 0.0 } + if p.sc > 0 { 0.6 } else { 0.0 };
        add(&p.rear, &mut w);
        add(&p.side, &mut w);
    }
    for o in &st.outs {
        add(o, &mut w);
    }
    w
}

fn json(st: &State, n: usize, extra: &str) -> String {
    let edges = |e: &[u8; MAXN]| {
        let v: Vec<String> = (0..n).filter(|&s| e[s] != ABSENT).map(|s| format!("[{},{}]", s, e[s])).collect();
        format!("[{}]", v.join(","))
    };
    let name = |k: Kind| match k {
        Kind::Torch => "TORCH",
        Kind::Rep => "REPEATER",
        Kind::Cmp => "COMP_CMP",
        Kind::Sub => "COMP_SUB",
    };
    let parts: Vec<String> = st.parts.iter().map(|p| {
        format!("[\"{}\",{},{},{},{},{}]", name(p.kind), p.delay, edges(&p.rear), p.rc, edges(&p.side), p.sc)
    }).collect();
    let outs: Vec<String> = st.outs.iter().map(&edges).collect();
    format!("{{\"parts\":[{}],\"outs\":[{}],{}}}", parts.join(","), outs.join(","), extra)
}

/// Remove parts that influence no output and renumber canonically (cheap colour refinement).
fn tidy(st: &State, np: usize) -> (State, u64) {
    let nc = st.parts.len();
    let mut keep = vec![false; nc];
    let mut stack: Vec<usize> = vec![];
    for o in &st.outs {
        stack.extend((0..nc).filter(|&s| o[s] != ABSENT));
    }
    while let Some(i) = stack.pop() {
        if !keep[i] {
            keep[i] = true;
            stack.extend((0..nc).filter(|&s| st.parts[i].rear[s] != ABSENT || st.parts[i].side[s] != ABSENT));
        }
    }
    let mix = |a: u64, b: u64| (a ^ b).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(29);
    let mut col: Vec<u64> = (0..nc + np).map(|i| {
        if i < nc {
            let p = &st.parts[i];
            let o = st.outs.iter().enumerate().filter(|(_, o)| o[i] != ABSENT).fold(0, |a, (k, _)| a | 1u64 << k);
            mix(mix(p.kind as u64 * 64 + p.delay as u64, o), (p.rc as u64) << 8 | p.sc as u64)
        } else {
            1000 + i as u64 - nc as u64
        }
    }).collect();
    for _ in 0..nc {
        let old = col.clone();
        for i in 0..nc {
            let p = &st.parts[i];
            let sum = |e: &[u8; MAXN], salt: u64| {
                (0..nc + np).filter(|&s| e[s] != ABSENT && (s >= nc || keep[s]))
                    .fold(0u64, |a, s| a.wrapping_add(mix(old[s], salt)))
            };
            col[i] = mix(mix(old[i], sum(&p.rear, 7)), sum(&p.side, 1 << 20));
        }
    }
    let mut order: Vec<usize> = (0..nc).filter(|&i| keep[i]).collect();
    order.sort_by_key(|&i| col[i]);
    let m = order.len();
    let map = |e: &[u8; MAXN]| {
        let mut r = [ABSENT; MAXN];
        for (new, &old) in order.iter().enumerate() {
            r[new] = e[old];
        }
        for k in 0..np {
            r[m + k] = e[nc + k];
        }
        r
    };
    let parts = order.iter().map(|&i| Part { rear: map(&st.parts[i].rear), side: map(&st.parts[i].side), ..st.parts[i].clone() }).collect();
    let hash = order.iter().fold(m as u64, |a, &i| a.wrapping_add(mix(col[i], 99)));
    (State { parts, outs: st.outs.iter().map(&map).collect() }, hash)
}

struct Shared {
    seen: HashSet<u64>,
    best: f64,
    count: usize,
}

pub fn run_file(path: &str) {
    let job: NetJob = serde_json::from_str(&std::fs::read_to_string(path).expect("cannot read job")).expect("bad job");
    let modes: Vec<Mode> = job.modes.iter().map(|m| mode(m)).collect();
    let stop = AtomicBool::new(false);
    let evals = AtomicU64::new(0);
    let shared = Mutex::new(Shared { seen: HashSet::new(), best: f64::INFINITY, count: 0 });
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for th in 0..job.threads {
            let (job, modes, stop, evals, shared) = (&job, &modes, &stop, &evals, &shared);
            sc.spawn(move || worker(job, modes, job.seed * 1000 + th as u64 + 1, stop, evals, shared, t0));
        }
    });
    eprintln!("done: {} evaluations, {:.1} s, {} netlists", evals.load(Ordering::Relaxed), t0.elapsed().as_secs_f64(),
              shared.lock().unwrap().count);
}

fn worker(job: &NetJob, modes: &[Mode], seed: u64, stop: &AtomicBool, evals: &AtomicU64, shared: &Mutex<Shared>, t0: Instant) {
    let np = job.inputs.len();
    let nc = job.parts;
    let n = nc + np;
    let k_out = job.outputs.len();
    let mut rng = Rng::new(seed);
    let mut judge = Judge::new(k_out);
    let mut net = Net::new();
    let total: f64 = job.kinds.iter().sum();
    let kind = |r: &mut Rng| {
        let mut u = r.unit() * total;
        for (i, k) in [Kind::Torch, Kind::Rep, Kind::Cmp, Kind::Sub].into_iter().enumerate() {
            if u < job.kinds[i] {
                return k;
            }
            u -= job.kinds[i];
        }
        Kind::Torch
    };
    let loss = |r: &mut Rng| if job.max_loss == 0 { 0 } else if r.unit() < 0.7 { 0 } else { 1 + r.below(job.max_loss as usize) as u8 };
    let mut blank_outs = vec![];
    for _ in 0..k_out {
        blank_outs.push([ABSENT; MAXN]);
    }
    while !stop.load(Ordering::Relaxed) {
        let mut st = State { parts: vec![], outs: blank_outs.clone() };
        if let Some(raw) = &job.start {
            let set = |v: &Vec<(u8, u8)>| {
                let mut e = [ABSENT; MAXN];
                for &(s, l) in v {
                    // ports follow the parts of the start netlist
                    let s = if (s as usize) < raw.len() { s as usize } else { s as usize - raw.len() + nc };
                    e[s] = l;
                }
                e
            };
            for r in raw {
                st.parts.push(Part { kind: kind_of(&r.0), delay: r.1, rear: set(&r.2), rc: r.3, side: set(&r.4), sc: r.5 });
            }
            for (o, v) in job.start_out.iter().enumerate() {
                st.outs[o] = set(v);
            }
        }
        while st.parts.len() < nc {
            let mut p = Part { kind: kind(&mut rng), delay: 1, rear: [ABSENT; MAXN], side: [ABSENT; MAXN], rc: 0, sc: 0 };
            for _ in 0..1 + rng.below(2) {
                p.rear[rng.below(n)] = loss(&mut rng);
            }
            st.parts.push(p);
        }
        for o in 0..k_out {
            if st.outs[o].iter().all(|&x| x == ABSENT) {
                st.outs[o][rng.below(nc)] = 0;
            }
        }
        enforce(&mut st, job);
        let mut cur = f64::INFINITY;
        let cool = (job.t_lo / job.t_hi).powf(1.0 / job.sweep as f64);
        let mut temp = job.t_hi;
        for it in 0..job.sweep {
            temp *= cool;
            if it & 255 == 0 {
                evals.fetch_add(256, Ordering::Relaxed);
                if stop.load(Ordering::Relaxed) || t0.elapsed().as_secs_f64() > job.seconds {
                    stop.store(true, Ordering::Relaxed);
                    return;
                }
            }
            let old = st.clone();
            for _ in 0..1 + (rng.unit() < 0.3) as usize + (rng.unit() < 0.1) as usize {
                let i = rng.below(nc);
                let u = rng.unit();
                let p = &mut st.parts[i];
                if u < 0.45 {
                    let s = rng.below(n);
                    p.rear[s] = if p.rear[s] == ABSENT { loss(&mut rng) } else { ABSENT };
                    if rng.unit() < 0.4 {
                        let q = rng.below(n);
                        p.rear[q] = if p.rear[q] == ABSENT { loss(&mut rng) } else { ABSENT };
                    }
                } else if u < 0.70 {
                    let s = rng.below(n);
                    p.side[s] = if p.side[s] == ABSENT { loss(&mut rng) } else { ABSENT };
                } else if u < 0.80 {
                    p.kind = kind(&mut rng);
                    p.delay = 1;
                } else if u < 0.86 {
                    p.delay = 1 + rng.below(job.max_delay as usize) as u8;
                } else if u < 0.92 && job.consts {
                    let c = [0, 0, 15, 14, 13, 1, 2][rng.below(7)];
                    if rng.unit() < 0.5 { p.rc = c } else { p.sc = c }
                } else if u < 0.95 {
                    let j = rng.below(nc);
                    let (a, b) = (st.parts[i].clone(), st.parts[j].clone());
                    st.parts[i].rear = b.rear;
                    st.parts[j].rear = a.rear;
                } else {
                    let o = rng.below(k_out);
                    let s = rng.below(nc);
                    if rng.unit() < 0.5 {
                        st.outs[o] = [ABSENT; MAXN];
                        st.outs[o][s] = 0;
                    } else {
                        st.outs[o][s] = if st.outs[o][s] == ABSENT { 0 } else { ABSENT };
                    }
                }
            }
            enforce(&mut st, job);
            for p in st.parts.iter_mut() {
                if job.no_side || job.no_lock && p.kind == Kind::Rep {
                    p.side = [ABSENT; MAXN];
                    p.sc = 0;
                }
            }
            legalise(&mut st, nc, np);
            let lockers = lockers(&st, nc);
            if (0..nc).any(|i| lockers[i] && readers(&st, i) > 1) {
                st = old;
                continue;
            }
            let limit = if cur.is_finite() { cur - temp * rng.unit().max(1e-12).ln() } else { f64::INFINITY };
            let w = weight(&st, n);
            if w > limit {
                st = old;
                continue;
            }
            build(&st, np, &mut net);
            let free: Vec<usize> = (0..nc).filter(|&i| !lockers[i]).collect();
            let cands: Vec<Vec<Cand>> = (0..k_out).map(|o| {
                let mut v = vec![(reads(&st.outs[o], 0, n), 0)];
                let given = job.mask_out.get(o).map_or(false, |m| !m.open || !m.must.is_empty());
                for &i in if given { &[][..] } else { &free[..] } {
                    let mut r = Reads::EMPTY;
                    r.add(i as u8, 0);
                    v.push((r, 0));
                }
                v
            }).collect();
            let v = judge.run(&net, &cands, modes, &job.runs, None, limit - w);
            let mut e = w + v.cost as f64 + v.latency as f64 * job.w_latency;
            if e > limit {
                st = old;
                continue;
            }
            if v.cost == 0 {
                for o in 0..k_out {
                    if v.pick[o] > 0 {
                        st.outs[o] = [ABSENT; MAXN];
                        st.outs[o][free[v.pick[o] - 1]] = 0;
                    }
                }
                let picked: Vec<Reads> = (0..k_out).map(|o| cands[o][v.pick[o]].0).collect();
                let bad = judge.robust(&net, &picked, modes, &job.runs, job.robust, &mut rng);
                e += (bad as f64).min(12.0);
                if bad == 0 {
                    let y = if job.max_loss > 0 { loss_yield(&st, np, job, modes, &picked, &mut net, &mut judge, &mut rng) } else { 1.0 };
                    e += job.w_yield * (1.0 - y);
                    let (t, h) = tidy(&st, np);
                    let w = weight(&t, t.parts.len() + np);
                    let mut s = shared.lock().unwrap();
                    if s.seen.insert(h) {
                        s.best = s.best.min(w);
                        if w <= s.best + job.slack {
                            s.count += 1;
                            println!("{}", json(&t, t.parts.len() + np, &format!(
                                "\"weight\":{:.2},\"latency_gt\":{},\"yield\":{:.2},\"seconds\":{:.1}", w, v.latency, y, t0.elapsed().as_secs_f64())));
                            if s.count >= job.want {
                                stop.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            if e <= limit { cur = e } else { st = old }
        }
    }
}

/// Share of random wire lengths and tick priorities for which the netlist still works.
#[allow(clippy::too_many_arguments)]
fn loss_yield(st: &State, np: usize, job: &NetJob, modes: &[Mode], outs: &[Reads], net: &mut Net, judge: &mut Judge,
              rng: &mut Rng) -> f64 {
    const TRIES: usize = 32;
    let n = st.parts.len() + np;
    let mut good = 0;
    for _ in 0..TRIES {
        let mut s = st.clone();
        for p in s.parts.iter_mut().filter(|p| p.kind == Kind::Cmp || p.kind == Kind::Sub) {
            for i in 0..n {
                for e in [&mut p.rear, &mut p.side] {
                    if e[i] != ABSENT {
                        e[i] = rng.below(4) as u8;
                    }
                }
            }
        }
        legalise(&mut s, st.parts.len(), np);
        build(&s, np, net);
        for i in 0..s.parts.len() {
            net.faces[i] |= rng.unit() < 0.3;
        }
        if judge.robust(net, outs, modes, &job.runs, 1, rng) == 0 {
            good += 1;
        }
    }
    good as f64 / TRIES as f64
}

/// Parts that lock a repeater.
fn lockers(st: &State, nc: usize) -> [bool; MAXN] {
    let mut l = [false; MAXN];
    for p in st.parts.iter().filter(|p| p.kind == Kind::Rep) {
        (0..nc).filter(|&s| p.side[s] != ABSENT).for_each(|s| l[s] = true);
    }
    l
}

/// Number of places that read part ``i``. A part that locks a repeater points straight at it, so nothing else can.
fn readers(st: &State, i: usize) -> usize {
    st.parts.iter().map(|p| (p.rear[i] != ABSENT) as usize + (p.side[i] != ABSENT) as usize).sum::<usize>()
        + st.outs.iter().filter(|o| o[i] != ABSENT).count()
}

/// Only what redstone can express: torches have no side input, repeaters are locked by diodes only.
fn legalise(st: &mut State, nc: usize, np: usize) {
    let diode: Vec<bool> = st.parts.iter().map(|p| p.kind != Kind::Torch).collect();
    for (i, p) in st.parts.iter_mut().enumerate() {
        // the shortest way from the front of a part back to its own rear crosses five dusts
        if p.rear[i] != ABSENT && p.kind != Kind::Torch {
            p.rear[i] = p.rear[i].max(4);
        }
        if p.side[i] != ABSENT {
            p.side[i] = p.side[i].max(2);
        }
        match p.kind {
            Kind::Torch => {
                p.side = [ABSENT; MAXN];
                p.sc = 0;
                p.rc = 0;
            }
            Kind::Rep => {
                p.sc = 0;
                p.rc = 0;
                for s in 0..nc + np {
                    if s >= nc || !diode[s] {
                        p.side[s] = ABSENT;
                    } else if p.side[s] != ABSENT {
                        // a lock is a diode pointing straight at the repeater: nothing in between
                        p.side[s] = 0;
                    }
                }
            }
            _ => {}
        }
        if p.kind != Kind::Rep {
            p.delay = 1;
        }
    }
}

pub fn kind_of(s: &str) -> Kind {
    match s {
        "TORCH" => Kind::Torch,
        "REPEATER" => Kind::Rep,
        "COMP_CMP" => Kind::Cmp,
        "COMP_SUB" => Kind::Sub,
        _ => panic!("unknown part {s}"),
    }
}
