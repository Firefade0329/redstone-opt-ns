//! Scores a netlist against the wanted behaviour, independent of any geometry.

use crate::search::{Mode, Run, BUDGET, INVERTED, MISS};
use crate::sim::*;
use crate::world::*;

/// One candidate for an output: what it reads, and a handicap added to its cost.
pub type Cand = (Reads, i32);

pub struct Judge {
    pub sim: Sim,
    pos: Vec<Vec<i32>>,
    neg: Vec<Vec<i32>>,
    prev: Vec<Vec<u8>>,
}

pub struct Verdict {
    pub cost: i32,
    pub latency: u32,
    /// best candidate per output (valid when the run was not cut short)
    pub pick: Vec<usize>,
}

impl Judge {
    pub fn new(outputs: usize) -> Judge {
        Judge { sim: Sim::new(), pos: vec![vec![]; outputs], neg: vec![vec![]; outputs], prev: vec![vec![]; outputs] }
    }

    fn best(&self, o: usize) -> i32 {
        self.pos[o].iter().chain(&self.neg[o]).copied().min().unwrap_or(1000).min(100_000)
    }

    pub fn run(&mut self, net: &Net, cands: &[Vec<Cand>], modes: &[Mode], runs: &[Run], order: Option<u64>,
               limit: f64) -> Verdict {
        let k_out = cands.len();
        for o in 0..k_out {
            self.pos[o].clear();
            self.neg[o].clear();
            for c in &cands[o] {
                self.pos[o].push(c.1);
                self.neg[o].push(if modes[o] == Mode::Toggle { 1 << 20 } else { c.1 + INVERTED });
            }
            self.prev[o].clear();
            self.prev[o].resize(cands[o].len(), 0);
        }
        self.sim.rng = order.map(Rng::new);
        let mut extra = 0;
        let mut latency = 0;
        for run in runs {
            self.sim.reset(net, &run.init);
            let mut ok = self.sim.play(net, &run.init, run.settle, BUDGET);
            let mut last_bit = [None; 16];
            for o in 0..k_out {
                for (j, c) in cands[o].iter().enumerate() {
                    self.prev[o][j] = c.0.eval(&self.sim.lv);
                }
            }
            for (si, seg) in run.segs.iter().enumerate() {
                let t0 = self.sim.t + 1;
                ok = ok && self.sim.play(net, &seg.lv, seg.gt, BUDGET);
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
                for o in 0..k_out {
                    if let Some(e) = seg.expect[o] {
                        let flip = last_bit[o].map_or(e > 0, |l: bool| l != (e > 0));
                        last_bit[o] = Some(e > 0);
                        for (j, c) in cands[o].iter().enumerate() {
                            let x = c.0.eval(&self.sim.lv);
                            match modes[o] {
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
                    sofar += self.best(o);
                }
                if sofar as f64 > limit {
                    return Verdict { cost: sofar, latency, pick: vec![] };
                }
            }
        }
        let cost = extra + (0..k_out).map(|o| self.best(o)).sum::<i32>();
        let pick = self.pos.iter().map(|p| p.iter().enumerate().min_by_key(|x| *x.1).map_or(0, |x| x.0)).collect();
        Verdict { cost, latency, pick }
    }

    /// Mismatch of fixed output choices summed over several random update orders.
    pub fn robust(&mut self, net: &Net, picked: &[Reads], modes: &[Mode], runs: &[Run], seeds: u64, rng: &mut Rng) -> i32 {
        let c: Vec<Vec<Cand>> = picked.iter().map(|r| vec![(*r, 0)]).collect();
        let mut bad = 0;
        for k in 0..seeds {
            bad += self.run(net, &c, modes, runs, Some(rng.next()), 400.0).cost.min(100);
            if bad > 0 && k > 0 {
                break;
            }
        }
        bad
    }
}
