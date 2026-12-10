//! Serving within a memory budget (L4): how many KV blocks a budget holds, which requests to admit, and what to do
//! when the blocks run out.
//!
//! A token's keys and values take the same bytes in every request (2 x layers x KV heads x head dim x 4), and the
//! weights and the forward pass's scratch are known when the model is opened. So a budget decides, before the first
//! token, how many blocks there are ([`Plan`]); a request that could not fit even alone is refused when it is
//! submitted, not stopped halfway; and the scheduler ([`Engine`]) never holds more blocks than the plan has, by one
//! of two policies:
//!
//! - **Reserve**: admit a request only when its worst case (its prompt and all the tokens it may generate) fits
//!   beside the worst cases of those running. Nothing is ever preempted, but most of what is reserved sits empty.
//! - **Preempt**: admit a request when its prompt fits now; when a running sequence needs a block and none is free,
//!   preempt the sequence admitted last: free its blocks and put it back at the front of the queue with the tokens it
//!   has, to be recomputed when there is room. Its output is unchanged (decoding is deterministic); the cost is the
//!   recomputation. More requests run at once.
//!
//! Either way each request's tokens are those it would produce alone.

use crate::Error;
use crate::kv::{BlockPool, KvStore, SeqId};
use crate::model::{Config, Model, argmax};
use std::collections::VecDeque;

/// What a budget holds
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub budget: usize,
    pub weights: usize,
    pub scratch: usize, // the forward pass's own vectors, at the longest context
    pub block_tokens: usize,
    pub block_bytes: usize,
    pub blocks: usize,
}

impl Plan {
    /// The blocks budget bytes hold beside the weights and the scratch of a forward pass at context tokens
    pub fn new(c: &Config, weights: usize, budget: usize, block_tokens: usize, context: usize) -> Result<Plan, Error> {
        let f = 4; // f32
        let scratch = f * (c.vocab + 6 * c.hidden + 2 * c.intermediate + 2 * c.kv_heads * c.head_dim + context);
        let block_bytes = c.kv_per_token() * f * block_tokens;
        let left = budget.saturating_sub(weights + scratch);
        let blocks = left / block_bytes;
        if blocks == 0 {
            return Err(Error::CacheFull(format!(
                "a budget of {budget} bytes leaves no room for keys and values: the weights take {weights} and a \
                 forward pass {scratch}, and one block of {block_tokens} tokens {block_bytes}"
            )));
        }
        Ok(Plan {
            budget,
            weights,
            scratch,
            block_tokens,
            block_bytes,
            blocks,
        })
    }

    /// The tokens the blocks hold
    pub fn tokens(&self) -> usize {
        self.blocks * self.block_tokens
    }

    /// The blocks a sequence of n tokens takes
    pub fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.block_tokens)
    }
}

/// Feeds one token through a cache and says which comes next: the model, or a stand-in for tests
pub trait Decoder {
    fn step(&self, token: u32, cache: &mut dyn KvStore) -> Result<u32, Error>;
}

/// The model decodes greedily
impl Decoder for Model {
    fn step(&self, token: u32, cache: &mut dyn KvStore) -> Result<u32, Error> {
        Ok(argmax(&self.forward(token, cache)?) as u32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Reserve,
    Preempt,
}

/// A request: its prompt, and the most tokens it may generate
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
}

struct Running {
    request: usize,
    seq: SeqId,
    history: Vec<u32>, // the prompt and the tokens generated so far
    fed: usize,        // of history, the tokens in the cache
    next: Option<u32>, // the token the last step chose, not yet in history
    reserved: usize,   // blocks reserved (Reserve)
}

/// What a run did
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub outputs: Vec<Vec<u32>>, // each request's generated tokens, in submission order
    pub steps: usize,
    pub generated: usize,
    pub preemptions: usize,
    pub recomputed: usize, // tokens fed again after a preemption
    pub peak_blocks: usize,
    pub running_sum: usize, // the sequences running, summed over steps: over steps, the mean running at once
}

/// The scheduler: requests in, steps of one token for every running sequence (a prompt fed whole when admitted)
pub struct Engine<'d, D: Decoder + ?Sized> {
    decoder: &'d D,
    plan: Plan,
    policy: Policy,
    pool: BlockPool,
    requests: Vec<Request>,
    waiting: VecDeque<(usize, Vec<u32>)>, // the request, and its history so far (more than the prompt after a preemption)
    running: Vec<Running>,
    report: Report,
}

impl<'d, D: Decoder + ?Sized> Engine<'d, D> {
    pub fn new(decoder: &'d D, config: &Config, plan: Plan, policy: Policy) -> Engine<'d, D> {
        Engine {
            decoder,
            plan,
            policy,
            pool: BlockPool::new(config, plan.blocks, plan.block_tokens),
            requests: Vec::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            report: Report::default(),
        }
    }

    /// Queues a request; refused now if it could not fit even alone
    pub fn submit(&mut self, r: Request) -> Result<usize, Error> {
        let worst = self.plan.blocks_for(r.prompt.len() + r.max_tokens);
        if worst > self.plan.blocks {
            return Err(Error::CacheFull(format!(
                "a request of {} prompt tokens and up to {} more needs {worst} blocks; the budget holds {}",
                r.prompt.len(),
                r.max_tokens,
                self.plan.blocks
            )));
        }
        if r.prompt.is_empty() {
            return Err(Error::Format("a request needs a prompt".into()));
        }
        let id = self.requests.len();
        self.waiting.push_back((id, r.prompt.clone()));
        self.requests.push(r);
        self.report.outputs.push(Vec::new());
        Ok(id)
    }

    /// Runs every request to the end
    pub fn run(mut self) -> Result<Report, Error> {
        while !self.waiting.is_empty() || !self.running.is_empty() {
            self.admit();
            if self.running.is_empty() {
                return Err(Error::CacheFull("no request can be admitted".into()));
            }
            self.step()?;
        }
        Ok(self.report)
    }

    fn reserved(&self) -> usize {
        self.running.iter().map(|r| r.reserved).sum()
    }

    // First come, first served: the queue's head is admitted when the policy lets it in, and the rest wait behind it
    fn admit(&mut self) {
        while let Some((request, history)) = self.waiting.front() {
            let r = &self.requests[*request];
            let worst = self.plan.blocks_for(r.prompt.len() + r.max_tokens);
            let fits = match self.policy {
                Policy::Reserve => self.reserved() + worst <= self.plan.blocks,
                Policy::Preempt => self.plan.blocks_for(history.len() + 1) <= self.pool.free_blocks(),
            };
            if !fits {
                return;
            }
            let (request, history) = self.waiting.pop_front().unwrap();
            let seq = self.pool.new_sequence();
            self.running.push(Running {
                request,
                seq,
                history,
                fed: 0,
                next: None,
                reserved: if self.policy == Policy::Reserve { worst } else { 0 },
            });
        }
    }

    // One step: each running sequence feeds what it has not (a prompt whole, or the token chosen last step)
    fn step(&mut self) -> Result<(), Error> {
        self.report.steps += 1;
        self.report.running_sum += self.running.len();
        let mut i = 0;
        while i < self.running.len() {
            match self.feed(i) {
                Ok(true) => {
                    // finished: its blocks go back
                    let r = self.running.remove(i);
                    self.pool.free_sequence(r.seq);
                    continue;
                }
                Ok(false) => i += 1,
                Err(Error::CacheFull(_)) if self.policy == Policy::Preempt && self.running.len() > 1 => {
                    // preempt the sequence admitted last (it may be this one), and try again
                    let last = self.running.len() - 1;
                    self.preempt(last);
                    if last == i {
                        continue;
                    }
                }
                Err(e) => return Err(e),
            }
        }
        let in_use = self.pool.blocks() - self.pool.free_blocks();
        self.report.peak_blocks = self.report.peak_blocks.max(in_use);
        Ok(())
    }

    // Sequence i's step: the token chosen last step joins its output (and its history, unless that was its last),
    // then every token of its history not yet in its cache is fed, the last choosing the next. Whether it finished.
    fn feed(&mut self, i: usize) -> Result<bool, Error> {
        let (decoder, max) = (self.decoder, self.requests[self.running[i].request].max_tokens);
        let r = &mut self.running[i];
        if let Some(t) = r.next.take() {
            let out = &mut self.report.outputs[r.request];
            out.push(t);
            self.report.generated += 1;
            if out.len() == max {
                return Ok(true);
            }
            r.history.push(t);
        }
        while r.fed < r.history.len() {
            let next = decoder.step(r.history[r.fed], &mut self.pool.view(r.seq))?;
            r.fed += 1;
            if r.fed == r.history.len() {
                r.next = Some(next);
            }
        }
        Ok(false)
    }

    // A chosen token not yet in the output is dropped: recomputing the history chooses it again
    fn preempt(&mut self, i: usize) {
        let r = self.running.remove(i);
        self.pool.free_sequence(r.seq);
        self.report.preemptions += 1;
        self.report.recomputed += r.history.len();
        self.waiting.push_front((r.request, r.history));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Config {
        Config {
            hidden: 8,
            layers: 2,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            intermediate: 8,
            vocab: 1000,
            rope_theta: 10000.0,
            eps: 1e-5,
            tied: true,
            max_positions: 1024,
            eos: None,
        }
    }

    // A stand-in model: the next token is a hash of every token so far, read back from the cache, so a sequence whose
    // cache lost or mixed up a token would go wrong
    struct Fake;

    impl Decoder for Fake {
        fn step(&self, token: u32, cache: &mut dyn KvStore) -> Result<u32, Error> {
            let pos = cache.begin_token()?;
            for l in 0..2 {
                cache.store(l, pos, &[token as f32; 4], &[0.0; 4]);
            }
            let mut h = 17u64;
            for p in 0..=pos {
                h = h.wrapping_mul(31).wrapping_add(cache.key(1, p, 0)[0] as u64);
            }
            cache.end_token();
            Ok((h % 997) as u32)
        }
    }

    fn requests() -> Vec<Request> {
        (0..10)
            .map(|i| Request {
                prompt: (0..3 + (i * 7) % 13).map(|t| (t * 13 + i) as u32).collect(),
                max_tokens: 4 + (i * 11) % 29,
            })
            .collect()
    }

    fn run(policy: Policy, blocks: usize) -> Report {
        let c = tiny();
        let plan = Plan {
            blocks,
            ..Plan::new(&c, 0, 1 << 20, 4, 64).unwrap()
        };
        let mut e = Engine::new(&Fake, &c, plan, policy);
        for r in requests() {
            e.submit(r).unwrap();
        }
        e.run().unwrap()
    }

    // Alone, in a pool of its own: what each request should produce
    fn alone() -> Vec<Vec<u32>> {
        requests()
            .into_iter()
            .map(|r| {
                let c = tiny();
                let mut pool = BlockPool::new(&c, 64, 4);
                let s = pool.new_sequence();
                let mut next = 0;
                for &t in &r.prompt {
                    next = Fake.step(t, &mut pool.view(s)).unwrap();
                }
                let mut out = vec![next];
                while out.len() < r.max_tokens {
                    next = Fake.step(next, &mut pool.view(s)).unwrap();
                    out.push(next);
                }
                out
            })
            .collect()
    }

    #[test]
    fn both_policies_give_each_request_its_own_tokens_within_the_budget() {
        let want = alone();
        for blocks in [12, 20, 40, 200] {
            for policy in [Policy::Reserve, Policy::Preempt] {
                let r = run(policy, blocks);
                assert_eq!(r.outputs, want, "{policy:?}, {blocks} blocks");
                assert!(r.peak_blocks <= blocks);
                assert_eq!(r.generated, want.iter().map(Vec::len).sum::<usize>());
                if policy == Policy::Reserve {
                    assert_eq!(r.preemptions, 0);
                }
            }
        }
        // a tight budget: preemption runs more at once than reservation, and recomputes for it
        let (reserve, preempt) = (run(Policy::Reserve, 20), run(Policy::Preempt, 20));
        assert!(preempt.preemptions > 0 && preempt.recomputed > 0);
        let at_once = |r: &Report| r.running_sum as f64 / r.steps as f64;
        assert!(
            at_once(&preempt) > at_once(&reserve),
            "{} at once preempting, {} reserving",
            at_once(&preempt),
            at_once(&reserve)
        );
    }

    #[test]
    fn plans_and_refusals() {
        let c = tiny();
        let block = c.kv_per_token() * 4 * 4;
        let plan = Plan::new(&c, 1000, 1000 + 50_000, 4, 64).unwrap();
        assert_eq!(plan.blocks, (50_000 - plan.scratch) / block);
        assert_eq!(plan.tokens(), plan.blocks * 4);
        assert!(
            matches!(Plan::new(&c, 1000, 1500, 4, 64), Err(Error::CacheFull(_))),
            "no room beside the weights"
        );
        let small = Plan { blocks: 3, ..plan };
        let mut e = Engine::new(&Fake, &c, small, Policy::Preempt);
        let long = Request {
            prompt: vec![1; 10],
            max_tokens: 3,
        };
        assert!(
            matches!(e.submit(long), Err(Error::CacheFull(_))),
            "13 tokens need 4 blocks of 4: refused up front"
        );
        let fits = Request {
            prompt: vec![1; 10],
            max_tokens: 2,
        };
        assert_eq!(e.submit(fits).unwrap(), 0);
    }
}
