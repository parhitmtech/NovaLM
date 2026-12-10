//! Rollouts for training (L6): the KV cache on the training side of reinforcement learning from a model's own
//! samples (PPO, GRPO and their kin).
//!
//! Such a training step generates a group of samples for each prompt, scores them, and updates the weights from the
//! samples' log-probabilities: the policy's at sampling time, and again under the policy being trained and under a
//! frozen reference model. Generation is where the KV cache is, and its shape is unlike serving's: every sample of a
//! group has the same prompt, and the same prompts (or the same system prompt before each) come back step after
//! step. So:
//!
//! - **A group shares its prompt.** The prompt is fed once and each sample is a fork of it ([`BlockPool::fork`]): its
//!   full blocks shared, the partial last one copied on the sample's first write. n samples of a p-token prompt hold
//!   the prompt once, not n times, and feed it once.
//! - **Waves, not preemption.** A group whose samples do not all fit runs in waves of as many as fit at their worst
//!   case, the prompt kept between waves. Each sample draws from its own random stream, so its tokens do not depend
//!   on which wave it ran in: a smaller budget changes the time, not the samples.
//! - **Log-probabilities as the trainer computes them.** Each sampled token comes with its log-probability under the
//!   model (temperature 1, in f64), whatever the temperature it was drawn at: what the training loss uses. [`score`]
//!   computes the same for given samples, teacher-forced through the same cache, and the two agree exactly: the
//!   mismatch between the sampler's and the trainer's numbers that RL training otherwise has to correct for is none.
//! - **A prefix cache across steps, tied to the weights.** [`PrefixCache`] keeps the prompts it has fed, so a prompt
//!   seen again is not fed again and one that starts with a cached prompt (a shared system prompt) feeds only the
//!   rest. Cached keys and values are of the weights that made them: after an update, [`PrefixCache::invalidate`]
//!   drops the policy's. The reference model's weights never change, so its cache stays valid for the whole run.
//!   Entries are evicted least recently used when the pool needs their blocks. A prompt is found only as a whole
//!   cached prompt or one it begins with: a shared system prompt is fed once if it is cached by itself first.

use crate::Error;
use crate::kv::{BlockPool, SeqId};
use crate::model::Model;

/// How samples are drawn
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub seed: u64,
}

/// One sample of a group: its tokens, and each one's log-probability under the model
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub tokens: Vec<u32>,
    pub logprobs: Vec<f64>,
}

/// A group's samples and what generating them took
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub samples: Vec<Sample>,
    pub waves: usize,
    pub prompt_fed: usize, // the prompt's tokens fed for the group (0 when the prefix cache had it all)
    pub fed: usize,        // every token fed, the prompt's and the samples'
}

/// log softmax(logits)[i] for every i, in f64
pub fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    let log_sum = sum.ln() + max;
    logits.iter().map(|&x| x as f64 - log_sum).collect()
}

/// A random stream per sample: xorshift64*, seeded by the group's seed and the sample's index
struct Rng(u64);

impl Rng {
    fn new(seed: u64, stream: u64) -> Rng {
        // splitmix64 of the two, so neighbouring seeds and streams start far apart
        let mut z = seed ^ stream.wrapping_mul(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        Rng((z ^ (z >> 31)) | 1)
    }

    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A token drawn from softmax(logits / temperature); temperature 0 is the argmax
fn draw(logits: &[f32], temperature: f32, rng: &mut Rng) -> u32 {
    let u = rng.next(); // drawn either way, so a sample's stream does not depend on its temperature
    if temperature <= 0.0 {
        return crate::model::argmax(logits) as u32;
    }
    let scaled: Vec<f32> = logits.iter().map(|&x| x / temperature).collect();
    let p = log_softmax(&scaled);
    let mut acc = 0.0;
    for (i, lp) in p.iter().enumerate() {
        acc += lp.exp();
        if u < acc {
            return i as u32;
        }
    }
    (p.len() - 1) as u32
}

struct Entry {
    tokens: Vec<u32>,
    seq: SeqId,
    logits: Vec<f32>, // after the last token
    used: u64,
}

/// Prompts already fed, as sequences of a pool, for one model's weights (see the module's notes)
#[derive(Default)]
pub struct PrefixCache {
    entries: Vec<Entry>,
    clock: u64,
    version: u64,
    pub hits: usize,    // prompts found whole
    pub partial: usize, // prompts that began with a cached one
    pub misses: usize,  // prompts fed from the start
    pub evicted: usize, // entries dropped for their blocks
    pub fed: usize,     // prompt tokens fed
}

impl PrefixCache {
    pub fn new() -> PrefixCache {
        PrefixCache::default()
    }

    /// The weights changed: every entry is of the old ones, so all go
    pub fn invalidate(&mut self, pool: &mut BlockPool) {
        for e in self.entries.drain(..) {
            pool.free_sequence(e.seq);
        }
        self.version += 1;
    }

    /// How many times the cache has been invalidated: the weights' version its entries are of
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops the least recently used entry other than `keep`; false if there is none to drop
    fn evict(&mut self, pool: &mut BlockPool, keep: Option<SeqId>) -> bool {
        let victim = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| Some(e.seq) != keep)
            .min_by_key(|(_, e)| e.used)
            .map(|(i, _)| i);
        match victim {
            Some(i) => {
                let e = self.entries.remove(i);
                pool.free_sequence(e.seq);
                self.evicted += 1;
                true
            }
            None => false,
        }
    }

    /// prompt as a sequence of pool, and the logits after it: a cached one, or the longest cached prompt it begins
    /// with forked and the rest fed, or fed whole. The sequence belongs to the cache; fork it to extend it. Also
    /// returns the tokens fed.
    pub fn prompt(
        &mut self,
        model: &Model,
        pool: &mut BlockPool,
        prompt: &[u32],
    ) -> Result<(SeqId, Vec<f32>, usize), Error> {
        assert!(!prompt.is_empty(), "a prompt has at least one token");
        self.clock += 1;
        let now = self.clock;
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| prompt.starts_with(&e.tokens))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i);
        if let Some(i) = best
            && self.entries[i].tokens.len() == prompt.len()
        {
            self.hits += 1;
            self.entries[i].used = now;
            return Ok((self.entries[i].seq, self.entries[i].logits.clone(), 0));
        }
        let (seq, start, mut logits) = match best {
            Some(i) => {
                self.partial += 1;
                self.entries[i].used = now;
                let e = &self.entries[i];
                (pool.fork(e.seq), e.tokens.len(), e.logits.clone())
            }
            None => {
                self.misses += 1;
                (pool.new_sequence(), 0, Vec::new())
            }
        };
        for &t in &prompt[start..] {
            logits = self.feed(model, pool, seq, t)?;
        }
        self.entries.push(Entry {
            tokens: prompt.to_vec(),
            seq,
            logits: logits.clone(),
            used: now,
        });
        self.fed += prompt.len() - start;
        Ok((seq, logits, prompt.len() - start))
    }

    /// One token fed to seq, evicting other entries while the pool is full (a full pool fails before writing, so the
    /// token is fed again as if nothing happened)
    fn feed(&mut self, model: &Model, pool: &mut BlockPool, seq: SeqId, token: u32) -> Result<Vec<f32>, Error> {
        loop {
            match model.forward(token, &mut pool.view(seq)) {
                Err(Error::CacheFull(why)) => {
                    if !self.evict(pool, Some(seq)) {
                        pool.free_sequence(seq);
                        return Err(Error::CacheFull(why));
                    }
                }
                r => return r,
            }
        }
    }
}

/// The blocks one sample of a prompt of p tokens can take beyond the prompt's full blocks, which it shares: its own
/// tokens, and the copy of the prompt's partial last block
fn sample_blocks(pool: &BlockPool, prompt: usize, max_tokens: usize) -> usize {
    let bt = pool.block_tokens();
    (prompt + max_tokens).div_ceil(bt) - prompt / bt
}

/// n samples of up to max_tokens tokens after prompt, each with its tokens' log-probabilities (see the module's
/// notes). The prompt comes from cache, and stays there.
pub fn rollout(
    model: &Model,
    pool: &mut BlockPool,
    cache: &mut PrefixCache,
    prompt: &[u32],
    n: usize,
    max_tokens: usize,
    sampling: Sampling,
) -> Result<Group, Error> {
    let (base, logits, prompt_fed) = cache.prompt(model, pool, prompt)?;
    let per = sample_blocks(pool, prompt.len(), max_tokens);
    let eos = model.config.eos;
    let mut group = Group {
        samples: Vec::with_capacity(n),
        waves: 0,
        prompt_fed,
        fed: prompt_fed,
    };
    let mut next = 0;
    while next < n {
        // As many as fit at their worst case, other prompts evicted for room first
        while pool.free_blocks() < per * (n - next) && cache.evict(pool, Some(base)) {}
        let wave = (pool.free_blocks() / per).min(n - next);
        if wave == 0 {
            return Err(Error::CacheFull(format!(
                "one sample of up to {max_tokens} tokens after a {}-token prompt can take {per} blocks, and {} are free",
                prompt.len(),
                pool.free_blocks()
            )));
        }
        group.waves += 1;
        struct Live {
            seq: SeqId,
            rng: Rng,
            logits: Vec<f32>,
            sample: Sample,
            done: bool,
        }
        let mut live: Vec<Live> = (next..next + wave)
            .map(|i| Live {
                seq: pool.fork(base),
                rng: Rng::new(sampling.seed, i as u64),
                logits: logits.clone(),
                sample: Sample {
                    tokens: Vec::new(),
                    logprobs: Vec::new(),
                },
                done: false,
            })
            .collect();
        // One token for every sample at each step, as a batch would
        while live.iter().any(|s| !s.done) {
            for s in live.iter_mut().filter(|s| !s.done) {
                let token = draw(&s.logits, sampling.temperature, &mut s.rng);
                s.sample.tokens.push(token);
                s.sample.logprobs.push(log_softmax(&s.logits)[token as usize]);
                if s.sample.tokens.len() == max_tokens || Some(token) == eos {
                    s.done = true;
                } else {
                    s.logits = model.forward(token, &mut pool.view(s.seq))?; // within the wave's reservation
                    group.fed += 1;
                }
            }
        }
        for s in live {
            pool.free_sequence(s.seq);
            group.samples.push(s.sample);
        }
        next += wave;
    }
    Ok(group)
}

/// Each sample's tokens' log-probabilities after prompt, teacher-forced: the trainer's side of [`rollout`], one
/// sample at a time on a fork of the cached prompt
pub fn score(
    model: &Model,
    pool: &mut BlockPool,
    cache: &mut PrefixCache,
    prompt: &[u32],
    samples: &[Vec<u32>],
) -> Result<Vec<Vec<f64>>, Error> {
    let (base, logits, _) = cache.prompt(model, pool, prompt)?;
    let mut out = Vec::with_capacity(samples.len());
    for tokens in samples {
        let per = sample_blocks(pool, prompt.len(), tokens.len());
        while pool.free_blocks() < per && cache.evict(pool, Some(base)) {}
        let seq = pool.fork(base);
        let mut logits = logits.clone();
        let mut lps = Vec::with_capacity(tokens.len());
        for (i, &t) in tokens.iter().enumerate() {
            lps.push(log_softmax(&logits)[t as usize]);
            if i + 1 < tokens.len() {
                match model.forward(t, &mut pool.view(seq)) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        pool.free_sequence(seq);
                        return Err(e);
                    }
                }
            }
        }
        pool.free_sequence(seq);
        out.push(lps);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WeightsFile;
    use crate::kv::KvCache;

    fn model() -> Model {
        // A file per test: tests run in parallel
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("novalm-rollout-{}-{n}.nvw", std::process::id()));
        crate::tiny::write(&path, 7).unwrap();
        let weights = WeightsFile::read(&path).unwrap(); // read into memory, so the file can go
        std::fs::remove_file(&path).unwrap();
        Model::new(weights).unwrap()
    }

    const SAMPLING: Sampling = Sampling {
        temperature: 1.0,
        seed: 42,
    };

    fn prompt() -> Vec<u32> {
        (0..21).map(|i| (i * 37 % 200) as u32).collect()
    }

    #[test]
    fn rollout_logprobs_are_the_trainers() {
        let m = model();
        let mut pool = BlockPool::new(&m.config, 64, 8);
        let mut cache = PrefixCache::new();
        let group = rollout(&m, &mut pool, &mut cache, &prompt(), 6, 12, SAMPLING).unwrap();
        assert_eq!(group.samples.len(), 6);
        let tokens: Vec<Vec<u32>> = group.samples.iter().map(|s| s.tokens.clone()).collect();
        // Scored on the trainer's side, through the cached prompt, and from scratch on a contiguous cache
        let scored = score(&m, &mut pool, &mut cache, &prompt(), &tokens).unwrap();
        for (s, lp) in group.samples.iter().zip(&scored) {
            assert_eq!(&s.logprobs, lp);
            let mut fresh = KvCache::new(&m.config, prompt().len() + s.tokens.len());
            let mut logits = m.prefill(&prompt(), &mut fresh).unwrap().pop().unwrap();
            for (i, &t) in s.tokens.iter().enumerate() {
                assert_eq!(log_softmax(&logits)[t as usize], s.logprobs[i]);
                logits = m.forward(t, &mut fresh).unwrap();
            }
        }
        // The samples differ (temperature 1), and the prompt was fed once for the group and not again to score
        assert!(tokens.iter().any(|t| t != &tokens[0]));
        assert_eq!(group.prompt_fed, prompt().len());
        assert_eq!((cache.misses, cache.hits), (1, 1));
    }

    #[test]
    fn waves_give_the_same_samples() {
        let m = model();
        let mut big = BlockPool::new(&m.config, 64, 8);
        let one = rollout(&m, &mut big, &mut PrefixCache::new(), &prompt(), 8, 12, SAMPLING).unwrap();
        assert_eq!(one.waves, 1);
        // Room for the prompt and two samples at a time: four waves, the same tokens
        let per = sample_blocks(&big, prompt().len(), 12);
        let mut small = BlockPool::new(&m.config, prompt().len().div_ceil(8) + 2 * per, 8);
        let waves = rollout(&m, &mut small, &mut PrefixCache::new(), &prompt(), 8, 12, SAMPLING).unwrap();
        assert_eq!(waves.waves, 4);
        assert_eq!(waves.samples, one.samples);
        // Too small for even one sample is an error, not a hang
        let mut tiny = BlockPool::new(&m.config, prompt().len().div_ceil(8) + per - 1, 8);
        assert!(matches!(
            rollout(&m, &mut tiny, &mut PrefixCache::new(), &prompt(), 2, 12, SAMPLING),
            Err(Error::CacheFull(_))
        ));
    }

    #[test]
    fn the_prefix_cache_feeds_each_prefix_once_until_the_weights_change() {
        let m = model();
        let mut pool = BlockPool::new(&m.config, 64, 8);
        let mut cache = PrefixCache::new();
        let system: Vec<u32> = prompt();
        let question = [system.clone(), vec![5, 6, 7]].concat();
        let a = rollout(&m, &mut pool, &mut cache, &system, 2, 4, SAMPLING).unwrap();
        let b = rollout(&m, &mut pool, &mut cache, &question, 2, 4, SAMPLING).unwrap();
        let c = rollout(&m, &mut pool, &mut cache, &question, 2, 4, SAMPLING).unwrap();
        assert_eq!((a.prompt_fed, b.prompt_fed, c.prompt_fed), (21, 3, 0));
        assert_eq!((cache.misses, cache.partial, cache.hits), (1, 1, 1));
        // From the cache or not, the same samples
        let fresh = rollout(
            &m,
            &mut BlockPool::new(&m.config, 64, 8),
            &mut PrefixCache::new(),
            &question,
            2,
            4,
            SAMPLING,
        );
        assert_eq!(fresh.unwrap().samples, c.samples);
        // After an update the cached keys and values are stale: all go, and their blocks with them
        cache.invalidate(&mut pool);
        assert_eq!((cache.len(), cache.version(), pool.free_blocks()), (0, 1, 64));
    }

    #[test]
    fn full_pools_evict_old_prompts() {
        let m = model();
        let per = sample_blocks(&BlockPool::new(&m.config, 1, 8), 21, 4);
        // Two prompts of 3 blocks and one sample: p1's blocks are needed for p2's sample
        let mut pool = BlockPool::new(&m.config, 3 + 3 + per - 1, 8);
        let mut cache = PrefixCache::new();
        let p1 = prompt();
        let p2: Vec<u32> = p1.iter().map(|t| t + 1).collect();
        rollout(&m, &mut pool, &mut cache, &p1, 1, 4, SAMPLING).unwrap();
        // p2 needs p1's blocks for its sample: p1 goes
        rollout(&m, &mut pool, &mut cache, &p2, 1, 4, SAMPLING).unwrap();
        assert_eq!((cache.len(), cache.evicted), (1, 1));
    }

    #[test]
    fn temperature_zero_is_greedy() {
        let m = model();
        let mut pool = BlockPool::new(&m.config, 64, 8);
        let g = rollout(
            &m,
            &mut pool,
            &mut PrefixCache::new(),
            &prompt(),
            3,
            10,
            Sampling {
                temperature: 0.0,
                seed: 1,
            },
        )
        .unwrap();
        let greedy = m.generate_greedy(&prompt(), 10).unwrap();
        for s in &g.samples {
            assert_eq!(s.tokens, greedy[..s.tokens.len()]);
        }
    }
}
