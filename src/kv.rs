//! The KV cache (L3): where attention keeps every token's keys and values.
//!
//! [`KvStore`] is what the forward pass needs of a cache: room for the next token, a place to store its keys and
//! values, and a way to read a past token's. Two caches implement it:
//!
//! - [`KvCache`], contiguous: `[layer][position][KV head][head dim]` for a fixed number of positions, allocated up
//!   front for the longest sequence allowed. Simple, and the baseline: most of it sits empty when sequences are short.
//! - [`BlockPool`], paged, as vLLM's PagedAttention: one pool of blocks of `block_tokens` positions (every layer's keys
//!   and values for those positions), shared by all sequences. A sequence is a block table, the ids of its blocks in
//!   order; position p is slot p % B of block table[p / B]. A sequence holds only the blocks it has filled, at most
//!   B - 1 positions more than its length.
//!
//! Sharing. [`BlockPool::fork`] makes a sequence that shares all of another's blocks (the samples or beams of one
//! prompt): each block has a reference count, and the prompt's keys and values are held once. A full block is never
//! written again, so sharing it is free; the last, partly filled block is copied by the first sequence to write a new
//! token into it (copy-on-write), and from then on each has its own.

use crate::Error;
use crate::model::Config;

/// What the forward pass needs of a cache
pub trait KvStore {
    /// Makes room for the next token: its position, or Error::CacheFull
    fn begin_token(&mut self) -> Result<usize, Error>;
    /// The token's keys and values for a layer: kv_heads x head_dim each
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]);
    /// A past token's key for one KV head
    fn key(&self, layer: usize, pos: usize, head: usize) -> &[f32];
    fn value(&self, layer: usize, pos: usize, head: usize) -> &[f32];
    /// The token is stored: the sequence is one longer
    fn end_token(&mut self);
}

/// The contiguous cache: [layer][position][kv head][head dim], for capacity positions, allocated up front
pub struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    pub len: usize,
    pub capacity: usize,
    kv_dim: usize,
    head_dim: usize,
}

impl KvCache {
    pub fn new(c: &Config, capacity: usize) -> KvCache {
        let kv_dim = c.kv_heads * c.head_dim;
        let n = c.layers * capacity * kv_dim;
        KvCache {
            keys: vec![0.0; n],
            values: vec![0.0; n],
            len: 0,
            capacity,
            kv_dim,
            head_dim: c.head_dim,
        }
    }

    /// The bytes it holds
    pub fn bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * 4
    }

    fn at(&self, layer: usize, pos: usize) -> usize {
        (layer * self.capacity + pos) * self.kv_dim
    }
}

impl KvStore for KvCache {
    fn begin_token(&mut self) -> Result<usize, Error> {
        if self.len == self.capacity {
            return Err(Error::CacheFull(format!("the cache holds {} tokens", self.capacity)));
        }
        Ok(self.len)
    }

    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let i = self.at(layer, pos);
        self.keys[i..i + self.kv_dim].copy_from_slice(k);
        self.values[i..i + self.kv_dim].copy_from_slice(v);
    }

    fn key(&self, layer: usize, pos: usize, head: usize) -> &[f32] {
        let i = self.at(layer, pos) + head * self.head_dim;
        &self.keys[i..i + self.head_dim]
    }

    fn value(&self, layer: usize, pos: usize, head: usize) -> &[f32] {
        let i = self.at(layer, pos) + head * self.head_dim;
        &self.values[i..i + self.head_dim]
    }

    fn end_token(&mut self) {
        self.len += 1;
    }
}

/// A sequence in a pool: its handle
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeqId(usize);

#[derive(Clone, Debug, Default)]
struct Sequence {
    blocks: Vec<u32>, // the block table
    len: usize,       // tokens stored
}

/// What a pool has done: for measuring
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub blocks_in_use: usize,
    pub peak_blocks_in_use: usize,
    pub copies: usize, // copy-on-write copies of shared blocks
}

/// The paged cache: a pool of blocks, and the sequences' block tables
pub struct BlockPool {
    block_tokens: usize,
    layers: usize,
    kv_dim: usize,
    head_dim: usize,
    keys: Vec<f32>, // block b, layer l, slot s at ((b * layers + l) * block_tokens + s) * kv_dim
    values: Vec<f32>,
    refs: Vec<u32>, // each block's reference count: the block tables it is in
    free: Vec<u32>, // blocks no table holds; the last is used first
    sequences: Vec<Option<Sequence>>,
    stats: PoolStats,
}

impl BlockPool {
    /// A pool of blocks blocks of block_tokens positions each, allocated now
    pub fn new(c: &Config, blocks: usize, block_tokens: usize) -> BlockPool {
        assert!(block_tokens > 0 && blocks <= u32::MAX as usize);
        let kv_dim = c.kv_heads * c.head_dim;
        let n = blocks * c.layers * block_tokens * kv_dim;
        BlockPool {
            block_tokens,
            layers: c.layers,
            kv_dim,
            head_dim: c.head_dim,
            keys: vec![0.0; n],
            values: vec![0.0; n],
            refs: vec![0; blocks],
            free: (0..blocks as u32).rev().collect(),
            sequences: Vec::new(),
            stats: PoolStats::default(),
        }
    }

    /// The bytes one block holds: its positions' keys and values in every layer
    pub fn block_bytes(&self) -> usize {
        2 * self.layers * self.block_tokens * self.kv_dim * 4
    }

    pub fn blocks(&self) -> usize {
        self.refs.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    /// A new, empty sequence
    pub fn new_sequence(&mut self) -> SeqId {
        self.sequences.push(Some(Sequence::default()));
        SeqId(self.sequences.len() - 1)
    }

    /// A new sequence that shares all of from's tokens: its blocks, each one more reference
    pub fn fork(&mut self, from: SeqId) -> SeqId {
        let s = self.seq(from).clone();
        for &b in &s.blocks {
            self.refs[b as usize] += 1;
        }
        self.sequences.push(Some(s));
        SeqId(self.sequences.len() - 1)
    }

    /// Ends a sequence: its blocks go back to the pool when no other sequence holds them
    pub fn free_sequence(&mut self, id: SeqId) {
        let s = self.sequences[id.0].take().expect("a sequence freed twice");
        for b in s.blocks {
            self.release(b);
        }
    }

    pub fn len(&self, id: SeqId) -> usize {
        self.seq(id).len
    }

    /// The sequence's block table
    pub fn table(&self, id: SeqId) -> &[u32] {
        &self.seq(id).blocks
    }

    /// How many sequences hold block b
    pub fn refs(&self, block: u32) -> u32 {
        self.refs[block as usize]
    }

    /// The sequence as a cache the forward pass can use
    pub fn view(&mut self, id: SeqId) -> Paged<'_> {
        assert!(self.sequences[id.0].is_some(), "a freed sequence");
        Paged { pool: self, id }
    }

    fn seq(&self, id: SeqId) -> &Sequence {
        self.sequences[id.0].as_ref().expect("a freed sequence")
    }

    fn seq_mut(&mut self, id: SeqId) -> &mut Sequence {
        self.sequences[id.0].as_mut().expect("a freed sequence")
    }

    fn allocate(&mut self) -> Result<u32, Error> {
        let b = self.free.pop().ok_or_else(|| {
            Error::CacheFull(format!(
                "all {} blocks of {} tokens are in use",
                self.blocks(),
                self.block_tokens
            ))
        })?;
        self.refs[b as usize] = 1;
        self.stats.blocks_in_use += 1;
        self.stats.peak_blocks_in_use = self.stats.peak_blocks_in_use.max(self.stats.blocks_in_use);
        Ok(b)
    }

    fn release(&mut self, b: u32) {
        let r = &mut self.refs[b as usize];
        *r -= 1;
        if *r == 0 {
            self.free.push(b);
            self.stats.blocks_in_use -= 1;
        }
    }

    fn block_range(&self, b: u32) -> std::ops::Range<usize> {
        let n = self.layers * self.block_tokens * self.kv_dim;
        b as usize * n..(b as usize + 1) * n
    }

    // Where position pos of layer layer is, in keys and values
    fn at(&self, id: SeqId, layer: usize, pos: usize) -> usize {
        let block = self.seq(id).blocks[pos / self.block_tokens] as usize;
        ((block * self.layers + layer) * self.block_tokens + pos % self.block_tokens) * self.kv_dim
    }
}

/// One sequence of a pool, as a cache
pub struct Paged<'a> {
    pool: &'a mut BlockPool,
    id: SeqId,
}

impl KvStore for Paged<'_> {
    fn begin_token(&mut self) -> Result<usize, Error> {
        let p = &mut *self.pool;
        let pos = p.seq(self.id).len;
        if pos.is_multiple_of(p.block_tokens) {
            // a new block for this position
            let b = p.allocate()?;
            p.seq_mut(self.id).blocks.push(b);
        } else {
            // the last block is partly filled: write into it only if no other sequence holds it
            let last = *p.seq(self.id).blocks.last().unwrap();
            if p.refs[last as usize] > 1 {
                let copy = p.allocate()?;
                let (from, to) = (p.block_range(last), p.block_range(copy));
                p.keys.copy_within(from.clone(), to.start);
                p.values.copy_within(from, to.start);
                p.release(last);
                *p.seq_mut(self.id).blocks.last_mut().unwrap() = copy;
                p.stats.copies += 1;
            }
        }
        Ok(pos)
    }

    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let i = self.pool.at(self.id, layer, pos);
        let d = self.pool.kv_dim;
        self.pool.keys[i..i + d].copy_from_slice(k);
        self.pool.values[i..i + d].copy_from_slice(v);
    }

    fn key(&self, layer: usize, pos: usize, head: usize) -> &[f32] {
        let i = self.pool.at(self.id, layer, pos) + head * self.pool.head_dim;
        &self.pool.keys[i..i + self.pool.head_dim]
    }

    fn value(&self, layer: usize, pos: usize, head: usize) -> &[f32] {
        let i = self.pool.at(self.id, layer, pos) + head * self.pool.head_dim;
        &self.pool.values[i..i + self.pool.head_dim]
    }

    fn end_token(&mut self) {
        self.pool.seq_mut(self.id).len += 1;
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
            vocab: 10,
            rope_theta: 10000.0,
            eps: 1e-5,
            tied: true,
            max_positions: 64,
            eos: None,
        }
    }

    // Appends tokens 0..n to a sequence: in each layer, the key of position p is all (seq tag + p + layer / 10)
    fn append(pool: &mut BlockPool, id: SeqId, tag: f32, n: usize) {
        for _ in 0..n {
            let mut v = pool.view(id);
            let pos = v.begin_token().unwrap();
            for l in 0..2 {
                let x = tag + pos as f32 + l as f32 / 10.0;
                v.store(l, pos, &[x; 4], &[-x; 4]);
            }
            v.end_token();
        }
    }

    fn keys(pool: &mut BlockPool, id: SeqId, layer: usize) -> Vec<f32> {
        let n = pool.len(id);
        let v = pool.view(id);
        (0..n).map(|p| v.key(layer, p, 0)[0]).collect()
    }

    #[test]
    fn blocks_hold_what_is_written_and_come_back() {
        let mut pool = BlockPool::new(&tiny(), 8, 4);
        let a = pool.new_sequence();
        append(&mut pool, a, 0.0, 10);
        assert_eq!(pool.table(a).len(), 3, "10 tokens in blocks of 4");
        assert_eq!(
            keys(&mut pool, a, 1),
            (0..10).map(|p| p as f32 + 0.1).collect::<Vec<_>>()
        );
        assert_eq!(pool.free_blocks(), 5);
        pool.free_sequence(a);
        assert_eq!(
            (
                pool.free_blocks(),
                pool.stats().blocks_in_use,
                pool.stats().peak_blocks_in_use
            ),
            (8, 0, 3)
        );
    }

    // A fork shares every block; the first write into the shared partial block copies it, once
    #[test]
    fn forks_share_and_copy_on_write() {
        let mut pool = BlockPool::new(&tiny(), 8, 4);
        let a = pool.new_sequence();
        append(&mut pool, a, 0.0, 6); // blocks: full, half
        let b = pool.fork(a);
        assert_eq!(pool.table(a), pool.table(b));
        assert!(pool.table(a).iter().all(|&blk| pool.refs(blk) == 2));
        assert_eq!(pool.stats().blocks_in_use, 2, "the prompt is held once");

        append(&mut pool, b, 100.0, 1); // b writes position 6: copies the half block
        assert_eq!(pool.stats().copies, 1);
        assert_eq!(pool.table(a)[0], pool.table(b)[0], "the full block stays shared");
        assert_ne!(pool.table(a)[1], pool.table(b)[1]);
        append(&mut pool, a, 200.0, 1); // a's half block is its own again: no copy
        assert_eq!(pool.stats().copies, 1);

        let (ka, kb) = (keys(&mut pool, a, 0), keys(&mut pool, b, 0));
        assert_eq!(ka[..6], kb[..6], "the shared prompt");
        assert_eq!((ka[6], kb[6]), (206.0, 106.0), "each its own token after it");

        pool.free_sequence(a);
        assert_eq!(
            pool.stats().blocks_in_use,
            2,
            "b still holds the shared block and its copy"
        );
        pool.free_sequence(b);
        assert_eq!(pool.free_blocks(), 8);
    }

    #[test]
    fn a_full_pool_is_an_error() {
        let mut pool = BlockPool::new(&tiny(), 2, 4);
        let a = pool.new_sequence();
        append(&mut pool, a, 0.0, 8);
        assert!(matches!(pool.view(a).begin_token(), Err(Error::CacheFull(_))));
        assert_eq!(pool.len(a), 8, "the failed token left nothing behind");
        let mut c = KvCache::new(&tiny(), 1);
        c.begin_token().unwrap();
        c.end_token();
        assert!(matches!(c.begin_token(), Err(Error::CacheFull(_))));
    }
}
