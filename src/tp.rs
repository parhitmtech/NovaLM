//! How a Llama decoder splits over N ranks for tensor parallelism (NovaComp's docs/DISTRIBUTED.md, P4b), as
//! Megatron-LM splits it: the slices of each weight a rank holds. Host code, on any platform, so the CPU tests check
//! that the ranks' slices add back up to the whole; gpu_tp.rs puts them on the GPUs.

use crate::Error;
use crate::model::{Config, Model};

/// Rows lo..hi of a matrix of `cols` columns
pub fn rows(m: &[f32], cols: usize, lo: usize, hi: usize) -> Vec<f32> {
    m[lo * cols..hi * cols].to_vec()
}

/// Columns lo..hi of a matrix of `cols` columns, as a matrix of hi − lo columns
pub fn columns(m: &[f32], cols: usize, lo: usize, hi: usize) -> Vec<f32> {
    m.chunks(cols).flat_map(|row| row[lo..hi].iter().copied()).collect()
}

/// Whether N ranks split the model evenly: its query heads, KV heads, intermediate size and vocabulary
pub fn check(c: &Config, ranks: usize) -> Result<(), Error> {
    for (what, n) in [
        ("query heads", c.heads),
        ("KV heads", c.kv_heads),
        ("intermediate size", c.intermediate),
        ("vocabulary", c.vocab),
    ] {
        if ranks == 0 || !n.is_multiple_of(ranks) {
            return Err(Error::Format(format!(
                "tensor parallelism over {ranks} GPUs splits the model's {what} ({n}) evenly, and {ranks} does not"
            )));
        }
    }
    Ok(())
}

pub(crate) fn read(model: &Model, name: &str) -> Result<Vec<f32>, Error> {
    let t = model
        .weights()
        .tensor(name)
        .ok_or_else(|| Error::Format(format!("no tensor '{name}'")))?;
    Ok((0..t.len()).map(|i| t.get(i)).collect())
}

/// Layer l's weights for rank r of N, as the kernels read them: the norms whole; q/k/v as one matrix (its query
/// heads' rows of q, then its KV heads' rows of k and of v); the output projection's columns of its heads; gate/up as
/// one matrix (its rows of gate, then of up); the down projection's columns of its share
pub fn shard_layer(model: &Model, l: usize, ranks: usize, r: usize) -> Result<Vec<(&'static str, Vec<f32>)>, Error> {
    let c = &model.config;
    let p = |s: &str| format!("model.layers.{l}.{s}");
    let (hd, h, kv, i) = (c.head_dim, c.heads / ranks, c.kv_heads / ranks, c.intermediate / ranks);
    let mut qkv = rows(
        &read(model, &p("self_attn.q_proj.weight"))?,
        c.hidden,
        r * h * hd,
        (r + 1) * h * hd,
    );
    qkv.extend(rows(
        &read(model, &p("self_attn.k_proj.weight"))?,
        c.hidden,
        r * kv * hd,
        (r + 1) * kv * hd,
    ));
    qkv.extend(rows(
        &read(model, &p("self_attn.v_proj.weight"))?,
        c.hidden,
        r * kv * hd,
        (r + 1) * kv * hd,
    ));
    let o = columns(
        &read(model, &p("self_attn.o_proj.weight"))?,
        c.heads * hd,
        r * h * hd,
        (r + 1) * h * hd,
    );
    let mut gate_up = rows(&read(model, &p("mlp.gate_proj.weight"))?, c.hidden, r * i, (r + 1) * i);
    gate_up.extend(rows(
        &read(model, &p("mlp.up_proj.weight"))?,
        c.hidden,
        r * i,
        (r + 1) * i,
    ));
    let down = columns(
        &read(model, &p("mlp.down_proj.weight"))?,
        c.intermediate,
        r * i,
        (r + 1) * i,
    );
    Ok(vec![
        ("in_norm", read(model, &p("input_layernorm.weight"))?),
        ("post_norm", read(model, &p("post_attention_layernorm.weight"))?),
        ("qkv", qkv),
        ("o", o),
        ("gate_up", gate_up),
        ("down", down),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::WeightsFile;

    #[test]
    fn rows_and_columns() {
        let m: Vec<f32> = (0..12).map(|x| x as f32).collect(); // 3 x 4
        assert_eq!(rows(&m, 4, 1, 3), vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
        assert_eq!(columns(&m, 4, 1, 3), vec![1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);
    }

    // y = W x for a [rows][cols] matrix
    fn matvec(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
        w.chunks(cols)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-5 * (1.0 + y.abs()))
    }

    /// The tiny model (4 query heads on 2 KV heads) over 2 ranks: each rank's q/k/v and gate/up rows are the whole
    /// matrices' rows for its heads and its share; its output and down columns, given its share of their input, sum
    /// over the ranks to the whole product
    #[test]
    fn slices_add_up() {
        let path = std::env::temp_dir().join(format!("tiny-tp-{}.nvw", std::process::id()));
        crate::tiny::write(&path, 11).unwrap();
        let model = Model::new(WeightsFile::open(&path).unwrap()).unwrap();
        let c = model.config.clone();
        let n = 2;
        // The layers split over 2; the tiny vocabulary (an odd number of tokens) does not, which check says
        assert_eq!(check(&c, n).is_err(), !c.vocab.is_multiple_of(n));
        assert!(check(&c, 3).is_err(), "4 query heads do not split over 3");
        let (hd, h, kv, i) = (c.head_dim, c.heads / n, c.kv_heads / n, c.intermediate / n);
        let att: Vec<f32> = (0..c.heads * hd).map(|k| ((k * 7 % 13) as f32 - 6.0) / 5.0).collect();
        let act: Vec<f32> = (0..c.intermediate).map(|k| ((k * 5 % 11) as f32 - 5.0) / 4.0).collect();
        for l in 0..c.layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            let (q, k, v) = (
                read(&model, &p("self_attn.q_proj.weight")).unwrap(),
                read(&model, &p("self_attn.k_proj.weight")).unwrap(),
                read(&model, &p("self_attn.v_proj.weight")).unwrap(),
            );
            let o = read(&model, &p("self_attn.o_proj.weight")).unwrap();
            let down = read(&model, &p("mlp.down_proj.weight")).unwrap();
            let (gate, up) = (
                read(&model, &p("mlp.gate_proj.weight")).unwrap(),
                read(&model, &p("mlp.up_proj.weight")).unwrap(),
            );
            let (mut o_sum, mut down_sum) = (vec![0.0f32; c.hidden], vec![0.0f32; c.hidden]);
            for r in 0..n {
                let shard: std::collections::HashMap<_, _> =
                    shard_layer(&model, l, n, r).unwrap().into_iter().collect();
                let row = c.hidden;
                let mut want = q[r * h * hd * row..(r + 1) * h * hd * row].to_vec();
                want.extend(&k[r * kv * hd * row..(r + 1) * kv * hd * row]);
                want.extend(&v[r * kv * hd * row..(r + 1) * kv * hd * row]);
                assert_eq!(shard["qkv"], want, "layer {l} rank {r}: q/k/v rows");
                let mut want = gate[r * i * row..(r + 1) * i * row].to_vec();
                want.extend(&up[r * i * row..(r + 1) * i * row]);
                assert_eq!(shard["gate_up"], want, "layer {l} rank {r}: gate/up rows");
                for (y, part) in o_sum
                    .iter_mut()
                    .zip(matvec(&shard["o"], h * hd, &att[r * h * hd..(r + 1) * h * hd]))
                {
                    *y += part;
                }
                for (y, part) in down_sum
                    .iter_mut()
                    .zip(matvec(&shard["down"], i, &act[r * i..(r + 1) * i]))
                {
                    *y += part;
                }
            }
            assert!(
                close(&o_sum, &matvec(&o, c.heads * hd, &att)),
                "layer {l}: the output projection's partials"
            );
            assert!(
                close(&down_sum, &matvec(&down, c.intermediate, &act)),
                "layer {l}: the down projection's partials"
            );
        }
        drop(model);
        let _ = std::fs::remove_file(&path);
    }
}
