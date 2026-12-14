//! Held-out simulator diagnostics, never a source of event predictions.
use super::*;
use crate::motion::values;
use serde_json::json;

#[derive(clap::Args)]
pub struct Args {
    checkpoint: PathBuf,
    test: PathBuf,
}

#[derive(Default)]
struct Errors {
    frames: usize,
    error: [f64; 6],
    direction_ok: usize,
}

impl Errors {
    fn add(&mut self, pred: &[f32], target: &[f32]) -> Result<()> {
        ensure!(pred.iter().all(|x| x.is_finite()), "nonfinite prediction");
        self.frames += 1;
        self.direction_ok += usize::from(pred[3] * target[3] > 0.);
        for (j, unit) in [12., 5., 2., 25., 6., 6.].into_iter().enumerate() {
            self.error[j] += unit * f64::from((pred[j] - target[j]).abs());
        }
        Ok(())
    }
    fn metrics(&self) -> serde_json::Value {
        if self.frames == 0 {
            return serde_json::Value::Null;
        }
        let n = self.frames as f64;
        let mae = self.error.map(|v| v / n);
        json!({"frames":self.frames,"mae_position_m":&mae[..3],"mae_velocity_m_s":&mae[3..],
            "longitudinal_sign_accuracy":self.direction_ok as f64/n})
    }
}

pub fn score(args: Args, dev: &Device) -> Result<()> {
    let meta: Metadata = crate::read_json(&args.checkpoint.join("tagger.json"))?;
    ensure!(meta.flight_weight.is_some(), "missing flight head");
    let model = Model::new(&meta.config, dev)
        .try_load_file(meta.weights(&args.checkpoint))
        .map_err(|e| anyhow::anyhow!("load event model: {e:?}"))?
        .valid();
    let head = LinearConfig::new(QUERY_HIDDEN, 6)
        .init(dev)
        .try_load_file(
            args.checkpoint
                .join(format!("flight-{:03}.bpk", meta.epoch)),
        )
        .map_err(|e| anyhow::anyhow!("load flight head: {e:?}"))?
        .valid();
    let (clips, _) = read_split(&args.test, &meta.config, None, false)?;
    let mut crops: Vec<_> = clips
        .iter()
        .flatten()
        .filter(|c| !c.flight.is_empty())
        .collect();
    crops.sort_by_key(|c| c.size());
    let mut all = Errors::default();
    let mut gap = Errors::default();
    let mut constant = Errors::default();
    for chunk in crops.chunks(16) {
        let batch = Batch::new(chunk, &meta.config, dev);
        let (_, frame, _, _) = model.forward(&batch);
        let q = frame.dims()[1];
        let pred = values(head.forward(frame));
        for (i, c) in chunk.iter().enumerate() {
            for j in c.scored_frames.clone() {
                if c.flight[j][0] == 0. {
                    continue;
                }
                let y = &c.flight[j][1..];
                let offset = (i * q + j) * 6;
                let p = &pred[offset..offset + 6];
                all.add(p, y)?;
                constant.add(&[0.; 6], y)?;
                if c.frames[j * meta.config.query_width() + 3] == 0. {
                    gap.add(p, y)?;
                }
            }
        }
    }
    ensure!(all.frames > 0, "empty flight test");
    println!(
        "{}",
        json!({"all":all.metrics(),"no_observation":gap.metrics(),"stationary_midcourt":constant.metrics()})
    );
    Ok(())
}
