use super::decode::{Score, decode};
use super::*;
use crate::{data::ShotInput, motion::values};
use serde_json::json;
use std::io::{BufWriter, Write};

#[derive(clap::Args)]
pub struct InferArgs {
    pub(super) checkpoint: PathBuf,
    /// JSONL rows containing id, camera, and samples with time_s and pixel.
    pub(super) inputs: PathBuf,
    /// New directory for events.jsonl and infer-real-physics compatible shots.jsonl.
    pub(super) output: PathBuf,
    /// Optional hit,bounce,net probability thresholds for a frame-event checkpoint.
    #[arg(long, value_delimiter = ',')]
    pub(super) thresholds: Option<Vec<f32>>,
    /// Use joint event and flight decoding for a frame-event checkpoint.
    #[arg(long)]
    pub(super) joint_events: bool,
    /// Split both joint decoder flight phases by destination.
    #[arg(long, requires = "joint_events")]
    pub(super) directional: bool,
}

#[derive(Deserialize)]
struct Input {
    #[serde(alias = "rally_id")]
    id: serde_json::Value,
    camera: Camera,
    samples: Vec<Observation>,
}

pub(super) fn windows(d: &[Detection]) -> Vec<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    let mut ranges = Vec::new();
    let mut first = 0;
    while first < d.len() {
        // Adjacent 12 s windows at 50% stride have disjoint 6 s interiors.
        // Anchor on the clip clock, skipping empty intervals in long pauses.
        let stride = WINDOW / 2.;
        let start = (d[first].time_s / stride).floor() * stride;
        let left = d.partition_point(|s| s.time_s < start - stride / 2.);
        let end = d
            .partition_point(|s| s.time_s < start + stride)
            .max(first + 1);
        let right = d
            .partition_point(|s| s.time_s < start + stride * 1.5)
            .max(end);
        ranges.push((left..right, first..end));
        first = end;
    }
    ranges
}

fn predict(model: &Tagger, inputs: &Inputs, device: &Device) -> Result<Vec<Score>> {
    let width = model.input_width();
    let d = &inputs.detections;
    let mut scores = Vec::with_capacity(d.len());
    for (context, interior) in windows(d) {
        let n = context.len();
        let input = tensor(
            inputs.rows[context.clone()]
                .iter()
                .flat_map(|row| row[..width].iter().copied())
                .collect(),
            [1, n, width],
            device,
        );
        let mask = Tensor::from_data(TensorData::new(vec![false; n], [1, n]), device);
        let time = tensor(
            d[context.clone()].iter().map(|s| s.time_s).collect(),
            [1, n],
            device,
        );
        let output = values(model.forward(input, mask, time));
        for i in interior {
            let k = 8 * (i - context.start);
            let row = &output[k..k + 8];
            ensure!(row.iter().all(|v| v.is_finite()), "nonfinite tagger output");
            // Undo the class weights used in the binary losses.
            scores.push(Score {
                clean: row[0] + 5f32.ln(),
                phase: row[1..6].try_into().unwrap(),
                onset: row[6] - 12f32.ln(),
                offset_s: OFFSET_UNIT * (row[7].max(0.) + (-row[7].abs()).exp().ln_1p()),
            });
        }
    }
    Ok(scores)
}

pub fn infer(args: InferArgs, device: &Device) -> Result<()> {
    #[derive(Deserialize)]
    struct Metadata {
        schema_version: u32,
    }
    let meta: Metadata = crate::read_json(&args.checkpoint.join("tagger.json"))?;
    if meta.schema_version == super::frames::SCHEMA {
        return super::frames::infer::infer(args, device);
    }
    ensure!(
        args.thresholds.is_none() && !args.joint_events,
        "event thresholds and joint decoding require a frame-event checkpoint"
    );
    ensure!(
        matches!(meta.schema_version, 1..=3),
        "unknown tagger schema"
    );
    let model = Tagger::new(device, meta.schema_version)
        .try_load_file(args.checkpoint.join("weights.bpk"))
        .map_err(|e| anyhow::anyhow!("load tagger: {e:?}"))?
        .valid();
    let inputs = BufReader::new(File::open(args.inputs)?);
    fs::create_dir(&args.output).context("use a new output directory")?;
    let mut events = BufWriter::new(File::create_new(args.output.join("events.jsonl"))?);
    let mut shots = BufWriter::new(File::create_new(args.output.join("shots.jsonl"))?);
    for (index, line) in inputs.lines().enumerate() {
        let row: Input = serde_json::from_str(&line?)
            .with_context(|| format!("invalid rally at line {}", index + 1))?;
        let inputs = features(&row.camera, row.samples.iter())?;
        ensure!(
            inputs.detections.first().is_none_or(|d| d.time_s >= 0.),
            "negative clip timestamp"
        );
        let scores = predict(&model, &inputs, device)?;
        let decoded = decode(&inputs.detections, &scores);
        let mut hits = Vec::new();
        for (j, shot) in decoded.into_iter().enumerate() {
            let id = format!(
                "{}-{}",
                row.id
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| row.id.to_string()),
                j
            );
            let input = ShotInput {
                duration_s: shot.detections.last().unwrap().time_s,
                camera: row.camera.clone(),
                detections: shot.detections,
                bounce: None,
                outgoing_detections: vec![],
                pre_contact: None,
                score_frames: vec![],
            };
            input.validate()?;
            hits.push(json!({"id":id,"time_s":shot.time_s,"direction":PHASES[shot.phase]}));
            writeln!(shots, "{}", json!({"id":id,"input":input}))?;
        }
        writeln!(events, "{}", json!({"id":row.id,"hits":hits}))?;
    }
    shots.flush()?;
    Ok(events.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn window_interiors_cover_boundaries_and_pauses_exactly_once() {
        let d = [0., 5.9, 6., 8., 9., 12., 400.].map(|time_s| Detection {
            time_s,
            pixel: [0.; 2],
        });
        let ranges = windows(&d);
        let mut seen = Vec::new();
        for (context, interior) in ranges {
            assert!(context.start <= interior.start && context.end >= interior.end);
            seen.extend(interior);
        }
        assert_eq!(seen, (0..d.len()).collect::<Vec<_>>());
    }
}
