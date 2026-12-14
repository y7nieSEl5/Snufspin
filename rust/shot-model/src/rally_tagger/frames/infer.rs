use super::*;
use crate::{data::ShotInput, motion::values};
use serde_json::{Value, json};
use std::io::{BufWriter, Write};

use super::super::infer::InferArgs;

pub(super) struct Predictions {
    events: Vec<[f32; EVENT_COUNT]>,
    clean: Vec<f32>,
    phase: Vec<[f32; 5]>,
}

fn predict(
    model: &Model,
    config: &Config,
    data: &data::Prepared,
    dev: &Device,
) -> Result<Predictions> {
    let mut events = vec![[0.; EVENT_COUNT]; data.len()];
    let mut clean = vec![0.; data.inputs.detections.len()];
    let mut phase = vec![[0.; 5]; clean.len()];
    for crop in data.crops() {
        let batch = Batch::new(&[&crop], config, dev);
        let (signals, _, cleanliness, phases) = model.forward(&batch);
        let signal = values(sigmoid(signals));
        let cleanliness = values(sigmoid(cleanliness + 5_f32.ln()));
        let phases = values(softmax(phases, 2));
        ensure!(
            signal
                .iter()
                .chain(&cleanliness)
                .chain(&phases)
                .all(|x| x.is_finite()),
            "nonfinite frame-event prediction"
        );
        for i in crop.scored_frames.clone() {
            events[crop.frame_origin + i]
                .copy_from_slice(&signal[i * EVENT_COUNT..(i + 1) * EVENT_COUNT]);
        }
        for i in crop.scored_observations {
            clean[crop.observation_origin + i] = cleanliness[i];
            phase[crop.observation_origin + i].copy_from_slice(&phases[i * 5..(i + 1) * 5]);
        }
    }
    Ok(Predictions {
        events,
        clean,
        phase,
    })
}

fn locate(times: &[f32], t: f32) -> usize {
    let next = times.partition_point(|&s| s < t);
    if next == 0 || (next < times.len() && times[next] - t < t - times[next - 1]) {
        next
    } else {
        next - 1
    }
}

fn activity<const STATES: usize>(
    times: &[f32],
    d: &[Detection],
    predictions: &Predictions,
) -> Vec<[f32; STATES]> {
    let mut evidence = vec![[0.; STATES]; times.len()];
    for (i, obs) in d.iter().enumerate() {
        let [dead, in_far, post_far, in_near, post_near] = predictions.phase[i];
        let pooled = [dead, in_far + in_near, post_far + post_near];
        let prob: &[f32] = if STATES == 5 {
            &predictions.phase[i]
        } else {
            &pooled
        };
        for (total, &p) in evidence[locate(times, obs.time_s)].iter_mut().zip(prob) {
            *total += 0.16 * predictions.clean[i] * (p.max(0.025).ln() + 3_f32.ln());
        }
    }
    evidence
}

fn export(
    clip: &Clip,
    data: &data::Prepared,
    predictions: &Predictions,
    calls: &[decode::Candidate],
    active: Option<&[bool]>,
    shots: &mut impl Write,
) -> Result<Value> {
    let times = data.times();
    let detections = &data.inputs.detections;
    let mut hits = Vec::new();
    let mut bounces = Vec::new();
    let mut nets = Vec::new();
    for (i, call) in calls.iter().enumerate() {
        let t = times[call.frame];
        let mark = json!({"frame":call.frame,"time_s":t,"score":call.probability});
        match call.kind {
            Kind::Hit => {
                let id = format!(
                    "{}-{}",
                    clip.id
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| clip.id.to_string()),
                    hits.len()
                );
                let mut saw_bounce = false;
                let end = calls[i + 1..]
                    .iter()
                    .find(|c| match c.kind {
                        Kind::Hit | Kind::Net => true,
                        Kind::Bounce => std::mem::replace(&mut saw_bounce, true),
                    })
                    .map_or(f32::INFINITY, |c| times[c.frame]);
                let end = end.min(
                    active
                        .and_then(|mask| mask[call.frame + 1..].iter().position(|&live| !live))
                        .map_or(f32::INFINITY, |offset| times[call.frame + 1 + offset]),
                );
                let a = detections.partition_point(|d| d.time_s < t);
                let b = detections.partition_point(|d| d.time_s < end);
                let ds: Vec<_> = (a..b)
                    .filter(|&j| predictions.clean[j] >= 0.45 && predictions.phase[j][0] < 0.70)
                    .map(|j| Detection {
                        time_s: detections[j].time_s - t,
                        pixel: detections[j].pixel,
                    })
                    .collect();
                let mut hit = mark;
                hit["id"] = json!(id);
                hit["has_shot"] = json!(ds.len() >= 2);
                if ds.len() >= 2 {
                    let end_s = t + ds.last().unwrap().time_s;
                    let input = ShotInput {
                        camera: clip.camera.clone(),
                        duration_s: ds.last().unwrap().time_s,
                        detections: ds,
                        bounce: None,
                        outgoing_detections: vec![],
                        pre_contact: None,
                        score_frames: vec![],
                    };
                    input.validate()?;
                    hit["end_s"] = json!(end_s);
                    writeln!(shots, "{}", json!({"id":id,"input":input}))?;
                }
                hits.push(hit);
            }
            Kind::Bounce => bounces.push(mark),
            Kind::Net => nets.push(mark),
        }
    }
    Ok(json!({"id":clip.id,"hits":hits,"bounces":bounces,"nets":nets}))
}

pub(in crate::rally_tagger) fn infer(args: InferArgs, dev: &Device) -> Result<()> {
    let meta: Metadata = crate::read_json(&args.checkpoint.join("tagger.json"))?;
    let thresholds: [f32; EVENT_COUNT] = args
        .thresholds
        .as_deref()
        .unwrap_or(&[0.50, 0.50, 0.50])
        .try_into()
        .context("expected hit,bounce,net thresholds")?;
    ensure!(
        thresholds.iter().all(|&x| 0. < x && x < 1.),
        "event thresholds must be between zero and one"
    );
    let model = Model::new(&meta.config, dev)
        .try_load_file(meta.weights(&args.checkpoint))
        .map_err(|e| anyhow::anyhow!("load event model: {e:?}"))?
        .valid();
    let inputs = BufReader::new(File::open(args.inputs)?);
    fs::create_dir(&args.output).context("use a new output directory")?;
    let make =
        |name| Ok::<_, std::io::Error>(BufWriter::new(File::create_new(args.output.join(name))?));
    let mut events = make("events.jsonl")?;
    let mut frames = make("frames.jsonl")?;
    let mut shots = make("shots.jsonl")?;
    for (i, line) in inputs.lines().enumerate() {
        let context = || format!("rally on line {}", i + 1);
        let clip: Clip = serde_json::from_str(&line?).with_context(context)?;
        let data = clip.prepare(&meta.config, false).with_context(context)?;
        let predictions = predict(&model, &meta.config, &data, dev)?;
        let times = data.times();
        let (calls, active) = if args.joint_events {
            let rays: Vec<_> = data
                .inputs
                .detections
                .iter()
                .map(|d| (d.time_s, clip.camera.ray(d.pixel)))
                .collect();
            let turn = |i: usize| motion::turn_evidence(&rays, times[i]);
            let seq = if args.directional {
                let evidence = activity::<5>(times, &data.inputs.detections, &predictions);
                decode::joint(times, &predictions.events, &evidence, thresholds, turn)
            } else {
                let evidence = activity::<3>(times, &data.inputs.detections, &predictions);
                decode::joint(times, &predictions.events, &evidence, thresholds, turn)
            };
            (seq.events, Some(seq.active))
        } else {
            (decode::peaks(times, &predictions.events, thresholds), None)
        };
        let row = export(
            &clip,
            &data,
            &predictions,
            &calls,
            active.as_deref(),
            &mut shots,
        )?;
        writeln!(events, "{row}")?;
        writeln!(
            frames,
            "{}",
            json!({"id":clip.id,"frame_times_s":times,
            "classes":Kind::ALL,"probabilities":predictions.events})
        )?;
    }
    shots.flush()?;
    frames.flush()?;
    Ok(events.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_with_no_observations_still_receive_event_scores() {
        let dev = Device::cuda(0);
        let config = Config::default();
        let model = Model::new(&config, &dev).valid();
        let camera = crate::geometry::look_at([-7., 5., 2.], [10., 5., 1.], 1200.);
        let clip: Clip = serde_json::from_value(json!({
            "id": "missing", "camera": camera,
            "frame_times_s": [0., 0.04, 0.085, 7., 7.1, 21.],
            "samples": []
        }))
        .unwrap();
        let prepared = clip.prepare(&config, false).unwrap();
        let pred = predict(&model, &config, &prepared, &dev).unwrap();
        assert_eq!(pred.events.len(), 6);
        assert!(pred.events.iter().flatten().all(|&v| v > 0. && v < 1.));
        assert!(pred.clean.is_empty());
    }
}
