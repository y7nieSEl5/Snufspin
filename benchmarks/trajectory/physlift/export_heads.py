"""Instrument isolated archives for read-only feature export, preserving inference."""
from pathlib import Path
import sys


def patch(path, flag, changes):
    text = path.read_text()
    if flag in text:
        return
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError((path, before))
        text = text.replace(before, after)
    path.write_text(text)


def motion(crate):
    patch(crate/"src/rally_tagger/frames/infer.rs", "motion_states", [
        ("struct Predictions {", "struct Predictions {\n    motion_states: Vec<[f32; 6]>,"),
        ("    model: &Model,", "    model: &Model,\n    head: Option<&Linear>,"),
        ("    let mut events = vec!", "    let mut motion_states = vec![[0.;6]; data.len()];\n    let mut events = vec!"),
        ("let (signals, _, cleanliness, phases) = model.forward(&batch);", """let (signals, features, cleanliness, phases) = model.forward(&batch);
        if let Some(head)=head {
            let raw=values(head.forward(features));
            for j in crop.scored_frames.clone() {
                let p=&raw[6*j..6*j+6];
                ensure!(p.iter().all(|v|v.is_finite()), "nonfinite motion");
                motion_states[crop.frame_origin+j]=[p[0]*12.+11.885,p[1]*5.+5.485,p[2]*2.+1.,
                    p[3]*25.,p[4]*6.,p[5]*6.];
            }
        }"""),
        ("    Ok(Predictions {", "    Ok(Predictions {\n        motion_states,"),
        ("    let inputs = BufReader", """    let head = if meta.flight_weight.is_some() {
        Some(LinearConfig::new(QUERY_HIDDEN, 6).init(dev)
            .try_load_file(args.checkpoint.join(format!("flight-{:03}.bpk",meta.epoch)))
            .map_err(|e|anyhow::anyhow!("load flight head: {e:?}"))?.valid())
    } else {None};
    let inputs = BufReader"""),
        ("predict(&model, &meta.config,", "predict(&model, head.as_ref(), &meta.config,"),
        ("predict(&model, &config,", "predict(&model, None, &config,"),
        ('"classes":Kind::ALL', '''"states":head.as_ref().map(|_| &predictions.motion_states),
            "clean":predictions.clean, "classes":Kind::ALL''')])


def depth(crate):
    patch(crate/"src/stage2_inference.rs", "neural_depth_m", [
        ("struct ResultRow {", "struct ResultRow {\n    neural_depth_m: Vec<f32>,"),
        ("        confidence: neural.confidence.clone(),",
         "        confidence: neural.confidence.clone(),\n        neural_depth_m: neural.depth.clone(),")])


if __name__ == "__main__":
    motion(Path(sys.argv[1]))
    depth(Path(sys.argv[2]))
