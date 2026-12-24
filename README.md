# AfterẠ

**End-of-turn detection for Vietnamese voice agents.** When a caller goes quiet, are they done talking, or just thinking?

> **Status: work in progress.** The data pipeline, evaluation code and baselines are done. Human labelling is next. No model has been fine-tuned yet, and every result below is preliminary.

## The problem

A voice agent has to decide when to speak. The usual rule is a fixed timeout: wait for a set stretch of silence, then reply. The same silence can mean two different things:

| The caller says, then goes quiet | Meaning | The agent should |
| --- | --- | --- |
| "Cho mình đặt bàn bốn người tối nay nhé." <br> *I'd like a table for four tonight.* | Finished | Reply now |
| "Cho mình đặt bàn cho... ờ..." <br> *I'd like a table for... uh...* | Still thinking | Keep waiting |

*(Examples written for illustration, not taken from the dataset.)*

A short timeout interrupts the second caller. A long one makes the first caller wait. AfterẠ aims to listen to **how** the turn ends and tell the two apart.

[Smart Turn](https://github.com/pipecat-ai/smart-turn), an open-source turn detector, already supports Vietnamese, but the Vietnamese speech in its public v3.2 datasets is synthetic. That leaves two questions:

1. How well does it work on real Vietnamese conversations?
2. Does fine-tuning on real conversations help?

This repository has a first, preliminary answer to question 1. Question 2 is still open.

## How it works

```mermaid
flowchart LR
    mic["Audio, 16 kHz"] --> vad["Silero VAD"]
    vad --> pause{"Silent for<br/>200 ms?"}
    pause -- no --> vad
    pause -- yes --> model["Audio model<br/>hears up to the last 8 s"]
    model --> p{"P(finished) ≥ θ?"}
    p -- yes --> reply["Reply now"]
    p -- no --> wait{"Speaks again<br/>within T seconds?"}
    wait -- yes --> vad
    wait -- no --> reply
```

- **Model input:** the current turn up to 200 ms after speech stops, capped at the last 8 seconds. Nothing later is allowed in, because a live agent would not have heard it yet.
- **Architecture:** a Whisper Tiny encoder, attention pooling and a small MLP, the same design as Smart Turn. Its ONNX weights are ported to PyTorch, so fine-tuning can start from them.
- **Fallback:** if the model says "not finished" and the caller stays silent, the agent replies after `T` seconds.

The live loop is the target design. Today the repository evaluates this policy offline, on recorded conversations.

## Preliminary results

**These labels are automatic, and nobody has listened to them yet.** They are inferred from who speaks next in two-channel recordings: if the same person resumes, the turn was not finished; if the other person takes over, it was.

The data is 2,216 decision points from 8 real conversations: 600 "finished" and 1,616 "not finished".

**Smart Turn v3.2 reaches an AUC of 0.586** (95% CI 0.563 to 0.617), where 0.5 is guessing and 1.0 is perfect.

What a caller feels is the trade-off between being interrupted and waiting. This table shows the shortest average wait at each interruption limit:

| Interruptions allowed | Fixed timeout | Smart Turn v3.2 | Time saved |
| --- | --- | --- | --- |
| At most 10% | 3.20 s [1.95, 4.20] | 3.20 s [1.94, 4.20] | 0.00 s [0.00, 0.08] |
| At most 20% | 1.85 s [1.25, 2.45] | 1.82 s [1.24, 2.39] | 0.03 s [0.00, 0.09] |

<sub>Brackets are 95% confidence intervals from 2,000 bootstrap rounds, resampling whole conversations.</sub>

![Average wait against interruption rate for a fixed timeout and Smart Turn v3.2; the two curves almost overlap](reports/baseline_auto.png)

<sub>Horizontal axis: maximum interruption rate (%). Vertical axis: average wait (seconds). Lower is better.</sub>

**Reading it:** on these labels, Smart Turn shows no clear advantage over a plain timeout. Human labels will show how much of that comes from the model and how much from noisy labels.

The full report, with AUC per conversation, is in [`reports/baseline_auto.md`](reports/baseline_auto.md) (in Vietnamese).

## How it is evaluated

- **User-facing metric first.** Models are compared on waiting time at a fixed interruption rate. AUC is secondary.
- **A simple baseline to beat.** Every model is compared with a fixed timeout.
- **Uncertainty by conversation.** Points from one conversation are related, so the bootstrap resamples conversations, not individual points.
- **Pinned inputs.** Model and dataset versions are fixed, and model files are checked by SHA-256.
- **A locked test set (planned).** It will use new speakers, and the model and thresholds will be chosen before it is opened.

## Reproduce the baseline

You need Python 3.13, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [ffmpeg](https://ffmpeg.org/download.html) on your `PATH`. A GPU is not required.

```bash
git clone https://github.com/UchihaNarutoHK1101/After-end-of-turn-detection-for-Vietnamese-voice-agents.git after-a
cd after-a
uv sync
uv run pytest
```

Then run the pipeline:

```bash
# 1. Download the models and conversations (about 230 MB)
uv run python -m after_a.fetch

# 2. Find decision points and label them automatically
uv run python -m after_a.points data/raw/datahive data/manifests/datahive.jsonl

# 3. Run Smart Turn on every point
uv run python -m after_a.predict models/smart-turn-v3.2-gpu.onnx data/manifests/datahive.jsonl runs/baseline/smart_turn.jsonl

# 4. Write the tables and figure to reports/
uv run python -m after_a.baseline data/manifests/datahive.jsonl runs/baseline/smart_turn.jsonl
```

To port the Smart Turn weights to PyTorch and check them against the ONNX model:

```bash
uv run python -m after_a.port_smart_turn models/smart-turn-v3.2-gpu.onnx models/smart_turn_v32.pt
```

## Repository layout

```
src/after_a/
├── fetch.py             download pinned models and data
├── audio.py             decode audio, build the 8 s window and log-mel input
├── vad.py               Silero VAD: audio to speech segments
├── points.py            two-channel speech to decision points and automatic labels
├── manifest.py          read, write and validate the dataset manifest
├── model.py             the PyTorch model
├── port_smart_turn.py   Smart Turn ONNX weights to PyTorch
├── predict.py           run an ONNX model over a manifest
├── policy.py            the reply rule: threshold plus timeout
├── metrics.py           AUC, trade-off curve, bootstrap
└── baseline.py          generate the baseline report
tests/                   unit tests
reports/                 generated tables and figures
label_kit/               instructions and scoring script for human labels
reference/               early research scripts, kept for comparison
PLAN.md                  full project plan (in Vietnamese)
```

Audio, model weights and labelling answer keys are not stored in this repository.

## Roadmap

- [x] Port Smart Turn weights to PyTorch
- [x] Extract decision points from two-channel conversations
- [x] Measure the timeout and Smart Turn baselines on automatic labels
- [ ] Label samples by hand and check annotator agreement
- [ ] Record and lock a test set with new speakers
- [ ] Fine-tune: head only, last two encoder layers, full encoder
- [ ] Compare Whisper Tiny with PhoWhisper Tiny, a Vietnamese encoder
- [ ] Analyse errors by listening to them
- [ ] Run the final test once, then export to ONNX
- [ ] Build a live microphone demo

## Limitations

- **Automatic labels can be wrong.** Who speaks next is only a proxy for whether a turn was finished.
- **Waiting times are optimistic.** Thresholds were chosen on the same data they are reported on.
- **The dataset is small.** It has eight conversations, and speakers recur across them, so it says little about new voices.
- **Hard cases are excluded.** Overlapping speech, very short turns, brief replies such as "ừ" or "dạ", and gaps over 10 seconds are skipped.
- **Waiting time is not full latency.** It leaves out model inference, speech recognition and speech synthesis.

## Credits

- [Smart Turn](https://github.com/pipecat-ai/smart-turn) by Daily: model architecture and weights (BSD-2-Clause)
- [Vietnamese Conversations (Sample)](https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample) by DataHive: real conversations (CC BY 4.0)
- [Silero VAD](https://github.com/snakers4/silero-vad): voice activity detection
- [Whisper](https://huggingface.co/openai/whisper-tiny) by OpenAI: base encoder (Apache-2.0)

Licence details are in [`THIRD_PARTY.md`](THIRD_PARTY.md).
