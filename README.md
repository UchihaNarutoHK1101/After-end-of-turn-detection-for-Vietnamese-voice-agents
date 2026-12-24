# AfterẠ

End-of-turn detection for Vietnamese voice agents.

When a caller goes quiet, are they done talking or just thinking?
Reply too early and the bot interrupts. Wait too long and it feels slow.
AfterẠ is a small audio model that makes that call for Vietnamese.

## Why

[Smart Turn](https://github.com/pipecat-ai/smart-turn), an open-source turn
detector, supports Vietnamese, but its Vietnamese training and test data are
fully synthetic. This project measures it on real Vietnamese conversations,
then fine-tunes it.

## Status

Work in progress.

- [x] Port Smart Turn weights to PyTorch
- [x] Extract decision points from real two-channel conversations
- [x] Baselines: fixed timeout and Smart Turn (automatic labels)
- [ ] Human labels
- [ ] Fine-tuning
- [ ] Live demo

## Setup

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```
uv sync
uv run pytest
```

See [PLAN.md](PLAN.md) for the full plan (in Vietnamese) and
[THIRD_PARTY.md](THIRD_PARTY.md) for data and model credits.
