"""Best-frame selection: degraded frames must rank below good ones."""

import cv2
import numpy as np
import pytest

from pipespacing.frames import FrameConfig, read_video, score_frame, select_frames
from pipespacing.gap import GapConfig
from pipespacing.synth import SynthSpec, render_pipe_pair

GAP = 36.0


def frame(**kw) -> np.ndarray:
    spec = dict(gap_px=GAP, noise_sigma=3, blur_sigma=1.0)
    spec.update(kw)
    return render_pipe_pair(SynthSpec(**spec))[0]


def overexposed(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 2.2 + 30, 0, 255).astype(np.uint8)


def test_good_frame_beats_each_degraded_version():
    good = score_frame(frame())
    assert good.ok, good.reason
    for name, bad in {
        "blurred": frame(blur_sigma=4.0),
        "overexposed": overexposed(frame()),
        "off-centre": frame(gap_offset_px=-140.0),
        "noisy": frame(noise_sigma=14),
    }.items():
        s = score_frame(bad, FrameConfig(gap=GapConfig(gap_darker=True)))
        assert s.score < good.score, f"{name} frame scored {s.score:.3f} >= good {good.score:.3f}"


def test_frame_without_pipes_is_rejected():
    rng = np.random.default_rng(0)
    s = score_frame(np.clip(rng.normal(90, 5, (400, 640)), 0, 255).astype(np.uint8))
    assert not s.ok
    assert s.score == 0.0


def test_select_frames_ranks_and_combines_top_k():
    frames = [
        frame(blur_sigma=4.0, seed=1),
        frame(seed=2),
        overexposed(frame(seed=3)),
        frame(gap_offset_px=60.0, seed=4),
        frame(seed=5),
        frame(seed=6, noise_sigma=12),
    ]
    sel = select_frames(frames, top_k=2, cfg=FrameConfig(gap=GapConfig(gap_darker=True)))
    assert {s.index for s in sel.best} <= {1, 4}
    assert sel.best[0].score >= sel.best[1].score
    assert sel.worst[-1].index in {0, 2, 5}            # worst frame is one of the degraded ones
    assert sel.gap_px == pytest.approx(GAP, abs=1.0)
    assert sel.n_scored == len(frames)


def test_read_video_with_stride(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 400))
    for i in range(12):
        writer.write(cv2.cvtColor(frame(seed=i), cv2.COLOR_GRAY2BGR))
    writer.release()

    got = list(read_video(path, stride=3))
    assert [i for i, _ in got] == [0, 3, 6, 9]
    assert got[0][1].shape == (400, 640, 3)          # RGB
