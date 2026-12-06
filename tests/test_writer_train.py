# writer/train.py: our own diary writer learns from exactly what the diary gives Qwen, and only the answer is learned.
import numpy as np
import pytest

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def processor():
    from transformers import AutoProcessor

    from writer.train import MODEL
    try:
        return AutoProcessor.from_pretrained(MODEL)
    except OSError:
        pytest.skip("Qwen3-VL processor files not available")


def _frames(n=8, h=360, w=640):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]


def test_only_the_answer_is_learned(processor):
    from writer.train import encode
    target = "PLACE: kitchen counter\nSTATE: tap = on\nDID: washes | cup | sink"
    ex = encode(processor, _frames(), 4.0, target)
    learned = processor.tokenizer.decode(ex["input_ids"][0, ex["answer"]])
    assert learned == target + "<|im_end|>"


def test_the_writer_sees_exactly_what_the_diary_sends(processor):
    from transformers.video_utils import VideoMetadata

    from evaluation.diary_runner import prompt_text
    from modules.vlm_logger import video_batch
    from writer.train import STYLE, VERSION, encode
    frames = _frames(7)                                              # odd: the last frame is doubled, as in the diary
    ex = encode(processor, frames, 3.5, "PLACE: hall")
    prompt = prompt_text(STYLE, 8, 3.5, [], VERSION)
    chats, videos, meta = video_batch([(frames, 3.5, prompt)])       # what VLMDescriber.video_calls sends
    sent = processor(text=[processor.apply_chat_template(chats[0], tokenize=False, add_generation_prompt=True)],
                     videos=videos, do_sample_frames=False, video_metadata=[VideoMetadata(**meta[0])], return_tensors="pt")
    n = sent["input_ids"].shape[1]
    assert ex["input_ids"][0, :n].tolist() == sent["input_ids"][0].tolist() and int(ex["answer"][0]) == n
    assert np.array_equal(ex["pixel_values_videos"].numpy(), sent["pixel_values_videos"].numpy())


def test_watched_only_recordings_are_never_learned_from():
    from writer.train import split
    items = [{"rec": f"r{i // 5}", "k": i % 5} for i in range(500)]
    train, dev = split(items)
    assert not {x["rec"] for x in train} & {x["rec"] for x in dev} and len(dev) == 10
    assert split(items) == (train, dev)                                # the same with every run
