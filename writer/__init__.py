# writer/: our own diary writer (TODO D4). Qwen3-VL as it comes finds about a third of the labelled kitchen actions;
# a LoRA adapter trained on the TRAINING people's labelled videos teaches it to report what people really do there.
#
#   data.py    which recordings, and what the writer should have written for each 4-s window
#   train.py   LoRA training on a Kaggle GPU (the same prompt, frames and picture size as the diary)
#
# The validation and test people are never used for training. The writer is kept only if it finds clearly more on the
# validation people than the original (evaluation plan, amendment A0.8).
