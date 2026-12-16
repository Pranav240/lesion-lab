# Decisions, and why

Short answers to "why did you do it that way?". Newest at the bottom.

**Split by lesion, not by image.** 1,956 of the 7,470 lesion IDs have more than one photo. With
a random image split, photos of the same mole end up on both sides and the score measures memory.
`tests/test_splits.py` checks that an image-level split is rejected.

**Score by lesion, not by image.** A doctor decides about a lesion. Without averaging, a lesion with
six photos would count six times.

**Melanoma recall at a fixed false-alarm rate, not accuracy.** 72% of lesions are nevi, so a model
that always says "nevus" looks 72% accurate and finds no cancer. Recall alone can be gamed the other
way, by flagging everything. Fixing the false-alarm rate closes both holes.

**PyTorch instead of the original Keras.** TensorFlow no longer supports GPUs natively on Windows.
The old network was ported layer by layer, with Keras's initialisation and batch-norm settings, and a
test checks that its parameter count equals the original's.

**ResNet-18 and not something larger.** It can be trained from scratch on 10,000 images, which the
comparison needs, and it runs on a laptop CPU, which the later pipeline needs. A larger network would
probably score higher. That is a separate question from the one being asked.

**Tune the learning rate inside every fold.** Tuning once and reusing the value would let lesions from
the test folds influence the choice. It costs more training runs and removes that leak.

**Square-root class weights.** Full inverse frequency would weight a dermatofibroma 58 times a nevus.
The square root makes it about 8 times.

**Undo the class weights before reading a probability.** Weighted training inflates the risk of rare
classes. Subtracting log(weight) from the logits reverses that, and `tests/test_metrics.py` checks it
recovers known probabilities.

**No free-angle rotation.** It leaves black corners that never appear at test time. Flips and quarter
turns give eight clean views.

**Check the lesion IDs instead of trusting them.** The test set uses its own IDs (`HAMTEST_...`), so
matching IDs cannot show that the two sets share no lesion. The photos were compared as well, which
also turned up moles with two IDs inside the training data.

**Skin details (SIFT) instead of a neural network for that check.** Similarity from an ImageNet
network was tried first and did not work: for photos with a known twin, the twin was the closest
match only 34% of the time, because it reacts to lighting and colour more than to the mole. Matching
small details and checking that they line up finds 91% of known twins.
