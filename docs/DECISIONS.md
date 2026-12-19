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

## Document intake

**Synthetic reports only.** No real report is used, and every page says it is a synthetic test
document. The answers are known exactly, so every field can be scored.

**pdfplumber and RapidOCR for the free reader, not PyMuPDF or Tesseract.** PyMuPDF is under the AGPL,
which would put the whole project under that licence. Tesseract needs a separate system install.
pdfplumber (MIT) and RapidOCR (Apache 2.0) install with pip, and RapidOCR's models come inside the
package, so the tests run in CI without downloads.

**One set of field rules for both readers.** Each reader only turns pages into text; the same rules
then find the fields. Otherwise the test would compare two people's rule-writing, not two readers.

**The rules are frozen with the plan.** The lock refuses to run the comparison if any code in
`src/lesionlab/intake/` changed after the plan's tag, so the rules cannot be tuned on the results.

**Harder qualities were added after the first development run.** The local reader read every field
of digital and good scanned reports, so the test could not separate the readers. Poor scans and phone
photos were added on the development set. How, and what had been seen, is written in the plan.

**Sign in to Azure with the CLI login, not a key.** Nothing secret is stored, so nothing can leak
from the repo.

**What the practice set showed, and why it does not count.** On the 60 practice reports the local
reader missed two fields on poor scans: "Basal celi" for "Basal cell", and a full stop read in place
of a comma in a date. Both rules were made more forgiving (match "basal"; accept either mark). Azure
then read the same reports and missed two fields, both digits read wrongly on poor scans ("1.5 mm"
for 1.6, "845655" for 846655). No rule can or should fix a wrong digit, so nothing was changed for
Azure. The practice set therefore favours the local reader, whose misses shaped the rules, and the
only result that counts is the fresh evaluation set read after the rules were frozen.

**Result: the free local reader is kept, and Azure Document Intelligence is cut.** On the evaluation
set Azure was 0.3 points better [-0.5, +1.3] on image-only reports, and the plan asked for at least 5.
Many of the blank fields on both sides could be recovered with looser rules, but the rules stay as
they were frozen: changing them after seeing this set would make its result meaningless.

## Azure Machine Learning

**Cut after one measured run.** The job worked on the first try. The account was refused a GPU, training
on a CPU took five times as long as on Kaggle, and no later part of the project needs a paid GPU.

**Steps done by hand.** Kaggle: open the notebook, choose the GPU, run it, download the results. Azure:
switch on eight services, add a command-line tool, sign in again with a second step, ask for a GPU,
create a workspace and a machine, send the job, download the results, delete everything. Most of the
Azure steps are needed only once, and a script can do nearly all of them.

**The planned Microsoft image was not used.** It is 16 GB and made for GPUs. The CPU job used a small
Python image with the PyTorch version Kaggle had.

## The inner split is now a file

Kaggle's scikit-learn was older than 1.8. Its version was not recorded, but rebuilding the split with 1.5,
1.6 and 1.7 gives the same photos in all five folds, and 1.8 and 1.10 give different ones. A fixed seed is
not enough when a library can change what the seed means. `splits/inner_validation.csv` was made from the
photos the published runs saved. Rebuilding the cross-validation report afterwards gave identical files.

## MySQL store

**What it is for.** One place for lesions, images, predictions, cutoffs and a log of every change, so
later parts (retraining, the assistant) read the same facts. Files would do for a single report. They
would not stop two programs from writing at once or a bad row from getting in.

**The rules live in the database.** A photo must belong to a known lesion, a lesion to one fold, and a
risk must lie between 0 and 1. A load either finishes completely or leaves nothing behind.

**Two accounts.** The owner creates tables. The app account can only read and add rows.

**The audit log cannot be edited.** Changing or deleting an entry is refused, even for the owner. The
owner could still drop the whole table, so this protects against mistakes and not against an attacker
who has the owner's password.

**Cutoffs are stored, not decisions.** Found and missed are worked out in SQL from each risk and its
fold's cutoff, so the count is a real second check of the Python report.

**Limits.** This is one small server on a laptop with about 7,400 lesions. It shows sound design, not
experience with large databases.
