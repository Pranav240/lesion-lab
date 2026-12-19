# Document intake comparison plan, version 2

Status: APPROVED (version 1 by Pranav on 18 December 2026, version 2 on 19 December 2026)

Written before Azure has read any document, and before the evaluation set has been made. Once
approved, and once the field rules are frozen (section 7), it is tagged `intake-plan-v1`. From then
on `lesionlab intake-compare` refuses to run if this plan or any code in `src/lesionlab/intake/` has
changed since the tag, and every run is recorded in `results/intake/ledger.jsonl`.

This is a **comparison test**. Azure becomes part of the project only if it earns it below, and
even then it counts only as a comparison test, never as production experience.

## 1. Question

Can a free reader that runs on a laptop take the fields out of dermatopathology reports as well as
Azure AI Document Intelligence? If it can, the project uses the free reader and does not claim Azure.

## 2. Documents

**Every document is made up by `lesionlab.intake.synth`.** There is no real patient data. Patients
appear only as `SYN-` codes, never as names, and every page says "SYNTHETIC TEST DOCUMENT".

Each report holds seven fields:

| Field | Example | Scored as |
|---|---|---|
| Report ID | DP-2026-004213 | exact text |
| Patient code | SYN-48213 | exact text |
| Specimen date | 14 Mar 2026, 14/03/2026, 2026-03-14 or March 14, 2026 | the date |
| Body site | upper extremity | one of 14 sites used by HAM10000 |
| Diagnosis | "Compound melanocytic naevus" | one of the 7 HAM10000 classes |
| Breslow thickness | 1.2 mm, or "Not applicable" | number to 0.1 mm, or empty |
| Margins | "Clear, closest margin 2.5 mm" or "Involved at the deep margin" | clear or involved |

**Three layouts**, because real reports differ: label-and-value **form**, **table**, and **free text**.

**Four qualities:**

| Quality | What it stands for | How it is made |
|---|---|---|
| Digital | A PDF exported by a lab system | Has a text layer |
| Scanned | A good office scan | Printed at 150 dpi, turned up to 2°, light noise, JPEG |
| Poor scan | An old photocopier or fax | 100 dpi, turned up to 3°, faded toner, heavy noise, specks, strong JPEG |
| Photo | A phone photo of the paper report, as patients send it | Page on a dark table, shot at a slant, uneven light with a shadow, warm tint, 1600 pixels long, JPEG |

Only digital reports have a text layer; the other three must be read from the pixels. A third of
the reports run to two pages, with the diagnosis on page 2. Azure's free tier reads only the first
two pages of a request, so no report is longer.

**How the qualities were chosen (disclosed because it happened after seeing some results).** The
first development set had only digital and scanned reports, and the local reader got every field
right. A test where both readers are perfect cannot tell them apart, so harder qualities were added,
still on the development set only. The poor scan was first made so bad that a person could barely
read some lines. It was then softened to "a person still reads every line easily", which is the rule
for every quality here. That softening was done while seeing the local reader's development results.
The photo quality was added afterwards and set by what a real phone photo looks like.

**Two separate sets, made from different random seeds** (`SETS` in `synth.py`, inside the frozen folder):

| Set | Reports | Pages, about | Used for |
|---|---|---|---|
| Development | 60 (3 layouts × 4 qualities × 5) | 80 | Writing and fixing the field rules. Looked at freely, by both readers |
| Evaluation | 120 (3 layouts × 4 qualities × 10) | 160 | Made and read once, after the tag |

## 3. Readers

| Reader | Digital PDFs | Image-only PDFs | Cost |
|---|---|---|---|
| **Local** | pdfplumber reads the text layer | RapidOCR on the laptop's CPU | ₹0 |
| **Azure** | Document Intelligence `prebuilt-layout` | the same | Free tier F0, 500 pages a month: ₹0 |

`prebuilt-layout` is used rather than the cheaper `prebuilt-read` because it keeps table cells in
order, which gives Azure its best chance on the table layout.

Both readers only turn a page into text. **The same field rules** (`fields.py`) then take the seven
fields out of that text, so the comparison is about reading, not about two different sets of rules.

## 4. Measures

**Primary:** the share of fields read correctly on **image-only** reports (scanned, poor scan and
photo together: 90 reports, 630 fields). Digital reports have a text layer, so they cannot separate
the readers.

**Secondary:**
- The same share for each quality, each layout and each field, and on digital reports
- Reports with all seven fields right
- Seconds per page. Azure's time includes the network and waiting in its queue, so it is reported
  as is, not tested
- Cost per 1,000 pages at paid prices, from Azure's public price list on the day of the run
- Every wrong field is saved in `results/intake/fields.csv`, with the reader's text in `texts.jsonl`

## 5. Decision rule

The gap is Azure minus local, in percentage points of fields right on image-only reports. Its 95%
interval comes from 5,000 resamples of reports, within each layout and quality.

- **Azure earns its place** only if the gap is **at least +5 points and its interval is above
  zero**. Then the project uses Azure for image-only documents, and the README may say "Azure
  Document Intelligence read image-only reports better than a free local reader, by X points
  [interval]".
- Otherwise the local reader is used. The README then says the comparison was run and the free
  reader was enough, and Azure is not listed as a tool used in the project.
- If the local reader is clearly better, the README says so.

## 6. Limits

- Synthetic documents are cleaner and more alike than real ones, and have no handwriting. A result
  here says little about real lab reports.
- 90 image-only reports is a small sample: the interval will be several points wide.
- The field rules are hand-written. A reader that is good at layout but slips on single characters
  is judged harshly, so every miss is listed one by one.

## 7. Order of work

1. Development set, local reader only (free, done before this plan is approved).
2. With your yes: create the Azure resource (section 8), and Azure reads the development set once.
   The readings are cached, so re-running costs no more pages.
3. Fix the field rules on both readers' development misses. Rules must stay general: no rule may
   name a single report.
4. Freeze: commit, tag `intake-plan-v1`, push the tag.
5. `lesionlab intake-compare --azure <endpoint>` makes the evaluation set and reads it once with
   both readers. Results go to `results/intake/` and are committed as they are.

## 8. Azure setup and clean-up

- One resource group holding one Document Intelligence resource on the free **F0** tier. Nothing
  else is created. Expected cost: ₹0.
- Sign-in: your Azure CLI login, so no key is stored. This needs the "Cognitive Services User" role
  on that one resource for your account. If that does not work, you can put the resource's key in
  `AZURE_DOCUMENT_INTELLIGENCE_KEY` in your own terminal. It is never written to the repo.
- Page budget: about 80 development pages plus 160 evaluation pages, under the 500 free pages a month.
- Afterwards the resource group is deleted, with your yes, and the deletion is checked.

## 9. Changes after approval

Any change gets a date, a reason, a statement of which results had been seen, and a new tag; the old
tags stay.

**Amendment 1, 19 December 2026 (tag `intake-plan-v2`).**
- **What happened:** the first evaluation run lost its connection to Azure. The local reader had
  read all 120 reports and Azure 61 of them (86 pages). Readings were only held in memory, so all
  of them were lost.
- **What had been seen:** no score, no field and no text. The log held only page counts, seconds per
  report and the error. The answer file was opened by a script only to count pages.
- **What changes:** each evaluation reading is now saved as it arrives, as development readings
  already were, so a run that stops can carry on. A run that carries on still needs a written reason
  and a ledger entry.
- **What does not change:** the evaluation reports and their seed, both readers, the field rules, the
  scoring and the decision rule.
- **Effect on the test:** Azure reads those 61 reports a second time. Free pages used this month come
  to about 335 of 500.
