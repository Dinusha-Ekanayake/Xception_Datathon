# Team actions before submitting the Datathon package

This file is not part of the submission. The submission package is `datathon_final_v2/`; the built zip is `Xception_Datathon_v2.zip`.

Deadline: **Friday 9 October 2026, 23:59 Sri Lanka time.**

## 1. Complete the AI tool disclosure (highest priority)

File: `datathon_final_v2/docs/ai_tool_disclosure.md`, section 1.

- Fill in, truthfully: what the team decided and directed, each member's contribution, what each member verified by hand, what was done without AI assistance, a summary of the prompts given, and any other AI tools used.
- Delete the "incomplete" notice.
- Three independent reviews flagged this as the largest risk in the package: as it stands the document attributes the work to the AI assistant and records no human decision, which can be read against the rule on fully automated modelling tools.
- Every member should be able to explain the label construction, the route simulator and the Task 2B trade-off; the semi-final is a live question session.

## 2. Email the organisers (tech-triathlon@rootcode.io)

- Ask whether the AI assistance described in the disclosure, and the data handling it states (data read by a cloud-hosted assistant; data stored in a private GitHub repository), are acceptable under the data terms. Record the answer in the disclosure.
- Ask for `check_allocation.py`, which the Challenge Booklet mentions and which was not in the supplied data.

## 3. If the organisers' checker is obtained

Run it on `datathon_final_v2/submissions/submission_task2b.csv`, then update the sentences that say it was not included in the supplied data (`README.md`, `docs/architecture.md`, `docs/ai_tool_disclosure.md`).

## 4. Record the demo video

Three to five minutes, unlisted on YouTube. Cover: architecture, preprocessing, label construction, business decisions, challenges and how they were addressed. A draft with slides and a narration script is in `demo_video/`; its figures predate the final package, so check them against `datathon_final_v2/README.md` before recording.

## 5. Rebuild the zip after any edit

```bash
cd datathon_final_v2
python make_zip.py Xception
```

This writes `Xception_Datathon.zip` in the parent folder (it overwrites the older zip of that name). **The file uploaded must be named `Xception_Datathon.zip`.** If the documents changed, regenerate their PDF copies first or delete the stale PDFs.

After rebuilding, confirm the three submission files are unchanged:

| File | sha256 |
|---|---|
| `submission_task1.csv` | `111adee1de4b00619997766d793389a872f5e2c37e63349376bc6726070a28cc` |
| `submission_task2a.csv` | `6b718437a3db1978c3c9b0d017c63488d760263a59f5ed4f6fb11dd9ba2c5b52` |
| `submission_task2b.csv` | `498fd0d623a43bcc449104897a10cdec1c269ba1d416e2972ddefb0bdee8745b` |

## 6. Upload

Submit `Xception_Datathon.zip` and the video link through the form: https://forms.gle/CcPPmttWdQgHvUdi6

## Open decision

The raw competition data is tracked in the Git repository. The competition terms forbid uploading the datasets to external websites. Decide whether to remove `data/` from the repository and its history, taking the organisers' answer to item 2 into account.
