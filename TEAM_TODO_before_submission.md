# Team actions before submitting the Datathon package

This file is not part of the submission. The submission package is `datathon_final_v3/`; the built zip is `Xception_Datathon_v3.zip`.

Deadline: **Friday 9 October 2026, 23:59 Sri Lanka time.**

## 1. Confirm the AI tool disclosure (highest priority)

File: `datathon_final_v3/docs/ai_tool_disclosure.md` (rewritten on 2026-10-08 around the booklet's three questions; no placeholders remain).

Each member must read it and confirm that every statement about them is true. Check in particular:

- Section 3: the spelling of the three names and each member's contribution.
- Section 1: it says the demo video narration is recorded by the team. This is true only if a member records it; do not submit the computer-voiced draft.
- Section 4: it says ChatGPT was used once, for a review of the notebook, and that no other AI tool was used. Correct it if any member used another tool.
- Section 5: the data-handling statement (cloud-hosted assistant; private GitHub repository).

If anything is changed, regenerate the PDF copy or delete `ai_tool_disclosure.pdf`. Every member should be able to explain the label construction, the route simulator and the Task 2B trade-off; the semi-final is a live question session.

## 2. Email the organisers (tech-triathlon@rootcode.io)

- Ask whether the AI assistance described in the disclosure, and the data handling it states, are acceptable under the data terms.

## 3. Organisers' checker: done

`check_allocation.py` (organisers' dataset folder; a copy is at the repository root) was run on `datathon_final_v3/submissions/submission_task2b.csv` on the Windows build machine on 2026-10-08 (final plan), and on the earlier Linux build of the same plan: `FEASIBILITY: PASSED - every rule satisfied.` To repeat: `python check_allocation.py datathon_final_v3/submissions/submission_task2b.csv` from the repository root.

## 4. Record the demo video

Three to five minutes, unlisted on YouTube. Cover: architecture, preprocessing, label construction, business decisions, challenges and how they were addressed. A draft with slides and a narration script is in `demo_video/`, with the figures of `datathon_final_v3`. The draft uses a computer voice; record the narration in a member's voice.

## 5. Rebuild the zip after any edit

```bash
cd datathon_final_v3
python make_zip.py Xception
```

This writes `Xception_Datathon.zip` in the parent folder (it overwrites the older zip of that name). **The file uploaded must be named `Xception_Datathon.zip`.** If the documents changed, regenerate their PDF copies first or delete the stale PDFs.

After rebuilding, confirm the three submission files are unchanged (the files are stored byte for byte as the Windows build wrote them; `.gitattributes` stops Git from converting their line endings, so the values are the same on every system):

| File | sha256 |
|---|---|
| `submission_task1.csv` | `111adee1de4b00619997766d793389a872f5e2c37e63349376bc6726070a28cc` |
| `submission_task2a.csv` | `76c3f46edf1c8d44b86346d181b4280384bb3aa07730f9f713f307fb7dafe7e0` |
| `submission_task2b.csv` | `d11a73da5e4e42dc7180a3150489071c3630e80a752dcfb00ed8ab4d7f0982de` |

## 6. Upload

Submit `Xception_Datathon.zip` and the video link through the form: https://forms.gle/CcPPmttWdQgHvUdi6

## Open decision

The raw competition data is tracked in the Git repository. The competition terms forbid uploading the datasets to external websites. Decide whether to remove `data/` from the repository and its history, taking the organisers' answer to item 2 into account.
