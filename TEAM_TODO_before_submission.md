# Team actions before submitting the Datathon package

This file is not part of the submission. The submission package is `datathon_final_v3/`; the built zip is `Xception_Datathon_v3.zip`.

Deadline: **Friday 9 October 2026, 23:59 Sri Lanka time.**

## 1. Complete the AI tool disclosure (highest priority)

File: `datathon_final_v3/docs/ai_tool_disclosure.md`, section 1.

- Fill in, truthfully: what the team decided and directed, each member's contribution, what each member verified by hand, what was done without AI assistance, a summary of the prompts given, and any other AI tools used.
- Delete the "incomplete" notice.
- Three independent reviews flagged this as the largest risk in the package: as it stands the document attributes the work to the AI assistant and records no human decision, which can be read against the rule on fully automated modelling tools.
- Every member should be able to explain the label construction, the route simulator and the Task 2B trade-off; the semi-final is a live question session.

## 2. Email the organisers (tech-triathlon@rootcode.io)

- Ask whether the AI assistance described in the disclosure, and the data handling it states (data read by a cloud-hosted assistant; data stored in a private GitHub repository), are acceptable under the data terms. Record the answer in the disclosure.

## 3. Organisers' checker: done

`check_allocation.py` (organisers' dataset folder; a copy is at the repository root) was run on `datathon_final_v3/submissions/submission_task2b.csv` on the Linux build machine and again on the Windows development machine on 2026-10-08: `FEASIBILITY: PASSED - every rule satisfied.` To repeat: `python check_allocation.py datathon_final_v3/submissions/submission_task2b.csv` from the repository root. Record in section 1 of the disclosure which team member ran it.

## 4. Record the demo video

Three to five minutes, unlisted on YouTube. Cover: architecture, preprocessing, label construction, business decisions, challenges and how they were addressed. A draft with slides and a narration script is in `demo_video/`; its figures predate the final package, so check them against `datathon_final_v3/README.md` before recording.

## 5. Rebuild the zip after any edit

```bash
cd datathon_final_v3
python make_zip.py Xception
```

This writes `Xception_Datathon.zip` in the parent folder (it overwrites the older zip of that name). **The file uploaded must be named `Xception_Datathon.zip`.** If the documents changed, regenerate their PDF copies first or delete the stale PDFs.

After rebuilding, confirm the three submission files are unchanged (the files use LF line endings on every machine; `.gitattributes` stops Git from converting them):

| File | sha256 |
|---|---|
| `submission_task1.csv` | `8b5278ecbbd7f23b89f23f0512f93980ac81f053e80051a3e8a2761ccee20d1d` |
| `submission_task2a.csv` | `907972681a17df45886d37f5963f2ab8fb453a4288fcc2ed5989e5e2f97c9f60` |
| `submission_task2b.csv` | `d94fb4215753fc3788ef080c412db07a6b5259a1206e02718517a4a59788e0c3` |

## 6. Upload

Submit `Xception_Datathon.zip` and the video link through the form: https://forms.gle/CcPPmttWdQgHvUdi6

## Open decision

The raw competition data is tracked in the Git repository. The competition terms forbid uploading the datasets to external websites. Decide whether to remove `data/` from the repository and its history, taking the organisers' answer to item 2 into account.
