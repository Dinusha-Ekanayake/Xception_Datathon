# Team to-do before submitting the Datathon package

Not part of the package; do not zip this file.

1. **AI disclosure.** In `datathon_final/docs/ai_tool_disclosure.md`, complete the team section (members, contributions, what you verified, prompts given) and delete its "TO BE COMPLETED" notice.
2. **Data terms.** Ask the organisers whether the AI-assistant use and the GitHub-hosted (private) copy of the data described in the disclosure are acceptable under the data terms. Record the answer in the disclosure.
3. **Organisers' checker.** Obtain the organisers' `check_allocation.py` and run it on `datathon_final/submissions/submission_task2b.csv`. Then update `README.md`, `docs/architecture.md` and `docs/task2b_policy.md` with the result (they currently say the script was not available).
4. **Demo video.** Record a 3 to 5 minute unlisted YouTube video: architecture, preprocessing, label construction, business decisions (2B priorities, road-conditions fallback, release of two reefers), challenges and how they were addressed.
5. **Rebuild the zip.** From `datathon_final`, run `python make_zip.py Xception`, then check that the three submission files are unchanged:
   - `submission_task1.csv` sha256 `111adee1de4b00619997766d793389a872f5e2c37e63349376bc6726070a28cc`
   - `submission_task2a.csv` sha256 `6b718437a3db1978c3c9b0d017c63488d760263a59f5ed4f6fb11dd9ba2c5b52`
   - `submission_task2b.csv` sha256 `498fd0d623a43bcc449104897a10cdec1c269ba1d416e2972ddefb0bdee8745b`
6. **Upload** `Xception_Datathon.zip` through the submission form before **2026-10-09 23:59 Sri Lanka time**.
