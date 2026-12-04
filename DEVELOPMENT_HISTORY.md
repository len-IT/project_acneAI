# Development History

## Reconstruction notice

This repository is a **snapshot-based reconstruction**, not the original Git history. The 42 source-code files were copied byte-for-byte from the three ZIP snapshots. The original `acne-ai` repository was not modified. No source code, README, dependencies, model weights, dataset, metrics or pipeline configuration was edited.

The commit graph is grouped by module/function and ordered by technical dependencies. It records actual file additions and snapshot-to-snapshot changes; it does not claim to reproduce the author's original commit sequence within each snapshot. The final graph contains 60 non-merge commits and 11 non-empty merge commits. No empty commits were created.

## Evidence, estimated development time, and Git dates

The project schedule below is an estimate supplied by the project owner. Snapshot timestamps establish when a source state was captured, not who authored a change or its exact authoring date. ZIP entry mtimes may have been preserved during copy/packaging, so they are not original author-date evidence. For this transparent reconstruction, both Author Date and Committer Date for each commit use the same owner-schedule date estimate, assigned from the project timeline, commit subject, preserved dependency graph, and snapshot availability. Neither field is a verified original timestamp. The actual wall-clock time of this metadata reconstruction is recorded in the metadata reconstruction record below.

| Snapshot | ZIP filename time, UTC+07 | ZIP filesystem mtime, UTC+07 | Code entry mtime range, UTC+07 | Supported conclusion |
|---|---|---|---|---|
| `acne-ai-20261028T082640Z-1-001.zip` | 2026-10-28 15:26:40 | 2026-10-28 15:31:08 | 2026-10-26 04:01:52–2026-10-27 07:03:38 | First available state: 30 code files; no earlier snapshot shows when each first appeared. |
| `acne-ai-20261106T151748Z-1-001.zip` | 2026-11-06 22:17:48 | 2026-11-06 22:21:18 | 2026-10-26 04:01:52–2026-11-05 20:55:18 | Assistant, screening, Syed6 preparation/evaluation state. `.env` was not opened or copied. |
| `acne-ai-20261113T053619Z-1-001.zip` | 2026-11-13 12:36:19 | 2026-11-13 12:39:05 | 2026-10-26 04:01:52–2026-11-12 07:42:06 | Realtime camera and analysis-history state. `.env` was not opened or copied. |

Specific ZIP-entry mtimes include `src/prepare_syed6.py` on 31/10, `src/eval_thresholds.py` on 01/11, `src/assistant.py` on 02/11, and camera/history source on 11–12/11. These are file-state metadata, not proof of author dates. The old repository's latest observed commit is dated 04/12/2026 11:20:36 +07; it does not date individual source changes. Local YOLO26m run metadata/results support a run during 23–29/11; no YOLO11m comparison was found.

### Owner-estimated timeline (UTC+07)

| Estimated period | Planned work | Evidence qualification |
|---|---|---|
| 14/09–20/09 | Project initialization | No matching snapshot/backup confirms the specific work in this interval. |
| 21/09–08/10 | Data collection and preprocessing | Preparation code exists by 28/10; no earlier source snapshot confirms the estimate. |
| 09/10–22/10 | YOLO11s, multi-pass, WBF | Detector code exists by 28/10; code-entry mtimes are 26–27/10. |
| 23/10–01/11 | ConvNeXt, DINOv2, ensemble | Training/evaluation source and metrics exist by 28/10; model-training dates are not established. |
| 02/11–06/11 | Severity, Logistic Regression | Related source is already present by 28/10; first-development date is unknown. |
| 07/11–10/11 | XGBoost, knowledge base | XGBoost and treatment knowledge-base source are present by 28/10. |
| 11/11–15/11 | Pipeline, FastAPI, frontend | Core code is present by 28/10; subsequent integrations appear in later snapshots. |
| 16/11–18/11 | AI assistant | Assistant file appears in 06/11 snapshot, with an entry mtime of 02/11. |
| 19/11–20/11 | Realtime camera | Camera source appears in 13/11 snapshot; relevant entry mtimes are 11–12/11. |
| 20/11–23/11 | SQLite history | History source appears in 13/11 snapshot; its entry mtime is 12/11. |
| 24/11–29/11 | YOLO11m/YOLO26m experiments | Local YOLO26m artifacts support a run in this period; YOLO11m evidence was not found. |
| 30/11–03/12 | Testing and optimization | E2E source exists, but snapshots do not isolate work in this period. |
| 04/12–05/12 | Finalization | An old-repository commit exists on 04/12; it does not establish when each source change was made. |

Snapshot evidence predates some estimated windows for severity/treatment, web, assistant, camera and history. The estimates are retained as estimates and are not substituted for source evidence.

### Reconstructed Author Date policy

Every Author Date and Committer Date in the rewritten graph is an **estimated calendar date**, not a recovered original timestamp. Each commit uses the same estimate in both fields, from the owner-provided schedule, technical subject, and preserved parent graph. Git's required time-of-day field is encoded as 12:00:00 UTC+07; noon is only a placeholder, not evidence. The actual metadata reconstruction wall-clock time is recorded below.

The snapshots conflict with parts of the retrospective schedule: API/web, severity and treatment code is already present in the 28/10 snapshot; assistant code is present in the 06/11 snapshot; camera/history code is present in the 13/11 snapshot. Those capture dates prove the source existed no later than each capture, while the requested schedule places some corresponding work later. Therefore those requested windows cannot all be interpreted as factual first-development dates. They remain owner estimates. The preserved DAG also puts API/web integration after camera/history, so dependent API/web commits are dated no earlier than 23/11 even though the requested base web window is 11/11?15/11. This is a visible schedule/topology adjustment, not snapshot-derived provenance.

| Commit area | Requested estimate window | Reconstructed Author Date and Committer Date treatment |
|---|---|---|
| Initialization | 14/09?20/09 | Initialization commit dated 14/09 |
| Data preparation | 21/09?08/10 | Commits distributed across the requested window |
| Detection and detector workflow | 09/10?22/10 | Commits distributed across the requested window |
| ConvNeXt, DINOv2, ensemble | 23/10?01/11 | Commits distributed across the requested window |
| Severity model | 02/11?06/11 | Commits distributed across the requested window; early snapshot presence is disclosed above |
| Treatment models and knowledge base | 07/11?10/11 | Commits distributed across the requested window; early snapshot presence is disclosed above |
| Assistant service | 16/11?18/11 | Service commit in this window; later UI/API integration follows its preserved parents |
| Camera | 19/11?20/11 | Camera branch commits in this window; later web integration follows its preserved parents |
| SQLite history | 20/11?23/11 | Commits distributed across the requested window |
| API/web and camera/history integration | 11/11?15/11 requested | Preserved parent order requires these integration commits on/after 23/11 |
| YOLO evaluation experiments | 24/11?29/11 | Experiment commits distributed across the requested window; this does not establish an unsupported YOLO11m comparison |
| Playwright/E2E work | 30/11?03/12 | Commits distributed across the requested window |
| Documentation and release | 04/12?05/12 | Existing documentation commit dated 04/12; release merge dated 05/12 |

Snapshot file mtimes and archive names remain availability evidence only. They do not validate the estimated Author Dates above. The old repository's commit timestamp is likewise not used to date individual reconstructed commits.

## Commit reconstruction

The 60 non-merge commits comprise:

- 1 initialization commit for the reviewed `.gitignore` and byte-identical original README.
- 28 module-level commits adding the 42 safe baseline files from 28/10.
- 15 commits for safe file additions/changes visible between 28/10 and 06/11.
- 15 commits for safe file additions/changes visible between 06/11 and 13/11.
- 1 documentation commit for this history.

Each file-level commit has a non-empty diff. The 28/10 baseline files are grouped by preprocessing, detection, classification, severity/treatment, experiments, web application and tests. Snapshot 06/11 changes cover Syed6, one-stage/threshold evaluation, assistant/screening and E2E source. Snapshot 13/11 changes cover camera/history modules, web integration and E2E source. Git log contains the actual hashes, messages, branches, Author Dates and Committer Dates.

## Branches and merges

The 12 branches are:

- `main`, `develop`
- `feature/data-preprocessing`, `feature/acne-detection`, `feature/acne-classification`, `feature/severity-treatment`
- `feature/web-application`, `feature/ai-assistant`, `feature/realtime-camera`, `feature/analysis-history`
- `experiment/yolo-comparison`, `test/e2e-playwright`

Ten function branches with actual content were merged into `develop`; `develop` was then merged into `main`. This produces 11 non-empty merge commits. The experiment branch preserves actual detector-ensemble, one-stage/two-stage and confidence-threshold evaluation code/metrics; it does not claim a YOLO11m-versus-YOLO26m result. The annotated `v1.0.0` tag points to the final `main` merge. GitHub refs matched staging before this local metadata rewrite; the rewritten tag has not been pushed.

## Publication exclusions and test limitation

The published history contains no `.env`, API key/token, database, raw dataset, user history, model weights, or personal/unknown-provenance image. A heuristic secret scan of all published commit contents found no common key/token patterns; `.env` payloads were not read.

Excluded from every published commit:

- `.env` files in the November ZIPs.
- Dataset/raw facial images and generated labels such as `models/noisy_labels.json`.
- Model binaries (`.pt`, `.joblib` and related formats); eight binaries in the ZIPs total about 1.30 GB.
- SQLite databases/user history and `tests/fixtures/sample_face.jpg`, `sample_lowres.jpg`, `sample_mild.jpg`, `camera_gia_lap.mjpeg` because fixture provenance was not established.
- `models/detector_test_metrics.json`, which contains absolute Windows paths.
- `HUONG_DAN_CAI_DAT_VA_CHAY.txt`, which contains absolute local paths; it was omitted, not rewritten.

Playwright source files are preserved unchanged, but tests reference the excluded local media fixtures. They need approved non-personal fixtures before they can run. No test suite was run during this Git-only operation.

`.gitignore` excludes credentials, generated data, model weights, databases and local media while allowing the reviewed README and this history file. Metrics/config files selected for publication match the corresponding snapshot and original source byte-for-byte.

## Metadata reconstruction record

- Actual reconstruction time: 2026-12-05T18:15:37+07:00 (UTC+07:00), captured from the execution clock before rewriting commit objects.
- Both Author Date and Committer Date are estimated schedule dates; neither is presented as a verified historical timestamp. Their time-of-day is the documented noon placeholder.
- The existing 71-commit graph was rewritten without adding or removing commits. The existing documentation commit carries this update; no extra commit was created.
- The 12 local branch refs and annotated v1.0.0 tag were updated in staging only. GitHub was not updated.
- The pre-rewrite published history bundle was verified before use: project_acneAI-published-history-before-date-rewrite-20261205.bundle (SHA-256 1506ccca6d45aae751b0fe624f9c02a4c2802ef9ff3614e689b6a0c5cc66eb84).

## Integrity and push state

The 42-file source-code manifest SHA-256 is `cde32742e541fe6144979b60486662a38c3362b22e37b9d61f81f4e9926a22fa`, identical to the original source. The original README SHA-256 is `ce68e8c9537430b9252ac64e8158f91b16384d43a0dc9dfe88693237e6a9a7d6` and is identical in the publication tree.

The local metadata rewrite has not been pushed. refs/remotes/origin continue to represent the previously published GitHub history. The previous 18-commit staging repository is retained separately as a rollback copy; the original `acne-ai` repository remains unchanged.