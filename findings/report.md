# Findings: incremental ingest of LIBERO-Plus (arXiv 2510.13626)

**Team:** team-vpg · **Before:** Submission 1, lake snapshot `263` · **After:** Submission 2, lake snapshot `271`
**How:** one `kdb ingest kdb/papers/2510.13626.pdf --no-contest`, then `python -m kdbagent.contest` (one model
call that compares the paper's new statements with earlier statements about the same models and writes
`contested` rows). `okf-validate` and `okf-ground` were clean after each step. Full list: `findings/okf-diff.txt`
(`okf-diff --snapshots 263 271`: 0 errors, 116 changes).

## 1. What changed and why

| Table | Added | Changed | Why |
|---|---|---|---|
| `kdb.media` | 2 | – | The paper's PDF and its annotated copy (`RegisterMedia`, the copy with `annotates` = the paper's sha256). |
| `papers` | 1 | – | `papers/2510-13626`. |
| `results` | 83 | – | Every number the paper reports, each with its conditions as terms: success rates of OpenVLA, OpenVLA-OFT (and its `-m` and `-w` variants), π0, π0-FAST, NORA, UniVLA, WorldVLA, RIPT-VLA and the paper's own model on the LIBERO suites (Spatial, Object, Goal, Long), on LIBERO-Plus overall, and per perturbation dimension. |
| `models` | 4 | 7 | **Added:** WorldVLA, RIPT-VLA, OpenVLA-OFT-w and the paper's own fine-tuned model (row `models/ours`, see §4). **Changed:** OpenVLA, OpenVLA-OFT, π0, π0-FAST and NORA gained evidence entries from 2510.13626. DROID policy and MCIL changed by mistake: ingest linked UniVLA's and OpenVLA-OFT_m's results to them (§4). |
| `datasets` | 3 | 2 | **Added:** LIBERO-Plus, and two training sets the paper describes (`extensive-training-dataset`, `generalized-training-dataset`). **Changed:** LIBERO and Open X-Embodiment gained evidence from the paper. |
| `trained_on` | 6 | 1 | **Added:** NORA ← Open X-Embodiment (pretraining); OpenVLA-OFT ← generalized training set (fine-tuning); OpenVLA-OFT-m, OpenVLA-OFT-w and WorldVLA ← LIBERO (fine-tuning); the paper's model ← extensive training set (fine-tuning). **Changed:** OpenVLA ← Open X-Embodiment gained a second source. |
| `contested` | 7 | – | §2. |

No row from the 30 earlier papers was deleted, and no earlier result changed value. The changed rows only
gained evidence entries (the earlier entries stay, so earlier claims remain citable). kDB pages: the only file
added is the annotated copy `kdb/annotated/2510.13626.pdf` (`git diff --stat submission-1 -- kdb`). The paper's
PDF was already in the library at Submission 1, and no ontology page changed: every term the new rows needed
already existed.

## 2. Claims the new paper contradicts or supersedes

Each row keeps the earlier claim and points at the new evidence (`claim` → `disputed_by`); its evidence holds
copies of both, so both places are checked by `okf-ground`.

| # | Row | Earlier claim (source) | Disputed by (2510.13626) |
|---|---|---|---|
| 1 | `contested/openvla-5a3e95` | OpenVLA-OFT "surpasses OpenVLA … and even demonstrates effective language following without FiLM" (2502.19645, p. 24) → `models/openvla#evidence/7` | Without any valid language input, OpenVLA-OFT's object-suite performance stays largely unchanged; only the long suite degrades (p. 5) → `models/openvla-oft#evidence/16` |
| 2 | `contested/openvla-34676c` | OpenVLA "obtains strong performance for cross-embodiment robot control out-of-the-box" (2406.09246, p. 11) → `models/openvla#evidence/11` | Models that use only third-person views (OpenVLA, NORA, WorldVLA) drop sharply under light perturbations, often by more than 60 points (p. 4); OpenVLA's LIBERO-Plus and per-dimension results, NORA's per-dimension result |
| 3 | `contested/openvla-e6532c` | OpenVLA "achieves strongest performance in the majority of the tasks" among generalist policies (2406.09246, p. 26) → `models/openvla#evidence/13` | LIBERO-Plus results: OpenVLA 15.6, OpenVLA-OFT 69.6 (p. 9), and per-dimension results of OpenVLA and NORA |
| 4 | `contested/openvla-9f6ecf` | RT-2 and OpenVLA "have demonstrated impressive performance in multi-task learning and generalization" (2409.12514, p. 1) → `models/openvla#evidence/18` | OpenVLA success under perturbation (p. 3): camera viewpoint 1.1, light conditions 4.4, robot initial state 4.1, sensor noise 19.3, language instruction 26.8, object layout 31.6 |
| 5 | `contested/openvla-oft-9c1392` | OpenVLA-OFT "achieves state-of-the-art 97.1% average success rate" on LIBERO (2502.19645, p. 6) → `models/openvla-oft#evidence/0` | OpenVLA-OFT success under perturbation (p. 3): camera viewpoint 59.7, robot initial state 37.2; 69.6 on LIBERO-Plus overall (p. 9) |
| 6 | `contested/openvla-oft-30c8c7` | SimpleVLA-RL calls OpenVLA-OFT "a state-of-the-art auto-regressive VLA model that achieves high performance" (2509.09674, p. 10) → `models/openvla-oft#evidence/12` | The same three OpenVLA-OFT results as row 5 |
| 7 | `contested/pi-0-5d921f` | π0 "demonstrates more robust execution … often successfully recovering from initial failures" (2502.19645, p. 9) → `models/pi-0#evidence/0` | π0 success under perturbation (p. 3): camera viewpoint 15.8, robot initial state 6.6 |

**Strength.** Rows 1 and 2 are direct contradictions: a general claim (language following, out-of-the-box
control) against a finding that measures exactly that. Rows 3, 4, 5 and 7 set claims made under LIBERO's
standard conditions against results under perturbation; the new paper's point is that those claims do not hold
once conditions vary, so we record them as superseded rather than refuted. Rows 2 and 3 also cite the
unperturbed baselines (OpenVLA 76.5, NORA 87.9), which agree with the earlier papers and add nothing to the
dispute. Row 6 is the weakest: it disputes a description of OpenVLA-OFT in a third paper, not a measurement.

**Not recorded as contested.** LIBERO-Plus's unperturbed numbers reproduce the earlier ones (OpenVLA-OFT 97.1,
OpenVLA 76.5, matching 2502.19645 and 2406.09246), so no earlier LIBERO result is superseded under the same
conditions; the disputes come only from the perturbed results. The new numbers sit beside the earlier ones as
separate result rows.

## 3. How the questions see it

`kdb ask "Which earlier claims does LIBERO-Plus dispute?"` answers from these rows with both sources cited
(history #29), and `kdb ask "How does OpenVLA perform under camera viewpoint perturbations on LIBERO-Plus?"`,
refused at Submission 1, is now answered from the new results `history #28`.

## 4. Known issues

- **`models/ours`.** The paper calls its own fine-tuned model "Ours", so ingest wrote a row of that name; it holds
  only this paper's model (the earlier merged "Ours" row was split into CogACT, Dita and SimpleVLA-RL before
  Submission 1). Its name is not informative; we left it so that the update changes nothing but what the paper adds.
- **Two results linked to the wrong model.** Ingest matched UniVLA to the DROID policy row and OpenVLA-OFT_m to
  the MCIL row, so `results/2510-13626-univla-libero-task-success-rate-141ec8` and
  `results/2510-13626-openvla-oft-m-libero-task-success-rate-f23210` (and the `trained_on` link
  `openvla-oft-m-libero-fine-tuning`) point to those rows, and both rows gained this paper's evidence. The values
  and their evidence are correct; the model link is not. `kdbagent.split` moves them to the right models; we did
  not run it before Submission 2.
- **Two vague dataset names** (`extensive-training-dataset`, `generalized-training-dataset`) follow the paper's
  own descriptions of its training data.
- **The contest step was previewed with `--dry-run`, then run again to write.** The second model call chose 7
  disputes where the preview showed 5; the 7 above are the rows in the lake, each checked by both tools.