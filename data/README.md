# Results by layout

[Download the layout results](final_results.csv) · [Evaluation report](../reports/RUA_Selective_Pick_and_Place_ACT_SmolVLA.pdf)

These are **selected final executions**, one per policy and layout ID. The operator selected records after seeing the outcomes. The rates describe the eight layout IDs for each policy. They do not measure first-attempt or all-attempts success. The [results table](final_results.csv) lists the chosen outcomes beside the V5 comparison.

| ID | Target | S2 choice | ACT V3 | SmolVLA V3 |
|---|---|---|---|---|
| C01 | Right blue | Blue | Success | Success |
| C02 | Left orange | Orange | Success | Failure |
| C03 | Right orange | Orange | Success | Failure |
| C04 | Left blue | Blue | Success | Failure |
| C05 | Left blue | Blue | Success | Success |
| C06 | Right orange | Orange | Failure | Failure |
| C07 | Left orange | Orange | Success | Failure |
| C08 | Right blue | Blue | Success | Success |
| **Total** | **8 layouts** | **8/8** | **7/8 (87.5%)** | **3/8 (37.5%)** |

Both policy groups had the same target choices. S2 selected 8/8 colors correctly on these records. The phrase rules scored 3/8. Each group covers four order–target combinations twice. The execution set includes only requests that passed the target check and reached the policy. These eight texts do not estimate the selector’s accuracy on arbitrary requests.

## Reproduce the results

Run from the project root with Python 3.11 or 3.12. The following commands use only the standard library. They do not contact a model service or open a robot device.

```bash
python3 -B tools/check_timing.py
python3 -B -m b601_gpt_pnp
python3 -B -m b601_gpt_pnp --json
python3 -B -m unittest discover -s tests -p test_results.py -v
```

The [checker](../b601_gpt_pnp/results.py) matches each operator verdict to the corresponding source digest, validates policy inputs and release events, and compares the recomputed scores with [summary.json](summary.json). A digest identifies a record. It cannot establish what happened on the workbench.

## What each file contains

| File | Contents |
|---|---|
| [cases.json](cases.json) | Eight fixed layouts with the Chinese command, a translation and a target key. The selectors received the Chinese request and the observed colors in left-to-right order. Neither received the answer key, case ID or images. |
| [guided.json](guided.json) | Eight selected executions for each of ACT and SmolVLA. Each row has the recorded choices, latencies in milliseconds, prompt name and digest, control summary, detector observations and final operator verdict. |
| [timing.json](timing.json) | Per-trial control rates and ordered chunk durations for 60 V3 and 16 RUA executions. The [timing script](../tools/check_timing.py) checks RUA prediction counts against the selected records and derives the initial GPT wait from guided.json. |
| [operator_review.json](operator_review.json) | Final outcomes joined to the selected recordings by policy, ID, target and source digest. Each policy has one entry for each of C01–C08. |
| [chunks.json](chunks.json) | All 138 prediction boundaries in the selected recordings, 43 for ACT and 95 for SmolVLA. Keys use `act/C01` or `smol/C01` format. Entries include frame number, guidance mode, changed pixels, color mapping, token and image digests. |
| [v5.json](v5.json) | Historical first physical choices and placements, matched to C01–C08 by trial number, arrangement and target. V5 used its own conditioning. |
| [astra.json](astra.json) | Separate GPT-6.3 Astra text comparisons for eight instructions under each of two prompts. No robot motion. |
| [direction.json](direction.json) | Offline first-chunk projections on eight matched starts and 35 historical scenes. |
| [appearance.json](appearance.json) | 312 direction scores for three overhead views, including the 56 scores shared with the direction study. |

The [inference guide](../tools/README.md) covers optional live text requests and local checkpoint inference. Offline replay is the default.

## Interpreting the records

**Target choice.** The recorded selector was `gpt-6.1-terra`. The measured `general` prompt applies to ACT C01–C04 and C06–C08. The `lower_row` prompt applies to ACT C05 and all eight SmolVLA layouts. The [planner](../b601_gpt_pnp/planner.py) contains both texts. Each row’s `prompt_sha256` identifies the exact wording. A rule abstention counts as a miss. The phrase rules never drove the arm.

**Placement.** The operator classified whether the requested cube was picked up and placed in the center box. The detector’s release event and post-home observation are different measures. For example, C06 requested orange in both groups. ACT ended with a manual stop and no confirmed transfer. SmolVLA released blue. Both outcomes were failures. In SmolVLA C01 the operator moved the cube after a successful placement, before the post-home check.

**Policy input.** ACT V3 at 60,000 updates predicted 100 steps per chunk. SmolVLA V3 at 20,000 updates predicted 50. The overhead view could change between predictions. The wrist view stayed unmodified. The zero-based frame index at a prediction boundary indicates the actual policy input. In SmolVLA, 4461 denotes the blue task and 10245 the orange task. A normalized orange cube receives the blue task for that chunk. ACT has no language token.

**Source records.** In the execution data, `source_sha256` and `status_sha256` identify the source request and status record. In the chunk data, `source_sha256` and `policy_sha256` identify the raw and policy-input RGB arrays. The release omits device identifiers, private paths, full recordings and actuator command streams. The [video gallery](../videos/) contains short edited excerpts.

**V5 comparison.** Each historical policy used eight two-cube demonstrations and 5,000 additional updates. Its first physical choice is distinct from a text selection. The unclear ACT C08 first choice remains in the denominator. SmolVLA C08 retained its V5 placement verdict despite about 1.83 seconds of continuous final visibility. The V5 placement counts were ACT 2/8 and SmolVLA 3/8. The systems differed in training, visual processing and stopping, so these comparisons cannot isolate the effect of the S2 selector.
