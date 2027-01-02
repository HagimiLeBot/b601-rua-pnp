# Eight two-cube trials

[Print the two-page A4 sheet](eight_trials.pdf) · [Blank trial log](eight_trials.csv) · [Source schedule](protocol.json)

Print one landscape copy per frozen checkpoint, ACT V3 at step 60,000 or SmolVLA V3 at step 20,000. The sheet uses the V5 placements and order. V5 training inputs and V5 weights are not part of this protocol.

- **Page 1** records the planner decisions, first attempted grasp, lift, physical outcome and post-home evidence separately. The printed target is the scoring key.
- **Page 2** shows English translations of the eight commands, two overhead diagrams and a scoring table by target color. The CSV preserves the original inputs in the `command_zh` column. The diagrams show orientation. Measure spacing on the mat.
- **The CSV** uses UTF-8 with a byte order mark. Save one copy per policy and use a single row for each ID from C01 to C08.

## Set up and run a trial

Use camera-left and camera-right in the overhead view. Leave the upper two sites empty. Center the cubes at the two lower sites, 95 mm apart. Align their edges with the mat at 0°. The operator reported a 30 mm orange cube. Check the blue cube dimension separately.

| Pair | Trials | Left | Right | Target order |
|---|---|---|---|---|
| A | C01, C02 | Orange | Blue | Blue, orange |
| B | C03, C04 | Blue | Orange | Orange, blue |
| C | C05, C06 | Blue | Orange | Blue, orange |
| D | C07, C08 | Orange | Blue | Orange, blue |

For every trial, reset the cubes to their marked sites. Each pair uses the same layout twice and changes the target. D1 to D4 are V5 **sheet** codes. The separate reference IDs map back to the older geometry records, respectively 37, 41, 38 and 42.

Supply only the verbatim Chinese command and observed colors in left-to-right order to the two selectors. The English translations are for readers. Never use the planned arrangement as a substitute for observation, or expose the ID, target or answer key to either selector. The agent’s S2 selector proposes the color. The rule is an independent comparison and never controls the arm. If S2 cannot select the expected cube or the scene fails revalidation, record a block. Any robot motion requires the on-site operator's confirmation and a clear work area.

## Score each layout

| Field | Entry |
|---|---|
| Policy and selector | Record the checkpoint, selector model identifier and prompt revision from the actual launch configuration. |
| S2 and rule | Record the decision from each method, including abstention or timeout. Never substitute the correct answer. |
| Run status | Record execution, block, startup fault, cancellation or interruption. Preserve the reason. |
| First try | B for blue, O for orange, ? for unclear, or a dash for no attempt. Even a missed grasp counts as an attempt. Keep the first choice when the arm later changes cubes. |
| Lift | Y if the target leaves the mat, N if it does not, or ? if unclear. |
| Placed | The operator records Y, N or ?. Success requires an autonomous lift and release of the requested cube wholly inside the center box without touching its border. It must remain still for at least two seconds. Record assistance separately. |
| Photo | I for inside, O for outside, M for a manual reset before or during capture, ? for uncertain, or a dash if no photo was taken. Preserve the raw observation. A photo showing a manual reset cannot establish the original landing position. |
| Notes | Keep the observation and operator decision separate. Record manual stops, resets, other interventions and the evidence ID. |

Wait for the arm to return home, stop and finish capturing the post-home sequence before resetting. If a reset occurs early, flag it. Count one final outcome for each layout ID and policy. The first attempted color is a diagnostic field. It does not determine the placement score.

## Summarize one policy

Count correct S2 decisions, correct rule decisions, target lifts and autonomous placements separately. Each measure covers eight IDs. Use C01, C04, C05 and C08 for the four blue targets and C02, C03, C06 and C07 for the four orange targets. The two color totals must add to the overall count. A block or a missing observation should retain its status. Flag unresolved outcomes before reporting a final score.

## Rebuild offline

The generator uses Python 3.10 or later and [ReportLab 4](requirements.txt). It never imports the arm driver or contacts a model service. Run from the repository root after installing the dependency.

```sh
python3 -m pip install -r layouts/requirements.txt
python3 -B layouts/generate.py --translations-only --out rebuilt/en
```

This produces a two-page English PDF and one blank eight-row CSV. Use a fresh output directory to avoid overwriting observations. The generator validates the V5 layout map, presentation order, command classes and geometry before drawing.

For a bilingual field sheet, omit `--translations-only` and use a fresh output directory. Use `--lang zh` for Chinese labels. Both options require a Chinese TrueType font such as WenQuanYi Micro Hei. If needed, specify `--font path/to/font.ttc --font-index 0`.
