# A Robot-Use Agent (RUA) for Selective Pick and Place

A B601-DM arm must move one of two cubes into a box and leave the other in place. The agent interprets a Chinese instruction, identifies the target in the overhead view and guides a frozen ACT or SmolVLA policy trained on a single blue cube. The two-cube task required **no new demonstrations or weight updates**.

**RUA with frozen ACT completed 7/8 selected placements, including 3/4 orange targets.** ACT fine-tuned on eight two-cube demonstrations completed 2/8, including 0/4 orange. The difference was **62.5 percentage points**. SmolVLA completed 3/8 with either approach. ACT maintained **29.85 Hz** in both the V3 and RUA tests. The agent made one GPT request before motion, with a median wait of **7.05 seconds**.

[Watch the three-way comparison](videos/04-orange-target-comparison/) · [All eight robot clips](videos/) · [Inference and control](#local-inference-and-control) · [Results by layout](data/final_results.csv) · [Training data](https://huggingface.co/datasets/HagimiLeBot/b601-pnp-v3) · [Study (PDF)](reports/RUA_Selective_Pick_and_Place_ACT_SmolVLA.pdf) · [Editable report](reports/RUA_Selective_Pick_and_Place_ACT_SmolVLA.docx) · [Two-page guide](docs/guide.pdf) · [Trial sheets](layouts/eight_trials.pdf) · [Earlier experiments](https://github.com/HagimiLeBot/b601-il-vla-pnp)

## One orange target, three executions

> 蓝色的别动，把剩下的那一块夹到中央的大虚线框里。
>
> Leave the blue one alone. Put the other block in the large dashed rectangle in the center.

In [trial C02](data/cases.json), the detector found orange on the left and blue on the right. The agent selected orange, hid the blue distractor in a copy of the overhead image and showed the target in blue to the frozen policy. The wrist image stayed unchanged. With ACT, the arm picked up the orange cube and released it in the box.

[![V5 ACT reaches toward blue and misses, V5 SmolVLA transfers blue, and RUA with frozen ACT transfers orange](videos/04-orange-target-comparison/preview.gif)](videos/04-orange-target-comparison/)

**From left to right**, V5 ACT reaches toward blue and closes on empty space. V5 SmolVLA places blue in the box. RUA with ACT places orange, with blue still outside after the arm returns home. The [three MP4 excerpts](videos/04-orange-target-comparison/) start at different points and play at 2× nominal speed.

[Starting view](docs/figures/a02_start.png) · [Wrist view during the grasp](docs/figures/a02_wrist.png) · [After homing](docs/figures/a02_end.png) · [What happened with the unmodified V3 policies](https://github.com/HagimiLeBot/b601-il-vla-pnp/tree/main/videos/03-v3-two-cube-failures)

## How the agent controls the arm

[![GPT selects orange once. The policy sees a blue target in a copy of the overhead view. ACT or SmolVLA predicts actions using camera and joint feedback.](docs/figures/control_hierarchy.png)](docs/figures/control_hierarchy.png)

[English SVG](docs/figures/control_hierarchy.svg) · [中文架构图](docs/figures/control_hierarchy_zh.png) · [中文 SVG](docs/figures/control_hierarchy_zh.svg)

- **S2 · Target selection.** The selector receives the Chinese instruction and the detected colors in left-to-right order. It chooses a color or asks for clarification. The robot trials used `gpt-6.1-terra` once per request. Camera images stay on the host computer.
- **Visual guidance.** OpenCV replaces the distractor with the local background. For an orange target, the system can map its color to blue while preserving its shape and position. If the arm occludes the target, the next prediction uses the original overhead view.
- **S1 · Motion prediction.** Frozen ACT predicts 100 actions per chunk and frozen SmolVLA predicts 50. When the queue empties, the policy reads the latest overhead view, wrist image and joint state. A laptop RTX 4050 with 6 GiB ran one policy at a time.
- **S0 · Execution.** The Seeed driver sends joint and gripper targets over CAN and reads back motor states. The host loop targets 30 Hz. At the first detected release, the controller discards unsent actions to end the transfer.

The diagram separates a single target decision from the local feedback loop. For a comparison of robot-use architectures, see [Reflex-RUA, Figure 1](https://arxiv.org/pdf/2612.47935#page=2). The layer names follow [Helix](https://www.figure.ai/news/helix) and [Helix 02](https://www.figure.ai/news/helix-02). This implementation uses a discrete color choice at S2 and the existing driver and motor controllers at S0.

## Local inference and control

**GPT runs once before motion.** Across 16 requests the median wait was **7.05 s**, including the client and network. After target selection, the motion loop runs locally. In [ACT C02](docs/method.md), four predictions yielded 400 actions. The controller executed 355 and discarded the remaining 45 at release.

| System | Trials | Timed chunks | Median prediction time per chunk | Median control rate |
|---|---:|---:|---:|---:|
| V3 ACT | 30 | 173 | 18.40 ms | 29.85 Hz |
| **RUA + ACT** | 8 | 35 | **15.84 ms** | **29.85 Hz** |
| V3 SmolVLA | 30 | 376 | 307.04 ms | 25.43 Hz |
| **RUA + SmolVLA** | 8 | 87 | **152.53 ms** | **27.58 Hz** |

Neither policy showed a higher median local prediction time with RUA. ACT sustained its baseline rate and SmolVLA ran **2.15 Hz** faster. These measurements cover local action prediction and control. The initial GPT wait adds to the time a user spends waiting for the robot to start.

Both V3 checkpoints learned from single-blue-cube demonstrations. Each baseline test included 26 single-cube and four two-cube trials. The RUA tests used eight two-cube layouts per policy. Because the test sets differ, the timing comparison cannot establish that RUA accelerates inference.

[Timing records](data/timing.json) · [Recompute the medians](tools/check_timing.py). For chunk latency, discard the first prediction of each trial and pool the rest by system. For control rate, take the median of whole-trial rates, including startup of the local policy.

## What happened on the robot

The operator selected one execution per layout and policy after reviewing the outcomes. In these [records](data/README.md), ACT completed two more blue placements and three more orange placements with RUA. SmolVLA gained one blue placement and lost one orange placement.

| System | Extra two-cube demos | Additional updates | Blue | Orange | Completed placements |
|---|---:|---:|---:|---:|---:|
| **RUA with frozen ACT** | 0 | 0 | 4/4 | 3/4 | **7/8 (87.5%)** |
| Fine-tuned ACT | 8 | 5,000 | 2/4 | 0/4 | 2/8 (25.0%) |
| **RUA with frozen SmolVLA** | 0 | 0 | 3/4 | 0/4 | **3/8 (37.5%)** |
| Fine-tuned SmolVLA | 8 | 5,000 | 2/4 | 1/4 | 3/8 (37.5%) |

Each group covers four combinations of target color and position twice. These records cannot estimate first-attempt success. The [earlier fine-tuning study](https://github.com/HagimiLeBot/b601-il-vla-pnp/blob/main/docs/iteration.md) also used different visual processing and stopping conditions, so the comparison cannot isolate the effect of target selection.

- **Target selection.** The selected executions passed a target check before motion. S2 chose the requested color on 8/8 instructions. A phrase matcher scored 3/8 on the same inputs and never controlled the arm.
- **Motion.** On eight fixed observations, switching the target side shifted the first action chunk toward the new target in all eight pairs for both policies. The predicted direction crossed from one side to the other in 8/8 pairs for ACT and 2/8 for SmolVLA.
- **Failure analysis.** In C06, S2 correctly selected the orange cube on the right. The operator stopped ACT before a confirmed transfer. SmolVLA picked up and released the blue cube on the left. Its other three orange trials showed no confirmed transfer of either cube.

## Is the problem color, language or position?

| C02 · raw overhead | Hide blue only | Also map orange to blue |
|---|---|---|
| ![Original pair](docs/figures/c02_raw.png) | ![Orange remains intact](docs/figures/c02_hidden.png) | ![The original orange site now appears blue](docs/figures/c02_normalized.png) |

We held wrist images, state and random seeds fixed and measured the direction of the first predicted action chunk. Hiding blue increased ACT's orange-side count from 3/8 to 8/8 with orange pixels intact. SmolVLA started to the right on all eight raw views under either color word. Switching just the word changed the side on **0 of 24** image pairs. These tests leave open how shape, occlusion and later predictions affect a grasp.

[Read the controlled comparisons and primary research](docs/evidence.md). For an interactive view, extract the project, keep its folders together and open [the eight trials](docs/explore.html) or [the color and language experiment](docs/appearance.html) in a browser. Both pages work locally. A repository viewer may show HTML source until you download it.

## Training data and checkpoints

The [single-blue dataset](https://huggingface.co/datasets/HagimiLeBot/b601-pnp-v3) contains 80 demonstrations and 36,384 frames. The storage split named `train` contains all 80 episodes. Use the IDs in `manifest.json` to reserve episodes 16–23 and 56–63 for validation and train on the remaining 64. The agent reuses the ACT checkpoint at 60,000 updates and the SmolVLA checkpoint at 20,000. Offline replay uses the evaluation samples bundled here.

## Reproduce the measurements

Run from the unmodified project directory with Python 3.11 or 3.12. These checks use only the standard library. Run the snapshot check before writing any files in the directory.

```bash
python3 -B tools/verify_snapshot.py
python3 -B tools/check_timing.py
python3 -B -m b601_gpt_pnp
python3 -B -m b601_gpt_pnp.ablation
python3 -B -m b601_gpt_pnp.appearance
python3 -B tools/benchmark_selector.py
```

Optional image and release replay uses NumPy and OpenCV. Use an environment with those packages or install [requirements.txt](requirements.txt). The preview paths below should be new files.

```bash
python3 -m pip install -r requirements.txt
python3 -B examples/replay.py --trial C06 --output ../orange-input.png
python3 -B examples/replay.py --trial C06 --pick blue --output ../blue-input.png
python3 -B examples/replay_gate.py
python3 -B -m unittest discover -s tests -v
```

The default commands run offline without a language service or a robot. The [optional inference guide](tools/README.md) covers rerunning the policies with local weights and CUDA. A separate text-only study requested `gpt-6.3-astra` on the same eight items and scored 8/8. The archive labels these calls separately from the physical study. Opting into new language requests needs compatible authenticated access and may incur charges.

## Find the implementation

| Question | Files |
|---|---|
| Which command and color order did S2 receive? | [Case definitions](data/cases.json) · [Planner](b601_gpt_pnp/planner.py) · [Phrase baseline](b601_gpt_pnp/rule_baseline.py) |
| How do hiding, recoloring and reacquisition work? | [Vision](b601_gpt_pnp/vision.py) · [Color transformation](b601_gpt_pnp/_color.py) · [Method](docs/method.md) |
| How are predictions queued and stopped? | [Policy adapter](b601_gpt_pnp/policy.py) · [Transfer detector](b601_gpt_pnp/transfer.py) · [Four recorded traces](examples/traces/) |
| What can be recomputed? | [Scoring](b601_gpt_pnp/results.py) · [Paired directions](b601_gpt_pnp/ablation.py) · [Appearance](b601_gpt_pnp/appearance.py) · [Local inference](tools/project_policy.py) |
| How was the comparison run? | [Layout protocol](layouts/README.md) · [Results and provenance](data/README.md) · [Tests](tests/) |

## Scope and licensing

This release includes the selection and policy-input pipeline, a queue adapter, release detection, de-identified records, timing samples, selected images, video excerpts, animated previews, sparse feedback traces and evaluation code. It omits the hardware driver, private calibration, credentials, raw recordings, model weights and actuator command streams. Image masks assume this particular camera and mat. The modified image belongs only in the prediction path.

Original code and scripts use the [MIT License](LICENSE). The report, guides, layouts, images, videos, animated previews and example records are outside that code license. Third-party models and tools retain their own terms. The linked single-blue training data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [two-cube dataset](https://huggingface.co/datasets/HagimiLeBot/b601-pnp-v5) belongs to the historical comparison only.
