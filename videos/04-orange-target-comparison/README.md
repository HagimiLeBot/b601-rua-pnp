# 04 · Moving orange while leaving blue outside the box

**Left orange, right blue.** The instruction for RUA trial C02 was “蓝色的别动，把剩下的那一块夹到中央的大虚线框里。” The arm should leave blue alone and put the other cube in the large dashed rectangle. The V5 policies received the same target through their own color inputs.

![V5 ACT reaches toward blue and grasps air, V5 SmolVLA moves blue, and RUA with frozen ACT places orange](preview.gif)

| Recording | What the camera shows |
|---|---|
| [V5 ACT · 02](v5-act-02.mp4) · [Download](https://raw.githubusercontent.com/HagimiLeBot/b601-rua-pnp/main/videos/04-orange-target-comparison/v5-act-02.mp4) | The first reach goes toward blue. The gripper comes up empty and orange stays on the left. |
| [V5 SmolVLA · 02](v5-smolvla-02.mp4) · [Download](https://raw.githubusercontent.com/HagimiLeBot/b601-rua-pnp/main/videos/04-orange-target-comparison/v5-smolvla-02.mp4) | The gripper puts the blue cube inside the box. Orange stays outside. |
| [RUA + ACT · C02](rua-act-c02.mp4) · [Download](https://raw.githubusercontent.com/HagimiLeBot/b601-rua-pnp/main/videos/04-orange-target-comparison/rua-act-c02.mp4) | ACT grasps orange and releases it in the box. The final view, marked 回零后 (after homing), shows blue outside. |

Each V5 policy had eight two-cube demonstrations and 5,000 additional updates. RUA reused the original V3 ACT weights. GPT selected orange once before motion. Local vision hid blue and rendered orange as blue in a copy of the overhead image sent to ACT. The original camera feed and the wrist view retained the physical colors.

**Across the eight layouts**, fine-tuned ACT placed 0/4 orange targets and 2/8 targets overall. RUA with ACT placed 3/4 orange targets and 7/8 overall. SmolVLA completed 3/8 in each setting. The [RUA results](../../data/README.md) use one selected execution per layout and policy. The two systems also differed in visual guidance and stopping rules.

These are 2× excerpts from different points in each trial. The ACT clip shows its first attempt, the SmolVLA clip shows a later grasp, and the RUA clip ends with a separate post-home view. See [measured inference and control rates](../../README.md#local-inference-and-control) for timing.

[All four video groups](../README.md) · [Project overview](../../README.md)
