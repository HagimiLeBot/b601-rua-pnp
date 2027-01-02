# B601-DM robot trials on video

Eight clips show where the arm succeeds, where it fails and what changes when a language model selects the target. Open any group for a looping preview and the individual MP4s.

| Robot trial | What to look for | Clips |
|---|---|---:|
| [01 · ACT with one blue cube](https://github.com/HagimiLeBot/b601-il-vla-pnp/tree/main/videos/01-act-single-cube/) | The wrist camera shows the grasp. The overhead camera shows where the cube lands. | 1 |
| [02 · SmolVLA startup](https://github.com/HagimiLeBot/b601-il-vla-pnp/tree/main/videos/02-smolvla-startup/) | At the same starting position, V2 stays still and V3 starts descending at frame 25. | 2 |
| [03 · V3 with a distractor](https://github.com/HagimiLeBot/b601-il-vla-pnp/tree/main/videos/03-v3-two-cube-failures/) | Only blue should move. ACT moves both cubes and SmolVLA misses the blue one. | 2 |
| [04 · Fine-tuning versus RUA](04-orange-target-comparison/) | Only orange should move. Both fine-tuned policies reach for blue. RUA with frozen ACT places orange. | 3 |

**How to read the clips.** Each MP4 is a silent excerpt at twice the nominal recording speed. The previews combine camera views or separate trials. Only group 01 shows two views of the same execution. Group 02 aligns the opening frame numbers. Groups 03 and 04 use different time windows to show the outcome of each attempt. Use the [recorded timings](https://github.com/HagimiLeBot/b601-rua-pnp#local-inference-and-control) for speed comparisons.

[Training and evaluation report](https://github.com/HagimiLeBot/b601-il-vla-pnp/blob/main/reports/B601-DM_ACT_SmolVLA_Experiments_V1-V5.pdf) · [RUA report](https://github.com/HagimiLeBot/b601-rua-pnp/blob/main/reports/RUA_Selective_Pick_and_Place_ACT_SmolVLA.pdf) · [Project overview](../README.md)
