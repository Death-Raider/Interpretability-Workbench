# Judge demo files

Made-up arithmetic replies used by lesson 17, "Can you trust your judge?".

| File | What it holds |
|---|---|
| `judge_plain_a.jsonl` / `judge_plain_b.jsonl` | obvious structured / unstructured training examples |
| `judge_mixed_a.jsonl` / `judge_mixed_b.jsonl` | the same, with a quarter swapped for trick cases |
| `judge_demo_val.csv` | labelled, with a `case` column (plain / trick): choose your vector on this |
| `judge_demo_test.csv` | labelled, kept apart: report on this |

You do not need to import them by hand: **Data → Add judge demo data** (`judge_demo_data`, default settings) creates the same
examples inside the workbench. They come from a few templates, so a high score shows that the tools work, not how a judge
does on real model output.
