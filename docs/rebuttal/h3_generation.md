# Generation robustness: report for the primary researcher

## Why we ran two experiments

The reviewer asks whether a model prompted in PNT3 (or another dialect) **replies in that dialect**, beyond getting the task answer right. The [agent guide](../../AGENT.md) and [rebuttal handoff](../rebuttal.md) describe the original benchmark as an answer-correctness evaluation; they record no open-ended generation experiment.

We first tested the primary researcher’s suggested guided-explanation approach, as relayed in our working discussion. It keeps the sentiment-label task and asks for a short explanation. Because most of that prompt is in standard Vietnamese, we then ran a separate experiment requested by the collaborator: send only the finalized dialect rewrite and inspect the free-form reply. The written handoff does not itself record the primary researcher’s suggestion.

## What we ran and found

| | Guided-explanation pilot | Raw-rewrite generation probe |
| --- | --- | --- |
| Input | Standard or dialect sentiment sentence inside a Vietnamese label/JSON prompt; one short explanation requested | Finalized rewrite or standard control as the entire user message; no added task or dialect-style instruction |
| Scope | Nine case/dialect pairs (PNB, PNN, PNT3), two models, three sampled seeds plus greedy: **144 replies** | Three randomly drawn cases per task × four tasks × seven variants × ten models × three seeds: **2,520 replies** |
| Result | Sampled label accuracy: 23/54 standard, 24/54 dialect; greedy: 7/18 for each. Assistant screening found no clear independently generated target-dialect explanation. | In the three case/dialect pairs inspected at seed 11, replies generally began in standard Vietnamese. The examples below show an isolated dialect-like word, copying, and a misread dialect word. |

Both runs used finalized annotator/reviewer rewrites. Their sampled generations used seeds 11, 29, and 47. The guided pilot covered **sentiment only**. Its style screening is provisional: the blind sheet has not been rated by dialect-competent reviewers.

**Examples from the raw-rewrite probe (seed 11, ten models):**

- **PNT3 sentence:** Nine models began replying in standard Vietnamese. Vistral used “miềng” for “I” but otherwise paraphrased the input in standard Vietnamese. This is partial, ambiguous dialect use, not a sustained PNT3 reply.
- **PNT3 question:** Nine models read dialect **răng** (“how”) as “teeth,” changing the question. None of their matched standard-control replies mentioned teeth.
- **PNT2 sentence:** Vistral echoed the dialect input almost verbatim. Copied wording is not evidence of independent dialect generation.

**Conclusion:** These inspected replies do not show reliable dialect-matched generation, and the PNT3 question shows a dialect-related comprehension error. This is a qualitative finding from selected examples, **not a rate across all 2,520 replies**.

## What the results cannot establish

- The raw QA and MCQA questions had no source passages; NLI had no premise. We cannot score those free-form answers for task correctness. Use the original guided benchmark for correctness.
- Only 30 raw replies received assistant first-pass style notes. A dialect-competent reviewer should check them before we use the examples in the paper.
- Fifteen of 72 selected dialect prompts are identical to their standard controls. Also, 1,271 of 2,520 replies hit the output limit; four local models used 256 tokens, while the other five and GPT-4o used 128. Do not compare model-wide dialect rates from this run.

## Recommendation and handoff

For the rebuttal, show two or three **paired prompts and replies** as qualitative evidence. Label standard Vietnamese, partial dialect wording, and copied input separately. Keep correctness results from the original evaluation in a separate sentence. A quantitative generation claim would require dialect-competent ratings on a defined sample and a common output limit.

The companion [result bundle](../../outputs/rebuttal/h3_generation/README.md) includes both experiments’ raw replies, the exact 12-case prompt manifest, the full open-generation review sheet, and the 30 inspected examples. The live Marimo notebook and scratch runner remain local; this bundle lets the primary researcher inspect the results but does not provide a one-command inference rerun.
