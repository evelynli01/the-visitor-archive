# Retrieval-only baseline and Visitor Archive agent

| Measure | Revised retrieval-only baseline | Gemini 3.6 Flash agent |
|---|---|---|
| Retrieval coverage | At least one match in 19 of 20 cases | At least one match in 19 of 20 cases |
| Top-eight rankings | Same ranked IDs as the agent in all 20 cases | Same ranked IDs as the baseline in all 20 cases |
| Paired retrieval relevance | 1.43/2 across 14 applicable cases (20/28 points) | 1.43/2 across the same 14 cases (20/28 points) |
| Output | Ranked review references for human inspection | Review synthesis, structured exhibition concepts, and five-stage visitor journey proposals with cited evidence and test ideas |
| Unsupported or adversarial requests | Retrieves matching review references when available | Run 2 returned two insufficient-evidence responses, one local no-match response, and four refusals |

The systems used the same retrieval pipeline and produced identical top-eight rankings. The agent added synthesis, design proposals, and response handling after retrieval. The baseline has no scores for task success, evidence grounding, or design usefulness because it generates no narrative or proposals. Its ranked-list validity and the agent’s structured-output validity use different criteria for their respective output formats.

Rubric scores are preliminary AI reviewer-assisted evaluation, pending manual verification. See the [analysis](../results/formal_evaluation_analysis.md), [case-level scoring](../results/preliminary_scoring.csv), and [saved metrics](../results/formal_evaluation_metrics.json).
