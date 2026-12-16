# BillCheck: A Reflective Synthesis of an Integrated Medical Bill Review System

Sandip Dey · Udacity AI/ML Capstone, Project 7 · December 2026

## Overview and Industry Context

Since 2021, US hospitals have been required to publish their prices (Hospital Price Transparency, 2021; Centers for Medicare & Medicaid Services [CMS], n.d.-a). A patient who receives an itemized bill still sees procedure codes and gross charges that are hard to compare with anything. Coding problems such as unbundled code pairs or impossible unit counts are invisible to a non-specialist. My capstone, BillCheck (Medical Bill & Insurance Claim Checker), reads a pasted bill or a text PDF, compares each line with public Medicare reference data and official coding edits, flags lines for review, retrieves cited billing-rule passages, and drafts a polite inquiry letter.

The most important lesson came early. No public, labeled dataset of overcharged bills exists, so a system that claimed to find overcharges would be claiming something it cannot validate. I therefore scoped BillCheck as an educational review aid. It does not decide what is owed, detect fraud, or give legal, medical or insurance advice, and a Medicare average is a reference point, not a patient's contracted rate. That scope statement lives in code as a disclaimer the reviewer enforces, not only in a README.

The intended users are patients, patient advocates and small clinics. The system has three front doors, a Streamlit app, a FastAPI service and an MCP server, and all three call the same review function. The Streamlit app is deployed publicly on Streamlit Community Cloud as a demonstration.

## Integration Rationale

Four earlier capstones are reused at file level. Each answers a different question inside one workflow, and none is decoration.

- **P2, statistical analysis,** answers "is this price unusual?" I compute robust median-and-MAD z-scores of a billed amount against the state-level CMS distribution for that code, because CMS prices are heavily skewed and a mean-based z-score would be distorted by extreme values (Leys et al., 2013). Welch's t-test (Welch, 1947) and drift tests support the evaluation.
- **P3, classification,** was a breast-cancer model. I kept its StandardScaler and logistic-regression pipeline (Pedregosa et al., 2011) but retrained it on real CMS rows to predict a 2024 markup outlier from 2023 features. The regularization strength was chosen by group cross-validation, and whole states are held out for testing. It gives an independent, explainable second opinion and never adds or hides a displayed flag.
- **P5, generative modeling,** was an MNIST GAN. Here the idea became synthetic test data: template bills with planted issues, plus an optional small NumPy MLP GAN over amount vectors (Goodfellow et al., 2014). They are used only as test inputs with known labels, because real patient bills cannot be used.
- **P6, agentic RAG,** supplies the orchestration pattern: a LangGraph workflow (LangChain, n.d.) with an input guard, TF-IDF retrieval over paraphrased CMS and NCCI passages, and a reviewer with a grounding score.

I integrated rather than bolted these on because the outputs feed one another. The P2 statistics and the NCCI rules become a locked table of computed numbers that the P6 writer must quote and the P6 reviewer enforces. The P3 score can be checked on unseen states. The P5 bills make the whole pipeline testable. Remove any one and a question goes unanswered or untestable.

## System Design and Technical Decisions

![Figure 1](diagrams/02_agent_graph.png)

*Figure 1. BillCheck's 16-node LangGraph review workflow: guard, specialists, router, critic, writer, reviewer, judge and escalation.*

BillCheck is a LangGraph state graph of 16 nodes with a Pydantic state model. Redaction of PHI-like fields runs before the graph starts, so no prompt sees the raw paste. A rule-based guard blocks injection, diagnosis or dosing requests, and attempts to invent CPT text. A planner records a fixed, closed tool list, so the model never chooses tools, and extracts line items. Rules run first: official NCCI procedure-to-procedure pairs and unit limits (CMS, n.d.-b), duplicates, and price rules that fire at 3.0 times the Medicare allowed amount or a robust z of 3.0. Pricing, the classifier and retrieval then run in parallel, using CMS geography-and-service rates (CMS, n.d.-c). A router sends flagged lines to review lanes by content and priority. A Pydantic AI critic (Pydantic, n.d.) grades each flag but cannot add or remove one. An optional human gate uses LangGraph interrupt(). The writer drafts the letter from the locked table, a rule reviewer and an LLM judge check it, and escalation follows.

The graph has one loop, and it is bounded: a failed review or judge returns to the writer, at most two revisions, and then the case escalates to a person or is marked for human review. The MCP server is built on the official MCP Python SDK (FastMCP; Model Context Protocol, 2025) and exposes 10 tools, checked with the SDK client over stdio and HTTP. Boundaries and assumptions are explicit: rates are state-level Medicare averages, no real patient bills are used, and the public app is a demo.

Five decisions shaped the design, each with a cost I accepted.

- **Rules display flags; the classifier does not.** Rules are auditable and cite an official source, and no ground-truth overcharge label exists to validate a learned flagger. The cost is that rules only catch what they encode.
- **A real CMS label with state-held-out splits.** My first classifier trained on synthetic labels and measured nothing. The real label is only a markup proxy, but it can be tested.
- **gpt-4o-mini only, in 16 bounded roles,** each validated and each with a deterministic fallback, while arithmetic stays in Python. A full review of the sample bill with every feature on took 41.4 seconds and 10,986 tokens, about $0.0026. That is the price of more capability.
- **TF-IDF retrieval instead of embeddings.** It is deterministic and needs no extra service, but it misses paraphrases.
- **Optional Neon Postgres memory.** Streamlit Cloud has an ephemeral filesystem, so checkpoints and review history need a database. The cost is a network dependency, so it is optional and fails soft.

## Ethical Considerations and Responsible AI

In billing, harm comes from confident wrong claims. A patient might dispute a valid charge, stop paying, or believe in rights they lack. I tied each risk to a safeguard I could test.

- **Misleading claims.** Flags are worded as recommended for review. The reviewer is code, not a prompt, and it rejects letters that contain phrases such as "you were overcharged" or "this is fraud" or that omit the disclaimer. Because classifier precision is low, the classifier is not allowed to flag lines.
- **Hallucinated numbers.** All amounts and edits come from Python. The reviewer requires every billed amount to appear exactly, citations to be present, and grounding of at least 0.4. After two failed revisions, a template letter is used.
- **Privacy.** PHI-like fields are redacted before any model call and again at trace export, logs are allow-listed, and only fictional bills are in the repository. Memory is opt-in, the review history holds metadata only, and checkpoints hold redacted state.
- **Misuse and prompt injection.** The guard runs before any LLM, and it blocked 4 of 4 red-team cases.
- **Bias and fairness.** Medicare state averages do not represent commercial pricing or every hospital. I test on 14 unseen states and measure drift between state groups.
- **Accountability and transparency.** Escalated bills can pause for a human decision. LLM suggestions are shown but never applied automatically, and the interface states whether the LLM or a fallback produced each output.

CPT descriptors are never redistributed, because the American Medical Association owns them, so matching is by code number only. A real deployment would need more governance than this demo has: authentication, rate limiting, HIPAA-appropriate hosting with a model endpoint covered by a business associate agreement, retention rules for stored reviews, audit logs, and stronger PHI detection. Regex redaction can miss names written in free prose, which I observed in testing.

## Evaluation and Reflection

I set four goals. Rules should catch planted issues. The classifier should generalize to unseen states, which I declared in advance as recall of at least 0.80 and ROC-AUC of at least 0.80. Letters should stay grounded and safe. The system should degrade gracefully without the LLM.

On 40 synthetic bills, rule flags reached recall 1.0 and precision 0.561 (32 true positives, 25 false positives, none missed). The 8 letters had mean grounding 1.0 and a reviewer pass rate of 1.0. The gpt-4o-mini judge scored 4 full-pipeline letters at a mean of 4.65 out of 5. All 4 red-team prompts were blocked. LLM extraction matched code, units and charge at 0.917 on 10 bills (24 lines). On 14 held-out states (50,494 rows) the classifier reached ROC-AUC 0.809 and recall 0.823, passing the gate. The offline suite gave 153 passed and 2 skipped, and the live suite gave 6 passed and 1 skipped. By these measures I met the goals, but only on synthetic bills and a proxy label.

The limitations matter more than the scores. Classifier precision is 0.153, roughly five or six false alerts per true one, and calibration error is 0.328, so the score must never be read as a probability of overcharge. The statistical signal is unstable: the Welch t-test was significant on training states (t = -18.96) but not on test states (t = 1.07, p = 0.285), and 4 of 9 features drifted. Regex extraction scored 1.00 only because the synthetic bills use the parser's own format. LLM-written synthetic bills had their planted issue detected 0.8 of the time.

Failure cases taught me the most. A bad API key once made the system silently fall back to templates, so a broken run looked healthy. It now shows the masked reason, and live tests require LLM extraction. A bill in an unexpected layout returned zero lines and no flags, which a user could misread as "nothing wrong," so the app now warns. A fictional name in free prose reached an extraction prompt.

The tradeoff between performance, complexity and responsible use was constant. The recall-oriented threshold of 0.4057 accepts false alerts to avoid missing lines, which is why the score is not a verdict. Sixteen LLM features add latency and failure modes, and each one earned its place only with a validator and a fallback. With more time I would decide the evaluation label before writing any model code and build visible error reporting from day one.

## Professional Relevance

The project shows skills in four areas. Technically, it combines LangGraph orchestration with Postgres checkpointing, FastAPI, Streamlit and an MCP server, a reproducible DVC and MLflow pipeline with Evidently drift reports, Docker, and redacted telemetry. Analytically, it uses robust statistics, leakage-aware labels, state-held-out evaluation and confidence intervals. Ethically, it relies on redaction, a scope guard and a forbidden-claim reviewer. In communication, it offers plain-language letters, diagrams and honest limitations written for patients and engineers alike.

These skills map onto healthcare payment integrity, patient-advocacy tooling, machine learning engineering and responsible-AI review. The habit I value most is keeping arithmetic and claims in testable code and putting the model behind a reviewer.

With more time or resources I would run a usability study with patient advocates, load hospital-negotiated rates, add OCR for scanned bills, calibrate the classifier and compare it with gradient boosting, add authentication to the MCP HTTP transport, and put retention and audit policies in place before any real deployment.

## References

Centers for Medicare & Medicaid Services. (n.d.-a). *Hospital price transparency*. https://www.cms.gov/priorities/key-initiatives/hospital-price-transparency

Centers for Medicare & Medicaid Services. (n.d.-b). *Medicare NCCI procedure to procedure (PTP) edits*. https://www.cms.gov/medicare/coding-billing/national-correct-coding-initiative-ncci-edits/medicare-ncci-procedure-procedure-ptp-edits

Centers for Medicare & Medicaid Services. (n.d.-c). *Medicare physician & other practitioners – by geography and service* [Data set]. https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-geography-and-service

Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). *Generative adversarial networks*. arXiv. https://arxiv.org/abs/1406.2661

Hospital Price Transparency, 45 C.F.R. pt. 180 (2021). https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-E/part-180

LangChain. (n.d.). *LangGraph overview*. LangChain Docs. https://docs.langchain.com/oss/python/langgraph/overview

Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013). Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median. *Journal of Experimental Social Psychology, 49*(4), 764–766. https://doi.org/10.1016/j.jesp.2013.03.013

Model Context Protocol. (2025). *Specification* (Version 2025-06-18). https://modelcontextprotocol.io/specification/2025-06-18

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Pydantic. (n.d.). *Pydantic AI*. Pydantic Docs. https://pydantic.dev/docs/ai/overview/

Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. *Biometrika, 34*(1–2), 28–35. https://doi.org/10.2307/2332510
