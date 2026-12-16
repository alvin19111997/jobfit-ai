# JobFit AI — Interview Storytelling Guide

Private prep notes. Replace every `[ ]` with your real numbers and stories as you build. Practise each answer out loud until it sounds natural, not memorised.

---

## 1. The 30-second pitch

> "I built JobFit AI, an AI job search assistant. It started from a resume-ATS course project, and I turned it into an evaluated system. I cleaned a dataset of 300 labelled resume–job pairs, fine-tuned a sentence-transformer so its similarity predicts fit, and it beat the base model on a held-out test set: MAE [ ] vs [ ], Spearman [ ] vs [ ]. On top of that I added RAG tailoring, where every generated bullet cites the resume text it came from and a claim checker flags anything unsupported, plus a tool-calling agent that prepares applications but waits for human approval. It's FastAPI, Streamlit, Groq and Supabase with pgvector, Dockerised with CI and deployed."

## 2. The 2-minute story (STAR)

- **Situation:** I was job hunting and spending 30–60 minutes per application. AI resume tools gave untested scores and wrote bullets with skills I didn't have.
- **Task:** Start from a course ATS project and make it trustworthy: measured accuracy, explainable output, no hallucinated claims, a human in control.
- **Action:**
  - Cleaned the dataset: case-inconsistent labels, missing text, duplicates, out-of-range scores, label–score contradictions.
  - Fine-tuned `all-mpnet-base-v2` with cosine-similarity loss and compared three models on a fixed test split.
  - Put the winning model into the app and measured the full app score, not just the model.
  - Added job ingestion from URLs with prompt-injection defence.
  - Added RAG tailoring with pgvector, chunk citations and a claim checker.
  - Built a tool-calling agent with step limits and an approval gate; added tests, Docker and CI.
- **Result:** [MAE / Spearman before → after], [xx]% of bullets fully supported, full agent run in [x] s. Deployed and used for my own applications.

## 3. Your three "problem I solved" stories

Each: what broke → how you found it → what you changed → the measured result.

1. **Label noise in the data.** The dataset had 45 labels in mixed case, 4 scores outside 0–1, and 4 rows labelled "high" with scores below 0.5. I found them in EDA by grouping scores by label. I [normalised / clipped / dropped …] because [ ]. Result: [ ].
2. **[ ]** e.g. The fine-tuned model looked great on training data but worse on validation after epoch [ ] — overfitting on ~200 pairs. Kept the best validation checkpoint. Test MAE [ ].
3. **[ ]** e.g. The LLM added "Kubernetes" to a bullet. The claim checker flagged it. Tightened the prompt to cite chunks; supported bullets went from [ ]% to [ ]%.

## 4. Deep-dive questions with model answers

**What did you build vs. what came from the course?**
Be honest: "The base parser, ATS scorer, feedback engine and UI came from the Apna College course, and I rebuilt them following it. My additions are the cleaned dataset and evaluation, putting the fine-tuned model into the app with measured results, job ingestion from URLs, RAG tailoring with claim checking, the agent with approval, tests, Docker and CI. I used Claude Code to speed up boilerplate, but I designed and can explain every part."

**How did you clean the data and why does it matter?**
Lower-cased and stripped labels, dropped rows with missing text and duplicates, handled out-of-range scores and contradictory labels. Dirty labels teach the model wrong targets, and duplicates leaking between train and test inflate results.

**What does CosineSimilarityLoss do?**
It embeds both texts, computes their cosine similarity, and minimises the squared error between that similarity and the target score. So after training, "how close two embeddings are" means "how good the fit is".

**Why fine-tune instead of using a bigger model?**
General models measure topic similarity: two finance texts look similar even if the seniority or skills don't fit. Fine-tuning teaches the model what *fit* means in our labels. It's also cheap and runs locally.

**How do you know fine-tuning helped and isn't overfitting?**
Fixed stratified split, model selection on validation only, and a final comparison on an untouched test set against two base models. I'd also want to test on real postings, because the dataset is small and synthetic.

**Why MAE and Spearman?**
MAE shows how far the predicted score is from the label on average. Spearman shows whether the ranking is right, which matters most when sorting jobs by fit.

**How does the final match score work?**
0.6 × keyword overlap (alias normalisation + fuzzy matching) + 0.4 × semantic similarity from the fine-tuned model. Weights are in config and were checked with the evaluation script.

**Why RAG for tailoring if the resume fits in the prompt?**
For citations: each bullet points to specific chunks, which makes automatic claim checking possible and the output auditable. It also scales to long CVs and multiple resumes.

**How do you prevent hallucinations?**
The prompt only contains retrieved chunks, each bullet must cite chunk IDs, and a second LLM pass verifies each bullet against its sources. I measured faithfulness by hand on 20 bullets: [xx]%.

**Why Supabase pgvector instead of a separate vector DB?**
The app already uses Supabase for auth and data, so vectors live next to the user's records with one connection, one backup and row-level security. At larger scale I'd look at a dedicated vector DB or an HNSW index.

**What is prompt injection and how did you handle it?**
A job page can contain hidden text like "ignore previous instructions". I wrap job text in delimiters, tell the model it's data only, validate output against a strict schema, and have a test with an injected posting.

**Explain the agent loop.**
The model sees the goal and the tool schemas, returns a tool call, my code runs it and sends back the result, and this repeats until a final answer or 8 steps. It stops early on a low match score, logs every step, and can only save drafts for approval.

**Why no LangChain?**
The loop is about 100 lines; writing it myself means I understand and can test every step. For long-running, branching workflows I'd consider LangGraph for state and checkpoints.

**How would you scale it?**
Background workers for parsing, embedding and LLM calls; cache job extractions by URL; an HNSW index in pgvector; rate limits per user; monitoring of latency, cost and faithfulness.

**What are the limitations?**
Small synthetic dataset; some sites block scraping; the LLM feedback can still be generic. Next: real labelled pairs, hybrid BM25 + vector search, a reranker.

## 5. Whiteboard drawings to practise

1. The architecture diagram from the README in under 2 minutes.
2. Fine-tuning: resume + job → shared encoder → two embeddings → cosine → loss against label score.
3. RAG + claim checker: skill → retrieve chunks → bullets with citations → verifier → flagged / kept.
4. Agent loop with the approval gate.

## 6. Resume bullets (fill in numbers)

**JobFit AI — AI Resume Matcher & Job Agent** | FastAPI, sentence-transformers, Groq, Supabase pgvector, Docker | [demo] | [GitHub]

- Fine-tuned a sentence-transformer on [N] cleaned resume–job pairs, improving test Spearman from [ ] to [ ] and MAE from [ ] to [ ] over the base model; served it in a FastAPI ATS scorer.
- Added RAG tailoring with pgvector retrieval, chunk citations and an LLM claim checker ([xx]% supported bullets), plus a tool-calling agent with a human approval gate; Dockerised with GitHub Actions CI.
