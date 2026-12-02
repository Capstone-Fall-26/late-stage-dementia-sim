# Late-Stage Dementia Simulator — Presentation Guide

**Due: Tuesday, December 1, 11:59 PM Eastern.**

| Video | Limit | Purpose |
|---|---|---|
| Intro | ≤ 2:00 | Problem, research question, what makes this different |
| Demo | ≤ 3:00 | Offline walkthrough. Fallback if Zoom fails; what remote judges re-watch |

> The grading rubric wasn't provided, so the checklist at the bottom uses standard capstone criteria. Compare it to the official rubric before submitting.

Each step below has **SHOW** (what's on screen) and **SAY** (script). Read the SAY lines naturally; don't recite word for word.

---

# Video 1: Intro (≤ 2:00)

Screen: a title slide, or the poster, or the README top. Keep it simple; this video is mostly talking.

### Step 1 — Problem (0:00–0:30)
**SHOW:** Title slide: "Late-Stage Dementia Simulator."
**SAY:**
> "Caregivers of people with late-stage dementia have no safe way to practice. Real patients are vulnerable, and scripted actors can't reproduce the shape of cognitive decline. You could tell an LLM to 'act demented,' but it forgets uniformly, not in the temporal-gradient pattern clinicians actually see, and nobody can check its work."

### Step 2 — Research question (0:30–0:50)
**SHOW:** One slide with the question in large text.
**SAY:**
> "We ask one question: can an LLM be constrained turn by turn by an explicit memory model and behavioral priors, so the mechanisms of decline are reproducible, tunable and inspectable, instead of emergent from a prompt?"

### Step 3 — The three parts (0:50–1:35)
**SHOW:** Architecture diagram (poster or README) with three boxes: Memory, Behavior, LLM.
**SAY:**
> "We split the patient into three parts.
> **First, the memory model.** A vector store with real degradation mechanics: Ribot's law, retrieval failure, confabulation, encoding corruption.
> **Second, the behavior model.** A Markov state machine over calm, confused, agitated and withdrawn. Each turn it samples constraints from literature-anchored priors: word budget, anomia rate, non-verbal cue.
> **Third, the LLM.** It does one job: turn those decisions into language. A post-processor then enforces the hard limits, so a word cap holds even if the model ignores it."

### Step 4 — Why not just prompt? (1:35–1:50)
**SHOW:** Point at the YAML priors file, or a slide with "prompt rewrite" vs. "one YAML field + citation."
**SAY:**
> "In a prompted persona, lowering the stage-7 word ceiling means rewriting the prompt and hoping. Here it's one YAML field with a citation next to it. And the LLM never sees the clean original memory, which is what makes confabulation a reproducible mechanism instead of a vibe."

### Step 5 — Honesty close (1:50–2:00)
**SHOW:** Slide with "CITED / ASSUMPTION / PLACEHOLDER."
**SAY:**
> "Every prior is labeled cited, assumption or placeholder, and our tests fail until all are cited. This is a simulation and engineering study, not clinically validated."

---

# Video 2: Demo (≤ 3:00)

Record offline. Use the mock backend, so no API key is needed. Have the atlas page and a terminal open before you start.

### Step 1 — Atlas headline (0:00–0:30)
**SHOW:** Open `capstone-fall-26.github.io/late-stage-dementia-sim`. Let the full map show.
**SAY:**
> "This is a snapshot of a stage-7 patient's whole memory: 15 engrams, 7 degraded, mean drift 0.084. One caveat: this is a t-SNE layout, so distances inside a cluster mean something, but the axes and the gaps between clusters don't."
**Legend to mention (quickly):** squares = episodes, diamonds = facts, amber = degraded, brighter = more recalled, larger = more corrupted.

### Step 2 — Hover two or three points (0:30–1:00)
**SHOW:** Hover one intact point, then one with an amber drift arrow.
**SAY:**
> "This one is intact; ground truth and stored text match. This one has an amber arrow from where the memory should sit to where its degraded vector actually sits. Ground truth says one thing, stored text says another. The operation here is substitution" *(or "numeric drift," whichever you hover)*.

### Step 3 — Degraded memories table (1:00–1:20)
**SHOW:** Scroll to the table. Highlight the Susan-and-Ellen row (drift 0.230).
**SAY:**
> "The clearest example: 'Margaret's children are Susan and David' became 'Susan and Ellen.' Drift 0.230. The patient now believes her daughter's name is Ellen. That's confabulation with the mechanism visible."

### Step 4 — Communication sequence (1:20–2:00)
**SHOW:** Switch to the Communication sequence panel. Step through one turn with the arrow keys. **Pause** at memory recall (point at the rings) and at prompt assembly.
**SAY:**
> "Each trainee utterance goes through eight steps: triggers, a distress transition, symptom sampling, memory recall, prompt assembly, generation, then post-processing and encoding."
> *(At memory recall)* "Green is a faithful hit. Amber was already degraded in storage. Red had noise injected at retrieval. Three different failure modes, each visible."
> *(At prompt assembly)* "Here's the key point: the LLM never sees the clean original."

### Step 5 — Terminal chat (2:00–2:30)
**SHOW:** Switch to the terminal and run:
```bash
python -m cli.app chat --backend mock
```
Type two or three trainee lines. Include one pressuring line like "Don't you remember?"
**SAY:**
> "This runs fully offline with the mock backend. Notice the stage-7 patient barely speaks. That's intentional: FAST 7a is fewer than six intelligible words per day, from Mitchell 2015 in NEJM. Without that citation it would look like a bug."

### Step 6 — Honesty table (2:30–3:00)
**SHOW:** In the terminal:
```bash
python -m cli.app priors-status
```
Let the table fill the screen.
**SAY:**
> "This is the honest part. Fifteen priors: one cited, eight assumptions, six placeholders. The command exits 1 while anything is uncited, and the research-gate test fails for the same reason. A prompted persona hides every unverified assumption inside the prompt. We surface ours so reviewers can fix them one by one. The LLM never sees the clean memory, and every number driving the degradation is either cited or flagged."

### Optional extras (only if you have time left)
```bash
python -m cli.app recall "tell me about your garden" --stage 7
python evaluation/memory_benchmark.py
```
**SAY:** "Raw retrieval for a cue. And top-1 faithful recall falls monotonically, 0.79 to 0.55 to 0.37, across stages 5, 6 and 7."

---

## Before recording

- [ ] `conda activate dementia-sim` and `python -m cli.app seed-memory` done
- [ ] Atlas page loads; browser zoomed so text is legible at 1080p
- [ ] Terminal font large; run each command once beforehand
- [ ] Use `--seed 3` if you want the chat to be identical on retakes
- [ ] Time yourself: intro ≤ 2:00, demo ≤ 3:00

## Q&A cheat sheet

| Question | Short answer |
|---|---|
| Clinically validated? | No; the README says so up front. Benchmarks show it behaves as specified. Matching real patients needs clinician ratings. |
| Why not just prompt an LLM? | A prompt is one black box. You can't tune, cite or hard-enforce a mechanism. |
| What is Milvus? | Open-source vector DB. Milvus Lite is embedded: no server, just a file. 384-d memory vectors. |
| Reproducible? | Yes. One injected numpy RNG; `--seed 3` repeats a session. |
| Who is it for? | Caregiver/clinician training and memory-loss researchers. |
| Why so few words at stage 7? | FAST 7a: fewer than six intelligible words per day. An earlier version contradicted this; the changelog records the fix. |
| Which LLM? | Mock in the demo. Also Ollama, Gemini, Azure OpenAI. |

## Limitations (say these before anyone asks)

- Not clinically validated; most priors are assumptions or placeholders.
- Source studies stage by MMSE/CDR, not GDS/FAST, so stages 6 and 7 are extrapolations.
- Trigger detection is lexical keyword matching.
- The hashing embedder is semantically weak; sentence-transformers would be better.
- Only 15 seeded memories, so the atlas is sparse.
- Training use, not diagnosis. Patients are fictional.

## Future work

1. Cite the six placeholders.
2. Clinician ratings on transcripts.
3. Larger seeded memory stores.
4. Sentence-transformers by default.

## Rubric checklist (verify against the official rubric)

- [ ] Problem and motivation (Intro 1)
- [ ] Research question (Intro 2)
- [ ] Technical approach (Intro 3)
- [ ] Novelty vs. baseline (Intro 4)
- [ ] Working demo (Demo 1–5)
- [ ] Rigor, honesty, results (Demo 6, benchmark extra)
- [ ] Limitations and future work (spoken in intro close or Q&A)
- [ ] Both videos under time limits, uploaded, links tested
- [ ] Submitted before Tuesday, December 1, 11:59 PM Eastern
