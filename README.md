# RAG evals: a complete, runnable example

This folder is a small working project. It has:

- **Brewly**: a made-up coffee subscription company with 6 help-center pages.
- **A tiny RAG bot** that answers customer questions from those pages.
- **An eval**: 20 test questions, plus code that scores the bot.

Read this page top to bottom once. Then run it. Then copy the idea into your own RAG.

---

## 0. What is an eval, in one picture

```
golden_set.jsonl (20 questions + the right answers, written by YOU)
        |
        v
for each question:
   1. retrieve()  -> which chunks came back?   -> score RETRIEVAL  (hit@k, recall@k, MRR)
   2. generate()  -> what did the bot answer?   -> score the ANSWER (keywords, judge: correct, grounded)
        |
        v
report table + list of failed cases + results/<time>_<label>.json  (compared with the last run)
```

An eval is a **fixed exam** for your bot. You re-run the same exam after every change:
a new chunk size, a new prompt, a new model, a new `k`. If the score goes up, keep the change.
If it goes down, undo it. Without an eval you are guessing.

---

## 1. The files

| File | What it is | Do you change it? |
| ---- | ---------- | ----------------- |
| `docs/*.md` | The knowledge base: 6 help pages | Only if you want to test new content |
| `rag.py` | The RAG bot: chunking, BM25 search, answer prompt | Yes, this is what you improve |
| `llm.py` | The only file that calls the LLM | Swap it if you use another provider |
| `golden_set.jsonl` | The 20 test questions with correct answers | Yes, add cases when you find bugs |
| `evals.py` | Runs the exam and prints the report | Rarely (the judge prompt lives here) |
| `check_judge.py` | Checks the judge against your own grades | Run once after the first full run |
| `results/` | One JSON file per run | Never by hand |

---

## 2. Setup (5 minutes)

```powershell
cd F:\synex-explanation\rag-evals-example
python -m pip install anthropic
```
(`python -m pip` works even when the plain `pip` command isn't found.)

**Free first run, no API key needed.** This scores retrieval only:

```powershell
python evals.py --retrieval-only --label retrieval_baseline
```

**Full run** (answers + judge). It needs Claude API credentials. Easiest: run `ant auth login`
(a browser sign-in for a Claude Console account). Or set the `ANTHROPIC_API_KEY` environment variable.
Then:

```powershell
python evals.py --label baseline
```

One full run makes 40 small LLM calls: 20 answers and 20 judge calls. My estimate is well under
$1 per run on `claude-opus-5-5`; I haven't measured it. Set `GEN_MODEL` / `JUDGE_MODEL` to change models.

`llm.py` also turns on **server-side fallbacks**: if the model declines a request on safety grounds,
the API retries it on a fallback model. For coffee questions this should never trigger. Delete the
`betas=` and `fallbacks=` lines if you don't want it.

> Your own RAG uses another provider (for example ZURU's LiteLLM)? Change only `llm.py`. Keep the
> two function names, `ask_text()` and `ask_json()`. Nothing else needs to change.

---

## 3. The golden set: the most important part

The **golden set** is your list of test questions with known correct answers.
The eval can only be as good as these questions.

### One case, field by field

```json
{
  "id": "q16",
  "category": "math",
  "question": "How much does the Plus plan cost for a full year with annual billing?",
  "evidence": [
    {"doc": "plans.md", "contains": "$22 per month"},
    {"doc": "plans.md", "contains": "15% discount"}
  ],
  "reference_answer": "$224.40 per year ($22 x 12 = $264, minus 15%).",
  "must_include": ["224.4"]
}
```

| Field | Meaning | Why |
| ----- | ------- | --- |
| `id` | Short name | So you can track one case across runs |
| `category` | What kind of question | So the report shows *which kind* of question fails |
| `question` | Exactly what a user would type | This is the input |
| `evidence` | Which chunks hold the answer: the doc name + a short phrase from it | Lets the code check retrieval without an LLM |
| `reference_answer` | The correct answer, written by a human | The judge compares the bot's answer to this |
| `must_include` | Words or numbers the answer **must** contain. `"3\|three"` means either one | A free, exact check, mainly for numbers |

**Why `evidence` uses a phrase, not a chunk id:** chunk ids change when you change chunking.
`plans.md#3` today may be `plans.md#7` after you make chunks smaller. A phrase like `"15% discount"`
still finds the right chunk. When you start, `evals.py` checks every phrase really exists in `docs/`.
If you edit a doc and break a label, it stops and tells you.

### The 5 categories in this set, and why each one exists

| Category | Count | Example | What it catches |
| -------- | ----- | ------- | --------------- |
| `simple` | 7 | "On which days are orders shipped?" | Basic breakage. These should always pass |
| `paraphrase` | 4 | "What's the cheapest subscription?" (the doc says "Basic plan costs $12") | Search that only matches exact words |
| `multi_hop` | 4 | "Which plan suits a team of 10, and does it ship free?" (needs `plans.md` **and** `shipping.md`) | Retrieval that finds only half the answer |
| `math` | 2 | "Plus plan for a year with annual billing?" ($22 x 12 x 0.85) | The LLM doing arithmetic wrong |
| `unanswerable` | 3 | "Is there a student discount?" (the docs never say) | **Hallucination**: the bot inventing answers |

The `unanswerable` questions matter most. A bot that makes up "students get 15% off" is worse
than a bot that says "I don't know". The student question is a deliberate trap: the docs mention
a 15% *annual* discount, so a careless bot may borrow it.

### Rules for writing your own golden set

1. **Write questions from the docs, before you look at the bot's answers.** Otherwise you write questions the bot already passes.
2. **Write them the way users talk.** "my bag came ripped" is a real user. "What is the damaged-goods policy" is not.
3. **Mix the categories.** Aim for roughly 35% simple, 20% paraphrase, 20% multi-hop, 10% math or reasoning, and 15% unanswerable.
4. **Reference answers come from a human**, not from the bot. If you copy the bot's answer, the eval just rewards the bot for agreeing with itself.
5. **Every real bug becomes a new case.** A user reports a wrong answer? Add that question first, then fix it.
6. **Start at 20 and grow to 50 or more.** Below 15, one lucky case swings the score too much.

---

## 4. Scoring retrieval (free, no LLM)

For each question, `retrieve()` returns the top `k` chunks (here `k = 3`). Three numbers come out of that:

| Metric | Question it answers | How it's computed |
| ------ | ------------------- | ----------------- |
| **hit@k** | Did *any* needed chunk come back? | 1 if at least one evidence chunk is in the top k, else 0 |
| **recall@k** | Did *all* needed chunks come back? | found evidence / total evidence |
| **MRR** (mean reciprocal rank) | Was the right chunk near the *top*? | 1 / rank of the first right chunk: rank 1 = 1.0, rank 2 = 0.5, rank 3 = 0.33, missing = 0 |

**Worked examples from this project:**

- **q01** "How much does the Plus plan cost?" gets back `['shipping.md#2', 'plans.md#1', 'support.md#1']`.
  The right chunk (`plans.md#1`, the Plus section) is at rank 2. So hit = 1, recall = 1.0, but MRR = **0.5**.
  The shipping-cost chunk ranked first because it also contains "Plus" and "cost". It's not fatal, but it is noise for the LLM.
- **q16** (Plus plan, annual price) needs 2 chunks: the Plus price and the 15% discount. Only the discount chunk came back.
  recall = **0.5**. The bot can't get $224.40 without knowing $22. The answer will be wrong, and the cause is retrieval.
- **q08** "What's the cheapest subscription?" gets back no plans chunk at all. recall = **0**. BM25 is keyword search:
  "cheapest" and "subscription" don't appear in "The Basic plan costs $12 per month".

**Why score retrieval separately:** if the right chunk never reaches the LLM, no prompt can fix the answer.
Retrieval is always the first thing to check.

---

## 5. Scoring the answer

Three checks run on every answer. A case **PASSES** only if all three are true.

### a) Keyword check: free and exact
`must_include: ["224.4"]` means the answer text must contain "224.4". "$224.40" passes; "$264" fails.
It's good for numbers and names. It's bad for meaning: "No, we don't ship to the UK" has no single
required word, so q06 leaves `must_include` empty and relies on the judge.

### b) LLM judge: `correct`
A second LLM call reads the question, the human reference answer, and the bot's answer, then decides
whether they mean the same thing. The rules are in `JUDGE_SYSTEM` in `evals.py`. Read them. Key rules:
- Wording can differ; meaning can't.
- **Every part** of a multi-part question must be right.
- If the reference is "I don't know", only a "don't know" answer is correct.

### c) LLM judge: `grounded`
Is every fact in the answer present in the retrieved context? This catches the bot using outside
knowledge, or inventing things, **even when the answer happens to be right**. "Correct but not grounded"
means your bot got lucky. Next time it won't.

### How the judge returns its verdict
The judge must reply with JSON in this exact shape (`JUDGE_SCHEMA` in `evals.py`):
```json
{"reason": "Forgot the 15% discount.", "correct": false, "grounded": true}
```
`llm.py` asks the API for **structured output**: the API guarantees the reply matches the schema, so
parsing never breaks. `reason` comes first, so the judge explains before it decides.

### Why you must check the judge
The judge is an LLM too, and it can be wrong. After your first full run:
```powershell
python check_judge.py          # writes human_labels.csv
# open human_labels.csv, read each answer, write yes/no in human_correct
python check_judge.py          # prints: Judge agrees with you on 19/20 answers (95%).
```
Aim for 90% or more. If it's lower, read the disagreements and make `JUDGE_SYSTEM` clearer. Redo this
whenever you change the judge prompt or judge model.

---

## 6. Reading the report

This is the real output of `python evals.py --retrieval-only` on this project:

```
category       n      hit@k  recall@k       MRR
simple         7       100%      100%       93%
paraphrase     4        50%       50%       50%
multi_hop      4       100%      100%      100%
math           2       100%       75%       50%
unanswerable   3        -         -         -
ALL           20        88%       85%       79%

RETRIEVAL MISSES (needed chunk not in top k):
  q08 recall=0.00 ...  What's the cheapest subscription and what does it cost?
  q10 recall=0.00 ...  How fresh are the beans when they arrive?
  q16 recall=0.50 ...  How much does the Plus plan cost for a full year with annual billing?
```

What it tells you:
- **The `ALL` row hides the story. Read the category rows.** Simple and multi-hop are perfect.
  Paraphrase is at 50%: **keyword search fails when users use different words**.
- `unanswerable` shows `-`: there's nothing to retrieve, so only the answer checks apply to it.

A full run adds 4 columns: `keywords`, `correct`, `grounded`, `PASS`. Then it prints every failed
case, like this:

```
  q16 [math] How much does the Plus plan cost for a full year with annual billing?
    retrieved: ['refunds.md#2', 'plans.md#3', 'shipping.md#2']  recall=0.5
    answer:    ...
    judge:     correct=False grounded=True - <the judge's reason>
```

> `correct` and `grounded` leave out cases where the API call itself failed. Those are listed
> separately as errors. `PASS` counts them as fails. A crash is not a wrong answer, so keep the two apart.

---

## 7. From a failed case to a fix

Every failure fits one row of this table:

| Retrieval (recall) | correct | grounded | Diagnosis | What to try |
| ------------------ | ------- | -------- | --------- | ----------- |
| < 1 | false | any | **Retrieval problem**: the right text never reached the LLM | Better search (embeddings, hybrid), different chunk size, higher `k`, query rewriting |
| 1 | false | true | **Generation problem**: the text was there and the LLM misread it | Clearer prompt; for math, tell it to show the calculation |
| any | any | false | **Hallucination**: the bot added facts that aren't in the context | Stricter prompt ("use ONLY the context"), ask it to cite the chunk id for each fact |
| — (unanswerable) | false | false | **Made-up answer** to a question the docs can't answer | Stronger "say I don't know" rule, with examples in the prompt |
| 1 | true | true | Pass, but `keywords` failed | Check whether your `must_include` is too strict (for example "3" vs "three") |

---

## 8. The improvement loop (with a real experiment)

1. Run a baseline: `python evals.py --label baseline`
2. Pick **the biggest failure group** from the report.
3. Make **one** change.
4. Re-run with a new label. The script prints the comparison with the previous run:
   `FIXED q16 ...` / `BROKEN q03 ...`
5. Keep the change only if things got better **and nothing important broke**.

**Real example from this project.** The idea: "paraphrase questions fail, so give the LLM more chunks: `k=3` → `k=5`."

```powershell
python evals.py --retrieval-only --label k5 --k 5
```
```
COMPARED WITH ..._retrieval_baseline.json:
  hit            88% ->   88%
  recall         85% ->   88%
  rr             79% ->   79%
```
- q16 is fixed: the Plus price chunk now fits in the top 5.
- q08 and q10 **still fail**. Their chunks aren't in the top 5 either, because the words simply don't match.
- **Conclusion:** a bigger `k` doesn't fix vocabulary mismatch. The real fix is semantic search
  (embeddings, which you already know from vector DBs), or hybrid search (BM25 + embeddings).
  The eval just told you what to build next, and it will show you whether the fix worked.

That's the whole point of an eval: it turns "I think it's better" into "recall went 85% → 95%, q08 and q10 fixed, nothing broke".

### Noise: when is a change real?
- With 20 cases, **one case = 5 points**. A 5-point move can be luck.
- LLM answers vary from run to run. Run the full eval **twice**. If the same case flips between pass
  and fail, it's flaky: write it down.
- Treat moves under about 10 points as "no clear change" until you have 50+ cases.

---

## 9. Use this on your own RAG

1. **Replace `retrieve()` in `rag.py`** with your vector DB search. Return a list of dicts with `id`, `doc`, `text`.
2. **Replace `generate()`** with your answer step (or point `llm.py` at your provider).
3. **Write 20 questions from your own docs**, following the rules in section 3. Use short, distinctive phrases in `evidence`.
4. Run `--retrieval-only` first (it's free). Fix retrieval until recall is above 90%.
5. Run the full eval, then `check_judge.py`.
6. From now on, **no change ships without re-running the eval.**

---

## 10. Common beginner mistakes

| Mistake | Why it's bad |
| ------- | ------------ |
| Only easy questions | Everything passes, and the eval tells you nothing |
| No unanswerable questions | You never see hallucinations until a user does |
| Copying the bot's answers as reference answers | The eval rewards the bot for agreeing with itself |
| Trusting the judge without `check_judge.py` | You're measuring the judge's mistakes |
| Changing 3 things, then re-running | You can't tell which change helped |
| Looking only at the `ALL` number | It hides which category broke |
| Treating an API error as a wrong answer | You "fix" the prompt for what was really a timeout |

---

## 11. Exercises (do them in order)

1. Run `--retrieval-only` with `--k 1`, `--k 3` and `--k 5`. Write down recall and MRR for each. Why does MRR barely move between 3 and 5, but drop at 1?
2. Add 2 questions of your own to `golden_set.jsonl`: one paraphrase and one unanswerable. Run again.
3. Run the full eval. Find one failure and say which row of the section 7 table it belongs to.
4. Do `check_judge.py`. Did you and the judge disagree anywhere? Who was right?
5. Change `ANSWER_SYSTEM` in `rag.py`: remove the "I don't know" rule. Re-run. What happens to the `unanswerable` row?
6. (Bigger) Replace BM25 in `retrieve()` with embeddings. Did q08 and q10 get fixed? Did anything break?
