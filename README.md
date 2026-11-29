# LexLegatum

**An AI legal agent that helps a family settle a deceased person's money: right heir, right documents, right deadline.**

> The agent decides what to do next. The rules engine decides the law. The AI never invents it.

## The problem

After a death, families in India are often asked for documents the law does not require, wait past legal deadlines, misunderstand what a nominee owns, and face demands for loans they do not personally owe.

## What it does

| Feature | What the family gets |
|---|---|
| **Case Agent** | Takes a goal in plain words, chooses its own steps, asks when a fact is missing, prepares letters, and stops for a human when it must |
| **Debt Shield** | What an heir owes on a digital loan and what they do not: estate-only liability, charges outside the Key Facts Statement, credit-life cover, recovery-conduct breaches, Ombudsman dates |
| **Claim Unlock** | The correct route for each bank deposit, unlawful document demands, delay compensation and each heir's share |
| **Action Pack** | Ready-to-edit letters written by the heir, and plain-language explanations in English and Hindi |
| **Institution view** | Claims past deadline and compensation exposure (illustrative data) |

Contested or out-of-scope cases stop automatically and are handed to a human (legal aid or an advocate).

## How it works

```mermaid
flowchart LR
  A[Family's goal] --> B[Case Agent chooses a tool]
  B --> C[Rules engine runs it]
  C --> D{Result}
  D -- more to do --> B
  D -- fact missing --> Q[Ask the family] --> B
  D -- human needed --> E[Legal aid / advocate]
  D -- complete --> F[Letters, dates, checked summary]
```

- **One agent, 15 tools.** Gemini picks each step from the last result and gives a reason; every step is shown on screen. If a step is refused, it adapts.
- **Rules decide.** Plain Python works out every legal outcome and returns citation IDs.
- **Law is verbatim.** Rule text is looked up by citation ID from a curated corpus, never generated.
- **Guardrails are code, not prompts.** A human stop cannot be overridden by the model, letters need their checks first, steps are capped, and the final summary is checked before it is shown.
- **AI explains.** Gemini also writes plain-language text and polishes letters. Text with unknown citations, new amounts or forbidden wording is rejected, and a saved or template version is used instead.
- **Identity is scored, not guessed.** Name matching combines rapidfuzz, PAN and date of birth.

Each result follows Issue, Rule, Application, Conclusion.

## Where AI is genuinely needed, and where it is not

- **Needed, agent:** choosing the next step depends on the family's goal and each result, so it cannot be a fixed script.
- **Needed, language:** explaining results simply in English and Hindi. Letter polish is helpful, but the template works alone.
- **Not used:** heirs, routes, deadlines, liability, compensation and rule text. Python rules and a verbatim corpus keep these exact and repeatable.
- **If the AI fails:** the legal outcomes do not change; recorded runs, saved text and templates take over.

## Scaling and distribution

- **Families:** offered inside a consumer payments or banking app, where the accounts, loans and nominees already are.
- **Institutions:** a claims-desk and compliance service for banks, NBFCs and insurers, showing deadlines, exposure and unlawful demands.
- **Law as data:** rules and corpus versioned with effective dates, approved by lawyers and regression-tested on LexEval-20.
- **Systems:** the engine has no UI code, so it can run as a stateless API; low-cost rules run first and the LLM only where needed.

## Tech

Python 3.12, Streamlit, Gemini with tool calling (`google-genai`), Pydantic, pandas, rapidfuzz, python-docx, pytest.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env    # add your own Gemini API key
streamlit run app.py
```

Without a key, switch on Demo mode: the app uses a recorded agent run, saved explanations and templates.

## Deploy on Google Cloud Run

```bash
DRY_RUN=1 bash scripts/deploy_cloud_run.sh <your-project-id>   # checks only
bash scripts/deploy_cloud_run.sh <your-project-id>             # deploys
```

Needs the `gcloud` CLI and a project with billing. The app starts in Demo mode without a key; to allow live AI, store the key in Secret Manager and set `GEMINI_SECRET=<secret-name>`.

## Tests

```bash
pytest
```

The tests cover legal outcomes, dates and thresholds, human hand-off, the agent's tool loop and guardrails, AI output checks, letters and the app screens.

## Benchmark: LexEval-20

| | Correct | Partial | Wrong | Valid citations |
|---|---|---|---|---|
| Plain Gemini 3.8 Flash (closed-book, up to 150 words) | 8 / 20 | 9 | 3 | not measured |
| LexLegatum (reads the question with the same model, then uses its rules and corpus) | 18 / 20 | 2 | 0 | 100% |

Read these numbers with care:

- We wrote the questions and key points. The same model graded the answers, and **no human has checked the grades yet**.
- LexLegatum is open-book; the plain model is not.
- This is the second run. The first gave plain 7/20 and LexLegatum 16/20, before one answer label and three question texts were fixed.
- "Valid citations" means every citation exists in our corpus, not that a human has verified the source.

Questions and results are in `data/`.

## Limits

- All people, institutions and claims in the sample data are fictional.
- The agent works on typed sample cases, asks one kind of question (whether the person signed the loan), and prepares letters but does not send them.
- Automated succession covers Hindu male intestate cases with Class I heirs; other cases go to a human.
- Some corpus entries are still awaiting source text or human verification, and the app says so on screen.
- This is legal information, not legal advice.
