# LexLegatum

**An AI legal agent that helps a family settle a deceased person's money: right heir, right documents, right deadline.**

> The agent decides what to do next. The rules engine decides the law. The AI never invents it.

[Live app](https://lexlegatum.web.app) (opens in Demo mode) · [Demo video](https://drive.google.com/file/d/1ygTLCuq0ma7ahhiHyYLx1Rk1JC_-vzv9/view) · [Code](https://github.com/grtc97/lexlegatum)

## What it does

After a death, families in India are often asked for papers the law does not require, wait past legal deadlines, and face demands for loans they do not personally owe.

| Feature | What the family gets |
|---|---|
| **Case Agent** | Takes a goal in plain words, chooses its steps, asks for missing facts, prepares letters, and stops for a human when it must |
| **Case form** | Enter your own case in five steps and save it as a file to continue later. The app stores nothing |
| **Debt Shield** | What an heir owes on a loan and what they do not, loan insurance, recovery breaches |
| **Claim Unlock** | The right route for each bank deposit, unlawful demands, delay compensation, each heir's share |
| **What if?** | Change one fact and see which results differ |
| **Letters and tools** | Letters to edit, a family summary, a reply checker, a plan-ahead checklist |
| **MCP server** | The same legal checks for other AI agents |

## How it works

```mermaid
flowchart LR
  A[Family's goal] --> B[Case Agent chooses a tool]
  B --> C[Rules engine runs it]
  C -- more to do --> B
  C -- fact missing --> Q[Ask the family] --> B
  C -- human needed --> E[Legal aid / advocate]
  C -- complete --> F[Letters and checked summary]
```

Python rules decide every legal result and name their sources. Gemini chooses the steps and explains the results; its text is checked before it is shown. If the AI fails, the legal results do not change.

## Run it

Needs Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env    # for live AI: add your Gemini API key and set LIVE_AI_ENABLED=true
streamlit run app.py
```

## Use it from another AI agent (MCP)

Add this to your MCP client. It needs no API key and makes no AI calls.

```json
{"mcpServers": {"lexlegatum": {"command": "python", "args": ["<path-to-this-folder>/scripts/mcp_server.py"]}}}
```

It offers ten read-only tools: deposit routes, late banks, heirs' shares, loan demands, recovery calls, life cover, Ombudsman dates, name matching and the legal sources. It stores nothing, asks for missing facts instead of guessing, and says when a human is needed. It runs on your own computer only.

## Test and deploy

```bash
pytest                                                # no live AI calls
python scripts/run_agent_eval.py                      # tests the live agent; paid Gemini calls
bash scripts/deploy_cloud_run.sh <your-project-id>    # Google Cloud Run, saved results only
```

**Live AI is off by default**, and visitors cannot turn it on. To allow it, keep your key in Secret Manager:

```bash
LIVE_AI_ENABLED=true GEMINI_SECRET=<secret-name> bash scripts/deploy_cloud_run.sh <your-project-id>
```

| Setting | Default | Limits |
|---|---|---|
| `GEMINI_DAILY_TOKEN_BUDGET` | 150000 | Tokens per UTC day, all visitors together (0 = unlimited) |
| `LIVE_AGENT_RUNS_PER_SESSION` | 2 | Live agent runs per browser session |
| `LIVE_CALLS_PER_SESSION` | 5 | Other live requests per browser session |

The daily count is kept in memory, so it **starts again when the app restarts or scales to zero**. To keep it, use a free [Upstash Redis](https://upstash.com) database: set `UPSTASH_REDIS_REST_URL`, and `REDIS_TOKEN_SECRET` to the name of the secret with its token. A refresh resets the session limits. Also set a spend cap for the key's project in Google AI Studio.

## Results

| LexEval-20 (20 legal questions) | Correct | Partial | Wrong |
|---|---|---|---|
| Plain Gemini 3.8 Flash | 8 | 9 | 3 |
| LexLegatum | 18 | 2 | 0 |

We wrote the questions, the same model graded the answers, and no human has checked the grades. LexLegatum can look up its sources; the plain model cannot. This is the second run, after one answer label and three questions were fixed; the first gave 7 and 16 correct.

The live agent passed 14 of 15 test runs (five goals, three runs each), and 3 of 5 before fixes. Five newer goals have not been run live yet.

## Limits

- **No lawyer has checked the legal rules yet.** This is legal information, not legal advice.
- Shares are worked out only for Hindu men who left no Will. Other cases, and disputes, go to a human.
- Joint accounts, post office accounts and government savings schemes are not covered.
- A saved case has no password, so keep the file private.
- All sample people and institutions are fictional.
