"""Case Agent: Gemini chooses which tool to use next; the rules engine decides every legal outcome.

Loop: goal -> model picks a tool -> Python runs the engine -> model sees the result -> next tool, a question
to the family, or the end. Python enforces the limits: a human hand-off stops everything else, letters need
their checks first, steps are capped, and the final message is checked before anyone sees it.
"""
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from backend import drafts, ds, engine, llm
from backend.config import DATA_DIR, Settings
from backend.corpus import Citation
from backend.schemas import CaseFile, RuleResult, WillStatus

logger = logging.getLogger(__name__)

RECORDED_PATH = DATA_DIR / "agent_runs.json"
DEFAULT_GOAL = "Settle my late husband's bank accounts and deal with the loan demand."
MAX_TURNS = 20
MAX_STEPS = 30

RUNNING, WAITING, DONE, HANDED_OFF, FAILED = "running", "waiting", "done", "handed_off", "failed"
_STOP_WORDS = ("onus", "burden", "disprove", "prove")

SYSTEM = """You are the LexLegatum case agent helping a bereaved family in India.
You decide WHAT TO DO NEXT by calling tools. You never decide the law: every legal outcome comes from a tool.
- Start with get_case_overview. Then choose tools that serve the family's goal. Do not call tools the goal does not need.
- Call independent tools together in one turn (for example all account checks); it is faster.
- Read each result before choosing the next tool. If a tool reports a problem, follow it up.
- Never assume a missing fact. If a tool says a fact is needed, call ask_family.
- If a tool says needs_human is true, call escalate_to_human at once and stop.
- Use escalate_to_human with kind outside_tools only if the goal needs something no tool can do.
- Draft letters only after the checks they depend on.
- Give a short reason with every call. When finished, reply in plain text: 4 to 6 short sentences saying what you found,
  what you prepared and what the family should do next, with dates. Use only facts from tool results. No section numbers.
- In the final text write the liability exactly as the tool does, say "not leviable", never "void", and do not discuss
  fraud, misstatement or who must show what on the insurance; say the insurance card has the details.
"""


def _schema(**properties: types.Schema) -> types.Schema:
    """Object schema; every tool also takes a short reason."""
    props = {**properties, "reason": types.Schema(type="STRING", description="Why this step, in under 15 words")}
    return types.Schema(type="OBJECT", properties=props, required=list(props))


_ACCOUNT = types.Schema(type="STRING", description="Account id from the overview")
_TOOLS: dict[str, tuple[str, types.Schema]] = {
    "get_case_overview": ("Who died, the heirs, accounts, loan, and facts not yet known.", _schema()),
    "check_identity": ("Compare the bank's records with the deceased's identity.", _schema()),
    "route_account": ("Which legal procedure applies to one account.", _schema(account_id=_ACCOUNT)),
    "check_demands": ("Whether the bank's document demands on an account are lawful.", _schema(account_id=_ACCOUNT)),
    "check_deadline": ("Whether the bank is late on an account and what it owes.", _schema(account_id=_ACCOUNT)),
    "heir_shares": ("Who inherits and in what shares.", _schema()),
    "audit_loan": ("What the family owes on the loan demand, charge by charge.", _schema()),
    "check_recovery_conduct": ("Whether the lender's calls and threats broke the rules.", _schema()),
    "check_insurance": ("Credit-life cover on the loan and the claim timeline.", _schema()),
    "ombudsman_dates": ("When the family can go to the RBI Ombudsman.", _schema()),
    "check_readiness": ("Claim readiness score before and after the letters.", _schema()),
    "lookup_law": ("Find the source of a citation id returned by another tool.",
                   _schema(citation_id=types.Schema(type="STRING"))),
    "draft_letters": ("Prepare every letter the case needs.", _schema()),
    "ask_family": ("Ask the family for a missing fact. Pauses until they answer.",
                   _schema(fact=types.Schema(type="STRING", enum=["co_borrower"]),
                           question=types.Schema(type="STRING", description="One short, kind yes/no question"))),
    "escalate_to_human": ("Stop and hand over to legal aid or an advocate.",
                          _schema(kind=types.Schema(type="STRING", enum=["engine_stop", "outside_tools"]),
                                  summary=types.Schema(type="STRING"))),
}


@dataclass
class Step:
    """One visible step: what the agent did, why, and what came back."""

    tool: str
    args: dict[str, Any]
    reason: str
    result: str
    citation_ids: list[str] = field(default_factory=list)
    ok: bool = True


@dataclass
class AgentRun:
    """State of one run. It can pause for the family's answer and continue."""

    case: CaseFile
    bank_rate: Decimal
    corpus: dict[str, Citation]
    goal: str = DEFAULT_GOAL
    status: str = RUNNING
    steps: list[Step] = field(default_factory=list)
    question: str = ""
    final: str = ""
    final_checked: bool = False
    co_borrower: bool | None = None
    model: str = ""
    needs_human: str = ""
    turns: int = 0
    contents: list[types.Content] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    pending: list[types.Part] = field(default_factory=list)
    pending_call: types.FunctionCall | None = None
    letters: list[drafts.Letter] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.contents:
            self.contents = [types.Content(role="user", parts=[types.Part(text=f"Family's goal: {self.goal}")])]

    @property
    def called(self) -> set[str]:
        """Tools that have succeeded so far."""
        return {s.tool for s in self.steps if s.ok}

    def active_case(self) -> CaseFile:
        """The case with the family's co-borrower answer applied."""
        if self.case.loan is None or self.co_borrower is None:
            return self.case
        return self.case.with_co_borrower(self.case.loan.demand.demanded_from, self.co_borrower)


class ToolError(Exception):
    """A tool could not run; the message goes back to the agent so it can adapt."""


# --- Tools (engine only; no model calls) ---------------------------------------

def _findings(results: list[RuleResult | None]) -> dict:
    """Engine results as the agent sees them (no internal rule IDs)."""
    found = [r for r in results if r]
    return {
        "findings": [{"issue": r.issue, "conclusion": r.conclusion, "next_step": r.action_required,
                      "citation_ids": r.citation_ids} for r in found],
        "needs_human": any(r.hitl for r in found),
    }


def _account(run: AgentRun, account_id: str):
    for account in run.case.accounts:
        if account.account_id == account_id:
            return account
    raise ToolError(f"No account {account_id!r}. Accounts: {[a.account_id for a in run.case.accounts]}")


def _loan(run: AgentRun):
    loan = run.active_case().loan
    if loan is None:
        raise ToolError("There is no loan on this case.")
    return loan


def _overview(run: AgentRun, args: dict) -> dict:
    case, d = run.case, run.case.deceased
    return {
        "deceased": f"{d.name}, died {d.date_of_death:%d %b %Y}, {d.religion}, Will: {d.will}",
        "today": f"{case.as_of_date:%d %b %Y}",
        "heirs": [f"{h.name} ({h.relation}, {h.age})" for h in case.heirs],
        "accounts": [{"account_id": a.account_id, "bank": a.bank_name, "amount": engine.rupees(a.amount),
                      "nominee": a.nominee or "none", "claim_filed": a.claim is not None} for a in case.accounts],
        "loan": None if case.loan is None else f"{case.loan.lender} demands {engine.rupees(case.loan.demand.total)} "
                                               f"from {case.loan.demand.demanded_from}",
        "facts_not_known": [] if case.loan is None or run.co_borrower is not None
                           else [f"co_borrower: whether {case.loan.demand.demanded_from} signed the loan"],
    }


def _identity(run: AgentRun, args: dict) -> dict:
    results = engine.check_identities(run.case)
    bad = [r for r in results if r.verdict == ds.IMPERSONATION]
    return {
        "findings": [{"account_id": a.account_id, "verdict": r.verdict, "name_score": round(r.name_score),
                      "pan_match": r.pan_match, "date_of_birth_match": r.dob_match}
                     for a, r in zip(run.case.accounts, results)],
        "needs_human": bool(bad),
    }


def _route(run: AgentRun, args: dict) -> dict:
    return _findings([engine.route_deposit(_account(run, args.get("account_id", "")), run.case)])


def _demands(run: AgentRun, args: dict) -> dict:
    account = _account(run, args.get("account_id", ""))
    flag = engine.flag_unlawful_demands(account, engine.route_deposit(account, run.case))
    return _findings([flag]) if flag else {"findings": [], "note": "No unlawful demand found."}


def _deadline(run: AgentRun, args: dict) -> dict:
    result = engine.settlement_deadline(_account(run, args.get("account_id", "")), run.case.as_of_date, run.bank_rate)
    return _findings([result]) if result else {"findings": [], "note": "No complete claim has been filed yet."}


def _shares(run: AgentRun, args: dict) -> dict:
    if engine.is_contested(run.case):
        raise ToolError("Shares cannot be worked out while the case is contested.")
    if run.case.deceased.will == WillStatus.UNCONTESTED:
        return {"findings": [], "note": "Heir shares are governed by the uncontested Will rather than intestate "
                                        "Class I shares."}
    return _findings([engine.heir_shares(run.case)])


def _loan_with_status(run: AgentRun):
    """The loan, once the family has said whether the person signed it (it changes liability and breaches)."""
    loan = _loan(run)
    if run.co_borrower is None:
        raise ToolError(f"Needed first: did {loan.demand.demanded_from} sign the loan? Use ask_family (co_borrower).")
    return loan


def _audit_loan(run: AgentRun, args: dict) -> dict:
    loan = _loan_with_status(run)
    return _findings([engine.heir_liability(loan), engine.flag_unlisted_charges(loan), engine.credit_life_claim(loan)])


def _conduct(run: AgentRun, args: dict) -> dict:
    result = engine.recovery_conduct(_loan_with_status(run))
    if result is None:
        return {"findings": [], "note": "No breach found."}
    return {**_findings([result]), "events": result.facts_used["events"]}


def _insurance(run: AgentRun, args: dict) -> dict:
    loan = _loan(run)
    if loan.credit_life is None:
        return {"findings": [], "note": "No credit-life cover on this loan."}
    return _findings([engine.credit_life_claim(loan),
                      engine.section45_check(loan.credit_life.policy_start, run.case.deceased.date_of_death),
                      engine.claim_timeline(run.case.as_of_date)])


def _ombudsman(run: AgentRun, args: dict) -> dict:
    return _findings([engine.ombudsman_dates(run.case.grievance_date or run.case.as_of_date)])


def _readiness(run: AgentRun, args: dict) -> dict:
    outcome = engine.run_case(run.active_case(), run.bank_rate)
    return {"before": outcome.readiness_before, "after_letters": outcome.readiness_after, "needs_human": outcome.hitl}


def _law(run: AgentRun, args: dict) -> dict:
    entry = run.corpus.get(args.get("citation_id", ""))
    if entry is None:
        raise ToolError("That citation id is not in the corpus. Use an id returned by another tool.")
    return {"instrument": entry.instrument, "para": entry.para, "summary": entry.plain_summary,
            "source_text_held": bool(entry.verbatim_text), "citation_ids": [entry.citation_id]}


def _draft(run: AgentRun, args: dict) -> dict:
    needed = {"check_identity"} | ({"audit_loan"} if run.case.loan else set())
    if run.case.deceased.will == WillStatus.NONE:
        needed.add("heir_shares")
    missing = sorted(needed - run.called)
    if missing:
        raise ToolError(f"Run these checks first: {', '.join(missing)}")
    case = run.active_case()
    try:
        run.letters = drafts.build_letters(case, engine.run_case(case, run.bank_rate), run.corpus)
    except drafts.DraftingBlocked as exc:
        return {"error": str(exc), "needs_human": True}
    return {"letters": [x.label if x.recipient.startswith("To ") else f"{x.label} to {x.recipient}" for x in run.letters]}


_RUNNERS: dict[str, Callable[[AgentRun, dict], dict]] = {
    "get_case_overview": _overview, "check_identity": _identity, "route_account": _route, "check_demands": _demands,
    "check_deadline": _deadline, "heir_shares": _shares, "audit_loan": _audit_loan,
    "check_recovery_conduct": _conduct, "check_insurance": _insurance, "ombudsman_dates": _ombudsman,
    "check_readiness": _readiness, "lookup_law": _law, "draft_letters": _draft,
}


# --- One tool call ---------------------------------------------------------------

def _citations(result: dict) -> list[str]:
    found = [c for f in result.get("findings", []) for c in f.get("citation_ids", [])] + result.get("citation_ids", [])
    return list(dict.fromkeys(found))


def _overview_text(result: dict) -> str:
    """Case overview in words."""
    accounts = "; ".join(f"{a['account_id']}: {a['amount']} at {a['bank']}, nominee {a['nominee']}"
                         for a in result["accounts"])
    unknown = "; ".join(f.partition(": ")[2] or f for f in result["facts_not_known"])
    parts = [f"{result['deceased']}.", f"Heirs: {', '.join(result['heirs'])}.", f"Accounts: {accounts}."]
    if result["loan"]:
        parts.append(f"Loan: {result['loan']}.")
    if unknown:
        parts.append(f"Not known yet: {unknown}.")
    return " ".join(parts)


def _brief(result: dict) -> str:
    """Short text for the trace."""
    if "findings" in result:
        lines = [f.get("conclusion") or f"Account {f.get('account_id')}: {f.get('verdict')}" for f in result["findings"]]
        return " ".join(lines) or result.get("note", "Nothing found.")
    if "accounts" in result:
        return _overview_text(result)
    if "letters" in result:
        return "Prepared: " + "; ".join(result["letters"]) + "."
    if "after_letters" in result:
        return f"Readiness now {result['before']}, after the letters {result['after_letters']}."
    return result.get("error") or "; ".join(f"{k}: {v}" for k, v in result.items() if k != "citation_ids")


def _record(run: AgentRun, tool: str, args: dict, result: dict, ok: bool) -> None:
    run.steps.append(Step(tool, {k: v for k, v in args.items() if k != "reason"}, str(args.get("reason", "")),
                          _brief(result), _citations(result), ok))


def _execute(run: AgentRun, tool: str, args: dict) -> dict:
    """Run one tool with the guardrails and record it."""
    if run.needs_human and tool != "escalate_to_human":
        result = {"error": "Stopped: this case needs a human. Only escalate_to_human is allowed."}
        _record(run, tool, args, result, ok=False)
        return result
    runner = _RUNNERS.get(tool)
    try:
        if runner is None:
            raise ToolError(f"Unknown tool {tool!r}.")
        result, ok = runner(run, args), True
    except ToolError as exc:
        result, ok = {"error": str(exc)}, False
    except Exception:  # a tool bug must not crash the page
        logger.exception("Tool %s failed", tool)
        result, ok = {"error": "This tool failed. Continue without it."}, False
    if result.get("needs_human"):
        run.needs_human = _brief(result)
    _record(run, tool, args, result, ok and "error" not in result)
    run.observations.append(json.dumps(result, ensure_ascii=False, default=str))
    return result


def _hand_off(run: AgentRun, args: dict) -> dict:
    """End the run with a human hand-off."""
    if not run.needs_human and args.get("kind") != "outside_tools":
        result = {"error": "No tool has reported a need for a human. Continue, or use kind outside_tools."}
        _record(run, "escalate_to_human", args, result, ok=False)
        return result
    reason = run.needs_human or "This goal needs something outside the agent's tools."
    handoff = engine.human_handoff([reason], [], run.case.deceased.place_of_death)
    _record(run, "escalate_to_human", args, {"findings": [{"conclusion": handoff.action_required}]}, ok=True)
    run.status, run.final, run.final_checked, run.letters = HANDED_OFF, handoff.action_required, True, []
    return {"done": True}


# --- The loop -----------------------------------------------------------------------

def _config(model: str) -> types.GenerateContentConfig:
    tools = types.Tool(function_declarations=[
        types.FunctionDeclaration(name=n, description=d, parameters=p) for n, (d, p) in _TOOLS.items()])
    thinking = types.ThinkingConfig(thinking_level="low") if not model.startswith("gemini-2") else None
    return types.GenerateContentConfig(
        system_instruction=SYSTEM, tools=[tools], thinking_config=thinking,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _ask_model(run: AgentRun, client: genai.Client, settings: Settings) -> types.Content | None:
    """Next model turn: main model twice (once if it does not exist), then the fallback. None if all fail."""
    for model, attempts in [(settings.gemini_model, 2), (settings.gemini_fallback_model, 1)]:
        for _ in range(attempts):
            try:
                reply = client.models.generate_content(model=model, contents=run.contents, config=_config(model))
                content = reply.candidates[0].content
                if content and content.parts:
                    run.model = model
                    return content
            except Exception as exc:  # network, quota and API errors
                logger.warning("Agent: %s failed (%s)", model, type(exc).__name__)
                if getattr(exc, "code", None) == 404:
                    break
    return None


def _fallback_final(run: AgentRun) -> str:
    """Plain summary from engine conclusions, used when the model's text fails a check."""
    tools = ("audit_loan", "check_deadline", "check_demands", "ombudsman_dates", "draft_letters")
    return " ".join(s.result for s in run.steps if s.ok and s.tool in tools) or "The checks are complete."


def final_ok(text: str, run: AgentRun) -> bool:
    """Same checks as explanations, plus no paraphrase of the insurance burden of proof."""
    facts = "\n".join(run.observations + [run.goal])
    return llm.text_ok(text, facts, run.corpus) and not any(w in text.lower() for w in _STOP_WORDS)


def _finish(run: AgentRun, text: str) -> None:
    """Close the run; an unresolved human stop always wins over the model's text."""
    if run.needs_human:
        _hand_off(run, {"kind": "engine_stop", "reason": "Engine stop enforced"})
        return
    run.final_checked = final_ok(text, run)
    run.final = text if run.final_checked else _fallback_final(run)
    run.status = DONE


def _handle_calls(run: AgentRun, calls: list[types.FunctionCall]) -> None:
    """Run the requested tools in order; a question to the family pauses the run."""
    parts: list[types.Part] = []
    asked: types.FunctionCall | None = None
    stopped_before = bool(run.needs_human)
    for call in calls:
        args = dict(call.args or {})
        if run.needs_human and not stopped_before and call.name != "escalate_to_human":
            # A tool earlier in this same turn reported a stop, so the rest of the turn is not run.
            result = {"error": "Not run: an earlier tool reported that a human is needed."}
            parts.append(types.Part(function_response=types.FunctionResponse(
                id=call.id, name=call.name, response=result)))
            continue
        if call.name == "ask_family" and not run.needs_human and run.co_borrower is None and run.case.loan and not asked:
            asked = call
            run.question = str(args.get("question") or "Did the family member sign the loan?")
            _record(run, "ask_family", args, {"note": run.question, "findings": []}, ok=True)
            continue
        if call.name == "ask_family":
            result = {"error": "That fact is already known or is not needed."}
            _record(run, call.name, args, result, ok=False)
        elif call.name == "escalate_to_human":
            result = _hand_off(run, args)
        else:
            result = _execute(run, call.name, args)
        parts.append(types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=result)))
        if run.status == HANDED_OFF:
            return
    if asked:
        run.pending, run.status = parts, WAITING
        run.pending_call = asked
        return
    run.contents.append(types.Content(role="user", parts=parts))


def advance(run: AgentRun, settings: Settings, client: genai.Client | None = None,
            on_step: Callable[[int, Step], None] | None = None) -> AgentRun:
    """Run until the agent finishes, pauses for the family, hands over or fails."""
    if client is None:
        if not settings.gemini_api_key:
            run.status = FAILED
            return run
        client = genai.Client(api_key=settings.gemini_api_key,
                              http_options=types.HttpOptions(timeout=settings.llm_timeout_s * 1000))
    nudged = False
    while run.status == RUNNING:
        if run.turns >= MAX_TURNS or len(run.steps) >= MAX_STEPS:
            logger.warning("Agent stopped at the step limit")
            _finish(run, "")
            break
        run.turns += 1
        content = _ask_model(run, client, settings)
        if content is None:
            run.status = FAILED
            break
        run.contents.append(content)
        shown = len(run.steps)
        calls = [p.function_call for p in content.parts if p.function_call]
        text = " ".join(p.text for p in content.parts if p.text and not p.thought).strip()
        if calls:
            _handle_calls(run, calls)
        elif not run.called and not nudged:
            nudged = True
            run.contents.append(types.Content(role="user", parts=[types.Part(text="Use the tools before answering.")]))
        else:
            _finish(run, text)
        if on_step:
            for number, step in enumerate(run.steps[shown:], start=shown + 1):
                on_step(number, step)
    return run


def answer(run: AgentRun, signed: bool) -> AgentRun:
    """Record the family's answer and let the run continue."""
    if run.status != WAITING:
        return run
    run.co_borrower = signed
    reply = {"answer": "Yes, signed the loan" if signed else "No, did not sign the loan", "fact": "co_borrower"}
    call = run.pending_call
    part = types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=reply))
    run.contents.append(types.Content(role="user", parts=[*run.pending, part]))
    run.observations.append(json.dumps(reply))
    run.steps.append(Step("family_answer", {}, "", reply["answer"]))
    run.pending, run.status = [], RUNNING
    return run


# --- Recorded runs (Demo mode) ----------------------------------------------------

def to_record(run: AgentRun) -> dict:
    """A finished run as plain data."""
    return {"case_id": run.case.case_id, "goal": run.goal, "model": run.model, "status": run.status,
            "question": run.question, "co_borrower": run.co_borrower, "final": run.final,
            "final_checked": run.final_checked, "steps": [vars(s) for s in run.steps]}


def load_recorded(path: Path = RECORDED_PATH) -> list[dict]:
    """Recorded runs; empty if missing or broken."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("No recorded agent runs: %s", type(exc).__name__)
        return []
