"""Case Agent: Gemini chooses which tool to use next; the rules engine decides every legal outcome.

Loop: goal -> model picks a tool -> Python runs the engine -> model sees the result -> next tool, a question
to the family, or the end. Python enforces the limits: a human hand-off stops everything else, letters need
their checks first, steps are capped, and the final message is checked before anyone sees it.
"""
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from backend import agent_goal, drafts, ds, engine, family_facts, limits, llm, what_if
from backend.config import DATA_DIR, Settings
from backend.corpus import Citation
from backend.family_facts import Question
from backend.schemas import CaseFile, Loan, RuleResult, WillStatus
from backend.summary_check import imagined_as_real, minimum_as_exact, misplaced_figures
from backend.usage import Usage, usage_line

logger = logging.getLogger(__name__)

RECORDED_PATH = DATA_DIR / "agent_runs.json"
DEFAULT_GOAL = "Settle my late husband's bank accounts and deal with the loan demand."
GENERAL_GOAL = "Settle the bank accounts and deal with any loan demand."
MAX_TURNS = 20
MAX_STEPS = 30

RUNNING, WAITING, DONE, HANDED_OFF, FAILED = "running", "waiting", "done", "handed_off", "failed"
LIMITED = "limited"  # live AI is off or the budget is used up; the finished steps are kept
_STOP_WORDS = re.compile(r"\b(?:onus|burden|(?:dis)?prov(?:e|es|ed|en|ing))\b", re.IGNORECASE)

SYSTEM = """You are the LexLegatum case agent helping a bereaved family in India.
You decide WHAT TO DO NEXT by calling tools. You never decide the law: every legal outcome comes from a tool.
- Start with get_case_overview and name only the topics the family's goal is about. Then answer that goal and nothing else:
  a question about one thing needs one or two tools. But to settle or deal with something, run every check for it: for a loan
  demand that is audit_loan, check_recovery_conduct and check_insurance. Report what each of them found. If a tool is refused as outside the goal, leave it out.
- Call independent tools together in one turn (for example all account checks); it is faster.
- Read each result before choosing the next tool. If a tool reports a problem, follow it up.
- Never assume a missing fact. If facts_not_known lists a fact your next tools need, or a tool says a fact is
  needed, call ask_family with that fact's id. The app writes the question. If the answer is "not sure", go on and say what
  the family should find out.
- If a tool says needs_human is true, call escalate_to_human at once and stop.
- Use escalate_to_human with kind outside_tools only if the goal needs something no tool can do.
- Draft letters only after the checks they depend on.
- Give a short reason with every call. When finished, reply in plain text: 4 to 6 short sentences saying what you found,
  what you prepared and what the family should do next, with dates. Use only facts from tool results. No section numbers.
- In the final text write the liability exactly as the tool does. ₹0 may appear only inside the exact words
  "₹0 from own assets, capped at the estate", also in a "what if" answer. Where a tool says "at least" before
  an amount, keep "at least": it is a minimum, not the full amount. Say "not leviable", never "void", and do not discuss
  fraud, misstatement or who must show what on the insurance. If there is insurance cover, say the insurance card has the
  details; if there is none, say only that there is no cover.
- Contact during bereavement is "to be avoided" under the rules. Never call it a breach, violation or illegal.
- what_if imagines one different fact. Always write its results with "if" and "would", and never as the family's real result.
- Do not ask the family to do something a tool shows is already done, such as filing complete documents.
"""


def _schema(**properties: types.Schema) -> types.Schema:
    """Object schema; every tool also takes a short reason."""
    props = {**properties, "reason": types.Schema(type="STRING", description="Why this step, in under 15 words")}
    return types.Schema(type="OBJECT", properties=props, required=list(props))


_ACCOUNT = types.Schema(type="STRING", description="Account id from the overview")
_TOOLS: dict[str, tuple[str, types.Schema]] = {
    "get_case_overview": ("Who died, the heirs, accounts, loan, and facts not yet known. Call again to change the topics.",
                          _schema(topics=types.Schema(
                              type="ARRAY", items=types.Schema(type="STRING", enum=list(agent_goal.TOPICS)),
                              description="Only what the goal is about. " + "; ".join(
                                  f"{k}: {v}" for k, v in agent_goal.TOPICS.items())))),
    "check_identity": ("Compare the bank's records with the deceased's identity.", _schema()),
    "route_account": ("Which legal procedure applies to one account.", _schema(account_id=_ACCOUNT)),
    "check_demands": ("Whether the bank's document demands on an account are lawful.", _schema(account_id=_ACCOUNT)),
    "check_deadline": ("Whether the bank is late on an account and what it owes.", _schema(account_id=_ACCOUNT)),
    "heir_shares": ("Who inherits and in what shares.", _schema()),
    "audit_loan": ("What the family owes on the loan demand, charge by charge.", _schema()),
    "check_recovery_conduct": ("Whether the lender's calls, visits and threats broke the rules, or came during bereavement.", _schema()),
    "check_insurance": ("Credit-life cover on the loan and the claim timeline.", _schema()),
    "ombudsman_dates": ("When the family can go to the RBI Ombudsman.", _schema()),
    "check_readiness": ("Claim readiness score before and after the letters.", _schema()),
    "lookup_law": ("Find the source of a citation id returned by another tool.",
                   _schema(citation_id=types.Schema(type="STRING"))),
    "what_if": ("How the results would change if one fact were different. The case itself does not change.",
                _schema(change=types.Schema(type="STRING", description="A key from what_if_changes in the overview"))),
    "draft_letters": ("Prepare the letters this goal needs.", _schema()),
    "ask_family": ("Ask the family for a missing fact. Pauses until they answer.",
                   _schema(fact=types.Schema(type="STRING", description="An id from facts_not_known, copied exactly"))),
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
    bank_rate: Decimal | None  # None: the dated table decides
    corpus: dict[str, Citation]
    goal: str = DEFAULT_GOAL
    status: str = RUNNING
    steps: list[Step] = field(default_factory=list)
    question: str = ""  # the question the family is looking at
    final: str = ""
    final_checked: bool = False
    rejected: str = ""  # a summary that failed the safety check, and why; kept for the evaluation, never shown or logged
    rejected_why: list[str] = field(default_factory=list)
    answers: dict[str, str] = field(default_factory=dict)  # the family's answers, by fact
    topics: frozenset[str] = frozenset()  # what the goal covers; empty means no limit
    notes: list[str] = field(default_factory=list)  # what to find out, and what the goal left out
    imagined: list[RuleResult] = field(default_factory=list)  # results of what_if, never the family's own
    blocked: str = ""  # why live AI stopped, in words for the family
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])  # links the log lines of one run
    model: str = ""
    needs_human: str = ""
    turns: int = 0
    contents: list[types.Content] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    pending: list[types.Part] = field(default_factory=list)
    asking: list[tuple[types.FunctionCall, Question]] = field(default_factory=list)
    letters: list[drafts.Letter] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if not self.contents:
            self.contents = [types.Content(role="user", parts=[types.Part(text=f"Family's goal: {self.goal}")])]

    @property
    def called(self) -> set[str]:
        """Tools that have succeeded so far."""
        return {s.tool for s in self.steps if s.ok}

    def active_case(self) -> CaseFile:
        """The case with the family's answers applied."""
        return family_facts.apply(self.case, self.answers)

    def open_questions(self) -> dict[str, Question]:
        """Facts still to ask about that this goal can need."""
        wanted = agent_goal.relevant_facts(self.topics, self.case)
        return {fact: q for fact, q in family_facts.questions(self.case).items()
                if fact not in self.answers and family_facts.kind(fact) in wanted}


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


def _need_facts(run: AgentRun, kinds: set[str], account_id: str = "") -> None:
    """Refuse a tool until the family has been asked for the facts it needs."""
    missing = [q for fact, q in family_facts.questions(run.case).items() if fact not in run.answers
               and family_facts.kind(fact) in kinds
               and not (account_id and family_facts.kind(fact) in {family_facts.NOMINEE, family_facts.PAPERS}
                        and fact.partition("_")[2] != account_id)]
    if missing:
        raise ToolError("Needed first: " + " ".join(q.text for q in missing) + " Use ask_family with fact: "
                        + ", ".join(q.fact for q in missing) + ".")


def _account(run: AgentRun, account_id: str):
    for account in run.active_case().accounts:
        if account.account_id == account_id:
            return account
    raise ToolError(f"No account {account_id!r}. Accounts: {[a.account_id for a in run.case.accounts]}")


def _overview(run: AgentRun, args: dict) -> dict:
    run.topics = agent_goal.clean_topics(args.get("topics"))
    case, d = run.active_case(), run.case.deceased
    will = "not known" if family_facts.WILL in case.not_sure else case.deceased.will
    imagined = {k: c.label for k, c in what_if.changes(case).items()} if agent_goal.WHAT_IF in run.topics else {}
    return {
        "deceased": f"{d.name}, died {d.date_of_death:%d %b %Y}, {d.religion}, Will: {will}",
        "today": f"{case.as_of_date:%d %b %Y}",
        "heirs": [f"{h.name} ({h.relation}, {h.age_text})" for h in case.heirs],
        "accounts": [{"account_id": a.account_id, "bank": a.bank_name, "amount": engine.rupees(a.amount),
                      "nominee": a.nominee or ("not known" if f"{family_facts.NOMINEE}_{a.account_id}" in case.not_sure else "none"),
                      "claim_filed": a.claim is not None} for a in case.accounts],
        "loan": "; ".join(f"{x.lender} demands {engine.rupees(x.demand.total)} from {x.demand.demanded_from}"
                          for x in case.loans) or None,
        "facts_not_known": [f"{fact}: {q.text}" for fact, q in run.open_questions().items()],
        **({"what_if_changes": imagined} if imagined else {}),
    }


def _identity(run: AgentRun, args: dict) -> dict:
    results = engine.check_identities(run.case)  # no question changes an identity record
    bad = [r for r in results if r.verdict in {ds.IMPERSONATION, ds.NEEDS_REVIEW}]
    return {
        "findings": [{"account_id": a.account_id, "verdict": r.verdict, "name_score": round(r.name_score),
                      "pan_match": r.pan_match, "date_of_birth_match": r.dob_match}
                     for a, r in zip(run.case.accounts, results)],
        "needs_human": bool(bad),
    }


def _route(run: AgentRun, args: dict) -> dict:
    return _findings([engine.route_deposit(_account(run, args.get("account_id", "")), run.active_case())])


def _demands(run: AgentRun, args: dict) -> dict:
    account = _account(run, args.get("account_id", ""))
    flag = engine.flag_unlawful_demands(account, engine.route_deposit(account, run.active_case()))
    return _findings([flag]) if flag else {"findings": [], "note": "No unlawful demand found."}


def _deadline(run: AgentRun, args: dict) -> dict:
    account = _account(run, args.get("account_id", ""))
    if result := engine.settlement_deadline(account, run.case.as_of_date, run.bank_rate):
        return _findings([result])
    unknown = f"{family_facts.PAPERS}_{account.account_id}" in run.active_case().not_sure
    return {"findings": [], "note": "It is not known if the bank has every paper, so nobody can say yet if it is late."
            if unknown else "The bank does not have a complete claim yet, so its time limit has not started."}


def _shares(run: AgentRun, args: dict) -> dict:
    case = run.active_case()
    if engine.is_contested(case):
        return {"error": "Shares cannot be worked out while the case is contested.", "needs_human": True}
    if case.deceased.will == WillStatus.UNCONTESTED:
        return {"findings": [], "note": "Heir shares are governed by the uncontested Will rather than intestate "
                                        "Class I shares."}
    return _findings([engine.heir_shares(case)])


def _loans(run: AgentRun) -> list[Loan]:
    """Every loan on the case."""
    loans = run.active_case().loans
    if not loans:
        raise ToolError("There is no loan on this case.")
    return loans


def _named(loan, results: list[RuleResult | None], several: bool) -> list[RuleResult]:
    """With several loans, start each conclusion with the lender's name so they are not mixed up."""
    found = [r for r in results if r]
    if not several:
        return found
    return [r.model_copy(update={"conclusion": f"{loan.lender}: {r.conclusion}"}) for r in found]


def _audit_loan(run: AgentRun, args: dict) -> dict:
    loans, estate = _loans(run), engine.estate_value(run.case)
    results = []
    for loan in loans:
        found = [engine.heir_liability(loan, estate, len(loans) > 1), engine.flag_unlisted_charges(loan),
                 engine.credit_life_claim(loan)]
        results += _named(loan, found, len(loans) > 1)
    return _findings(results)


def _conduct(run: AgentRun, args: dict) -> dict:
    loans = _loans(run)
    results, events = [], []
    for loan in loans:
        conduct = engine.recovery_conduct(loan)
        bereavement = engine.bereavement_contact(loan, run.case.deceased.date_of_death, run.case.bereavement_until)
        results += _named(loan, [conduct, bereavement], len(loans) > 1)
        events += conduct.facts_used["events"] if conduct else []
    return {**_findings(results), "events": events} if results else {"findings": [], "note": "No breach found."}


def _insurance(run: AgentRun, args: dict) -> dict:
    several = len(_loans(run)) > 1
    loans = [loan for loan in run.case.loans if loan.credit_life]
    notes = [family_facts.cover_note(x.lender) for x in run.case.loans
             if run.answers.get(f"{family_facts.COVER}_{x.lender}") == family_facts.YES]
    if not loans:
        return {"findings": [], "note": " ".join(notes) or "No credit-life cover on this loan."}
    results = []
    for loan in loans:
        results += _named(loan, [engine.credit_life_claim(loan), engine.section45_check(
            loan.credit_life.policy_start, run.case.deceased.date_of_death)], several)
    return {**_findings([*results, engine.claim_timeline(run.case.as_of_date)]), **({"note": " ".join(notes)} if notes else {})}


def _ombudsman(run: AgentRun, args: dict) -> dict:
    return _findings(engine.grievance_results(run.case) or [engine.ombudsman_dates(run.case.as_of_date)])


def _readiness(run: AgentRun, args: dict) -> dict:
    outcome = engine.run_case(run.active_case(), run.bank_rate)
    return {"before": outcome.readiness_before, "after_letters": outcome.readiness_after, "needs_human": outcome.hitl}


def _law(run: AgentRun, args: dict) -> dict:
    entry = run.corpus.get(args.get("citation_id", ""))
    if entry is None:
        raise ToolError("That citation id is not in the corpus. Use an id returned by another tool.")
    return {"instrument": entry.instrument, "para": entry.para, "summary": entry.plain_summary,
            "source_text_held": bool(entry.verbatim_text), "citation_ids": [entry.citation_id]}


def _what_if(run: AgentRun, args: dict) -> dict:
    case = run.active_case()
    options = what_if.changes(case)
    change = options.get(str(args.get("change", "")))
    if change is None:
        raise ToolError("Unknown change. Choose one of: " + "; ".join(f"{k}: {c.label}" for k, c in options.items()))
    compared = what_if.compare(case, change, run.corpus, run.bank_rate)
    run.imagined += compared.results
    return {"if": change.label, "differences": [vars(r) for r in compared.rows], "would_need_human": compared.needs_human}


def _draft(run: AgentRun, args: dict) -> dict:
    case = run.active_case()
    missing = sorted(agent_goal.checks_before_letters(run.topics, case) - run.called)
    if missing:
        raise ToolError(f"Run these checks first: {', '.join(missing)}")
    kinds = agent_goal.letter_kinds(run.topics)
    try:
        written = drafts.build_letters(case, engine.run_case(case, run.bank_rate), run.corpus)
    except drafts.DraftingBlocked as exc:
        return {"error": str(exc), "needs_human": True}
    run.letters = [x for x in written if x.key.partition("_")[0] in kinds]
    if not run.letters:
        return {"findings": [], "note": "No letter is needed for this goal."}
    return {"letters": [x.label if x.recipient.startswith("To ") else f"{x.label} to {x.recipient}" for x in run.letters]}


_RUNNERS: dict[str, Callable[[AgentRun, dict], dict]] = {
    "get_case_overview": _overview, "check_identity": _identity, "route_account": _route, "check_demands": _demands,
    "check_deadline": _deadline, "heir_shares": _shares, "audit_loan": _audit_loan,
    "check_recovery_conduct": _conduct, "check_insurance": _insurance, "ombudsman_dates": _ombudsman,
    "check_readiness": _readiness, "lookup_law": _law, "what_if": _what_if, "draft_letters": _draft,
}


# --- One tool call ---------------------------------------------------------------

def _citations(result: dict) -> list[str]:
    found = [c for f in result.get("findings", []) for c in f.get("citation_ids", [])] + result.get("citation_ids", [])
    return list(dict.fromkeys(found))


def _overview_text(result: dict) -> str:
    """Case overview in words."""
    accounts = "; ".join(f"{a['account_id']}: {a['amount']} at {a['bank']}, nominee {a['nominee']}"
                         for a in result["accounts"])
    unknown = " ".join(f.partition(": ")[2] or f for f in result["facts_not_known"])
    parts = [f"{result['deceased']}.", f"Heirs: {', '.join(result['heirs'])}.", f"Accounts: {accounts}."]
    if result["loan"]:
        parts.append(f"Loan: {result['loan']}.")
    if unknown:
        parts.append(f"Not known yet: {unknown}")
    return " ".join(parts)


def _brief(result: dict) -> str:
    """Short text for the trace."""
    if "findings" in result:
        lines = [f.get("conclusion") or f"Account {f.get('account_id')}: {f.get('verdict')}" for f in result["findings"]]
        return " ".join([*lines, *([result["note"]] if result.get("note") else [])]) or "Nothing found."
    if "differences" in result:
        changed = [f"{d['question']} Now: {d['now']} Then: {d['then']}" for d in result["differences"]]
        return f"If {result['if']}: " + (" ".join(changed) or "nothing on this case would change.")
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
    runner, allowed = _RUNNERS.get(tool), agent_goal.allowed_tools(run.topics, run.case)
    try:
        if runner is None:
            raise ToolError(f"Unknown tool {tool!r}.")
        if allowed is not None and tool not in allowed:
            raise ToolError("Skipped: this is outside the family's goal. Leave it out and answer the goal.")
        _need_facts(run, agent_goal.facts_before(tool, run.topics), str(args.get("account_id", "")))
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


def _calls_still_actionable(run: AgentRun) -> str:
    """Recovery-call breaches the family can still complain about while the dispute goes to a human."""
    identity = engine.check_identities(run.case)
    found = [r for r in engine.still_actionable(run.case, identity) if r.rule_id == "LOAN-05"]
    if not run.needs_human or not found:
        return ""
    count = sum(len(r.outputs["breaches"]) for r in found)
    return (f" The recovery calls do not have to wait: {count} possible breach{'es' if count > 1 else ''} found. The family "
            "can complain to the lender's Grievance Redressal Officer now.")


def _hand_off(run: AgentRun, args: dict) -> dict:
    """End the run with a human hand-off."""
    if not run.needs_human and args.get("kind") != "outside_tools":
        result = {"error": "No tool has reported a need for a human. Continue, or use kind outside_tools."}
        _record(run, "escalate_to_human", args, result, ok=False)
        return result
    reason = run.needs_human or "This goal needs something outside the agent's tools."
    handoff = engine.human_handoff([reason], [], run.case.deceased.place_of_death)
    calls = _calls_still_actionable(run)
    _record(run, "escalate_to_human", args, {"findings": [{"conclusion": handoff.action_required}]}, ok=True)
    run.status, run.final, run.final_checked, run.letters = HANDED_OFF, handoff.action_required + calls, True, []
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


@lru_cache
def _fixed_size(model: str) -> int:
    """Characters of the instructions and tools, which are sent with every turn."""
    return len(_config(model).model_dump_json(exclude_none=True))


def _history_size(contents: list[types.Content]) -> int:
    """Characters of the conversation so far, which is also sent again with every turn."""
    parts = [p for c in contents for p in c.parts or []]
    data = [x for p in parts for x in (p.function_call and p.function_call.args, p.function_response and p.function_response.response) if x]
    return sum(len(p.text or "") for p in parts) + sum(len(json.dumps(x, ensure_ascii=False, default=str)) for x in data)


def _ask_model(run: AgentRun, client: genai.Client, settings: Settings) -> types.Content | None:
    """Next model turn: main model twice (once if it does not exist), then the fallback. None if all fail.

    Raises limits.LiveAIBlocked if the next call may not be made.
    """
    for model, attempts in [(settings.gemini_model, 2), (settings.gemini_fallback_model, 1)]:
        for _ in range(attempts):
            hold = limits.reserve(settings, model, _fixed_size(model) + _history_size(run.contents))
            try:
                reply = client.models.generate_content(model=model, contents=run.contents, config=_config(model))
            except Exception as exc:  # network, quota and API errors
                hold.failed(exc)
                run.usage.failed_calls += 1
                logger.warning("Agent: %s failed (%s)", model, type(exc).__name__)
                if getattr(exc, "code", None) == 404:
                    break
                continue
            hold.settle(getattr(reply, "usage_metadata", None))
            try:
                run.usage.add(model, getattr(reply, "usage_metadata", None), date.today())
                content = reply.candidates[0].content
                if content and content.parts:
                    run.model = model
                    return content
            except Exception as exc:  # a reply without content
                run.usage.failed_calls += 1
                logger.warning("Agent: %s gave no usable reply (%s)", model, type(exc).__name__)
    return None


def _fallback_final(run: AgentRun) -> str:
    """Plain summary from engine conclusions, used when the model's text fails a check."""
    main = ("audit_loan", "check_deadline", "check_demands", "ombudsman_dates", "what_if", "draft_letters")
    rest = ("heir_shares", "route_account", "check_recovery_conduct", "check_insurance", "check_identity")
    for tools in (main, rest):
        found = " ".join(dict.fromkeys(s.result for s in run.steps if s.ok and s.tool in tools))
        if found:
            return found
    return "The checks are complete."


# RBI says contact in bereavement is to be avoided; calling it a breach overstates the rule.
_OVERSTATED = re.compile(r"[^.]*\bbereavement\b[^.]*", re.IGNORECASE)
_BREACH_WORDS = re.compile(r"violat|breach|illegal|unlawful|prohibit|banned", re.IGNORECASE)


def facts_without_what_if(run: AgentRun) -> str:
    """Everything the agent has seen that is really on the case."""
    return "\n".join(x for x in run.observations if not x.startswith('{"if"'))


def final_problems(text: str, run: AgentRun) -> list[str]:
    """Why a summary cannot be shown: the same checks as explanations, plus the agent's own wording rules and a check that
    each figure is used for the right thing. Empty means it is safe."""
    facts = "\n".join(run.observations + [run.goal])
    results = engine.run_case(run.active_case(), run.bank_rate).results
    checks = {
        "no text": bool(text.strip()),
        "a number that no tool gave": llm.numbers_ok(text, facts),
        "forbidden wording, or ₹0 without its limit": llm.wording_ok(text),
        "₹0 where the rules engine did not say it": llm.zero_ok(text, facts),
        "an unknown citation": llm.text_citations_ok(text, run.corpus),
        "words about who must prove what": not _STOP_WORDS.search(text),
        "bereavement called a breach": not any(_BREACH_WORDS.search(x) for x in _OVERSTATED.findall(text)),
        "a figure used for the wrong thing": not misplaced_figures(text, results + run.imagined),
        "a minimum written as the full amount": not minimum_as_exact(text, results + run.imagined),
        "a what-if figure written as real": not imagined_as_real(text, facts_without_what_if(run), run.imagined),
    }
    return [name for name, passed in checks.items() if not passed]


def _notes(run: AgentRun) -> list[str]:
    """What the family still has to find out, and what this goal left out. Written by code, never by the model."""
    wanted = agent_goal.relevant_facts(run.topics, run.case)
    asked = [f for f in run.case.not_sure if f in run.answers or run.topics and family_facts.kind(f) in wanted]
    shown = run.case.model_copy(update={"not_sure": asked})
    done = {(s.tool, str(s.args.get("account_id", ""))) for s in run.steps if s.ok}
    return [*family_facts.open_points(shown, run.answers), *agent_goal.skipped_checks(run.topics, run.active_case(), done),
            *agent_goal.not_looked_at(run.topics, run.case)]


def _finish(run: AgentRun, text: str) -> None:
    """Close the run; an unresolved human stop always wins over the model's text."""
    if run.needs_human:
        _hand_off(run, {"kind": "engine_stop", "reason": "Engine stop enforced"})
        return
    run.rejected_why = final_problems(text, run)
    run.final_checked = not run.rejected_why
    if run.rejected_why:
        run.rejected = text
        logger.warning("Agent summary not used: %s", ", ".join(run.rejected_why))
    run.final = text if run.final_checked else _fallback_final(run)
    run.notes, run.status = _notes(run), DONE


def _reply(call: types.FunctionCall, result: dict) -> types.Part:
    return types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=result))


def _ask(run: AgentRun, call: types.FunctionCall) -> types.Part | None:
    """Put a question to the family. Returns a refusal if the fact is known, unknown to the case or off the goal."""
    fact = str((call.args or {}).get("fact", ""))
    question = run.open_questions().get(fact)
    if question is None or any(q.fact == fact for _, q in run.asking):
        waiting = ", ".join(run.open_questions()) or "none"
        result = {"error": f"That fact is already known or is not needed for this goal. Facts you can ask for: {waiting}."}
        _record(run, "ask_family", dict(call.args or {}), result, ok=False)
        return _reply(call, result)
    run.asking.append((call, question))
    _record(run, "ask_family", dict(call.args or {}), {"note": question.text, "findings": []}, ok=True)
    return None


def _handle_calls(run: AgentRun, calls: list[types.FunctionCall]) -> None:
    """Run the requested tools in order, then put any questions to the family, which pauses the run."""
    parts: list[types.Part] = []
    stopped_before = bool(run.needs_human)
    for call in [c for c in calls if c.name != "ask_family"]:
        args = dict(call.args or {})
        if run.needs_human and not stopped_before and call.name != "escalate_to_human":
            # A tool earlier in this same turn reported a stop, so the rest of the turn is not run.
            parts.append(_reply(call, {"error": "Not run: an earlier tool reported that a human is needed."}))
            continue
        parts.append(_reply(call, _hand_off(run, args) if call.name == "escalate_to_human" else _execute(run, call.name, args)))
        if run.status == HANDED_OFF:
            return
    for call in [c for c in calls if c.name == "ask_family"]:
        refused = _reply(call, {"error": "Not asked: this case needs a human."}) if run.needs_human else _ask(run, call)
        parts += [refused] if refused else []
    if run.asking:
        run.pending, run.status, run.question = parts, WAITING, run.asking[0][1].text
        return
    run.contents.append(types.Content(role="user", parts=parts))


def advance(run: AgentRun, settings: Settings, client: genai.Client | None = None,
            on_step: Callable[[int, Step], None] | None = None) -> AgentRun:
    """Run until the agent finishes, pauses for the family, hands over, fails or reaches a limit; records time and cost."""
    started = time.perf_counter()
    try:
        return _advance(run, settings, client, on_step)
    finally:
        run.usage.seconds += time.perf_counter() - started
        used = run.usage
        logger.info("Agent run %s %s: %d tokens (%d input, %d output), %d failed calls; %s", run.run_id, run.status,
                    used.input_tokens + used.output_tokens, used.input_tokens, used.output_tokens, used.failed_calls,
                    usage_line(used.as_dict()))


def _advance(run: AgentRun, settings: Settings, client: genai.Client | None,
             on_step: Callable[[int, Step], None] | None) -> AgentRun:
    """The loop itself."""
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
        try:
            content = _ask_model(run, client, settings)
        except limits.LiveAIBlocked as exc:
            if run.needs_human:  # a human stop is never lost
                _finish(run, "")
            else:
                run.status, run.blocked = LIMITED, str(exc)
            break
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


def answer(run: AgentRun, value: str) -> AgentRun:
    """Record the family's answer to the current question. The run continues once every question is answered."""
    if run.status != WAITING or not run.asking:
        return run
    call, question = run.asking[0]
    words = question.label(value)  # ValueError if it is not an answer to this question
    run.asking.pop(0)
    run.answers[question.fact] = value
    reply = {"fact": question.fact, "question": question.text, "answer": words}
    run.pending.append(_reply(call, reply))
    run.observations.append(json.dumps(reply, ensure_ascii=False))
    run.steps.append(Step("family_answer", {"fact": question.fact}, "", reply["answer"]))
    if run.asking:
        run.question = run.asking[0][1].text
        return run
    run.contents.append(types.Content(role="user", parts=run.pending))
    run.pending, run.status = [], RUNNING
    return run


# --- Recorded runs (Demo mode) ----------------------------------------------------

def to_record(run: AgentRun) -> dict:
    """A finished run as plain data. `co_borrower` picks the right recording for the family's answer in Demo mode."""
    signed = {family_facts.YES: True, family_facts.NO: False}.get(run.answers.get(family_facts.SIGNED))
    return {"case_id": run.case.case_id, "goal": run.goal, "model": run.model, "status": run.status,
            "question": run.question, "answers": run.answers, "co_borrower": signed, "topics": sorted(run.topics),
            "final": run.final, "final_checked": run.final_checked, "notes": run.notes, "usage": run.usage.as_dict(), "steps": [vars(s) for s in run.steps]}


def load_recorded(path: Path = RECORDED_PATH) -> list[dict]:
    """Recorded runs; empty if missing or broken."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("No recorded agent runs: %s", type(exc).__name__)
        return []
