"""Guided form for a family's own case: five short steps, checked one at a time.

Answers live only in the session's memory while the page is open. They are copied from the widgets into one dictionary,
because Streamlit forgets a widget as soon as its step is not on screen. Nothing is written to disk or logged. To continue
later, the family downloads its answers as a file and opens that file again.
"""
from collections.abc import Callable
from datetime import date
from typing import Any

import streamlit as st

from backend import case_builder as builder, family_facts, saved_case
from backend.case_builder import YES, Built
from backend.engine import rupees
from backend.schemas import CaseFile

STORE, STEP, PREFIX = "case_answers", "case_step", "form_"
FILE, MESSAGE, OPENED = "case_file", "case_message", "case_opened"
STEP_NAMES = ["The person who died", "The family", "Bank accounts", "Loans", "Check your answers"]
_OLDEST = date(1900, 1, 1)
TRIAL_NOTICE = f"**{builder.TRIAL_TITLE}** {builder.TRIAL_TEXT}"


# --- Fields that remember their answer -------------------------------------------------------

def _store() -> dict:
    return st.session_state.setdefault(STORE, {"heirs": [1], "accounts": [], "loans": [], "next_id": 2})


def _keep(widget: Callable, label: str, key: str, start: Any = None, **options: Any) -> Any:
    """Draw a widget with its saved answer and save the new one."""
    store, name = _store(), PREFIX + key
    if name not in st.session_state and store.get(key, start) is not None:
        st.session_state[name] = store.get(key, start)
    store[key] = widget(label, key=name, **options)
    return store[key]


def _text(label: str, key: str, start: str = "", **options: Any) -> str:
    return _keep(st.text_input, label, key, start, max_chars=80, **options)


def _choice(label: str, key: str, options: dict | list, radio: bool = True, **more: Any) -> str | None:
    """Pick one answer; nothing is chosen in advance."""
    name = PREFIX + key
    for place, saved in ((st.session_state, name), (_store(), key)):
        if place.get(saved) is not None and place[saved] not in options:  # such as a family member who was renamed
            del place[saved]
    shown = options.get if isinstance(options, dict) else str
    if radio:
        return _keep(st.radio, label, key, options=list(options), index=None, format_func=shown, horizontal=True, **more)
    return _keep(st.selectbox, label, key, options=list(options), index=None, format_func=shown, placeholder="Choose", **more)


def _day(label: str, key: str, today: date, **options: Any) -> date | None:
    return _keep(st.date_input, label, key, value=None, min_value=_OLDEST, max_value=today, format="DD/MM/YYYY", **options)


def _money(label: str, key: str, minimum: int = 1, **options: Any) -> int | None:
    value = _keep(st.number_input, label, key, value=None, min_value=minimum, step=1, format="%d", placeholder="In rupees",
                  **options)
    if value:
        st.caption(rupees(value))
    return value


def _add(list_key: str) -> None:
    store = _store()
    store.setdefault(list_key, []).append(store["next_id"])
    store["next_id"] += 1


def _remove(list_key: str, row: int) -> None:
    _store()[list_key].remove(row)


def _rows(list_key: str) -> list[int]:
    return _store().setdefault(list_key, [])


def _add_button(label: str, list_key: str) -> None:
    st.button(label, key=f"add_{list_key}", on_click=_add, args=(list_key,), icon=":material/add:")


def _remove_button(label: str, list_key: str, row: int) -> None:
    st.button(label, key=f"remove_{list_key}_{row}", on_click=_remove, args=(list_key, row), icon=":material/delete:")


# --- The steps ---------------------------------------------------------------------------------

def _person(today: date) -> None:
    _text("Full name", "name", help="As on the death certificate.")
    left, right = st.columns(2)
    with left:
        _day("Date of birth", "dob", today)
        _choice("Religion", "religion", builder.RELIGIONS, radio=False, help="Inheritance law in India depends on it.")
    with right:
        _day("Date of death", "died", today)
        _text("District where the person died (optional)", "place", help="Used to name your free legal aid office.")
    _choice("Gender", "gender", builder.GENDERS)
    _choice("Did the person leave a Will?", "will", builder.WILLS)
    st.caption("You do not need to enter the PAN anywhere. Letters leave a gap for it.")


def _names() -> list[str]:
    """Names typed so far, without blanks or repeats."""
    return list(dict.fromkeys(n for row in _rows("heirs") if (n := builder.clean(_store().get(f"heir{row}_name")))))


def _family() -> None:
    st.caption("List every living wife or husband, son, daughter, mother and father. Also list the children and widow of a son "
               "or daughter who died earlier.")
    for number, row in enumerate(_rows("heirs"), start=1):
        with st.container(border=True):
            name, relation, age = st.columns([3, 3, 1])
            with name:
                _text(f"Name of family member {number}", f"heir{row}_name")
            with relation:
                _choice("Relation to the person who died", f"heir{row}_relation", builder.RELATIONS, radio=False)
            with age:
                years = _keep(st.number_input, "Age", f"heir{row}_age", value=None, min_value=0, max_value=120, step=1,
                              help="Leave blank if you do not know it.")
            if years is None:
                _choice("If you do not know the age: is this person 18 or older?", f"heir{row}_adult", builder.YES_NO_UNSURE)
            if len(_rows("heirs")) > 1:
                _remove_button("Remove", "heirs", row)
    _add_button("Add a family member", "heirs")
    if _names():
        _choice("Who will sign the letters?", "applicant", _names(), radio=False)
    _choice("Does anyone disagree about who gets the money?", "dispute", builder.YES_NO)
    _keep(st.checkbox, "Every close relative described above is listed", "all_listed", False)


def _account(row: int, today: date) -> None:
    key = f"account{row}_"
    left, right = st.columns(2)
    with left:
        _text("Bank", key + "bank")
        _money("Balance", key + "amount", help="Add savings and fixed deposits at the same number, or list them separately.")
    with right:
        _choice("Type of bank", key + "type", builder.BANK_TYPES, radio=False)
        _text("Name on the bank's record", key + "name_on_record", _store().get("name") or "",
              help="Exactly as in the passbook, even if the spelling is different.")
    _choice("Do the PAN and date of birth on the bank's record match the person's papers?", key + "records_match",
            builder.YES_NO_UNSURE)
    if _choice("Is there a nominee?", key + "has_nominee", builder.YES_NO_UNSURE) == YES:
        _text("Nominee's name", key + "nominee")
    stage = _choice("How far is the claim?", key + "stage", builder.STAGES, radio=False)
    if stage in {"complete", "paid"}:
        _day("When did the bank have all the papers?", key + "complete_on", today)
    if stage in {"complete", "paid", builder.UNSURE}:
        _choice("Has the family caused any delay since giving the papers?", key + "our_delay", builder.YES_NO)
    if stage == "paid":
        _day("When did the bank pay?", key + "paid_on", today)
    _keep(st.multiselect, "Did the bank ask for any of these?", key + "demands", options=list(builder.DEMANDS),
          format_func=builder.DEMANDS.get, placeholder="Choose any that apply")
    if _choice("Have you complained to this bank in writing?", key + "complained", builder.YES_NO) == YES:
        _day("Date of the complaint", key + "complained_on", today)
    _remove_button("Remove this account", "accounts", row)


def _accounts(today: date) -> None:
    st.caption("Only accounts in the person's name alone. Leave out joint accounts, post office accounts, PPF and the Senior "
               "Citizen Savings Scheme: they follow other rules, which this app does not cover.")
    for number, row in enumerate(_rows("accounts")):
        with st.expander(f"Account {builder.account_id(number)}", expanded=True):
            _account(row, today)
    _add_button("Add a bank account", "accounts")
    if not _rows("accounts"):
        st.caption("No bank account? Go to the next step.")


def _charges(key: str) -> None:
    for number, row in enumerate(_rows(key + "charges"), start=1):
        with st.container(border=True):
            left, right = st.columns(2)
            with left:
                _text(f"Name of charge {number}", f"{key}charge{row}_label")
            with right:
                _money("Amount", f"{key}charge{row}_amount")
            _choice("Is it in the Key Facts Statement, or did the borrower agree to it separately?", f"{key}charge{row}_in_kfs",
                    builder.YES_NO_UNSURE, help="The Key Facts Statement is the summary of costs given with the loan.")
            _remove_button("Remove this charge", key + "charges", row)
    _add_button("Add a fee or charge", key + "charges")


def _demand(key: str, today: date) -> None:
    left, right = st.columns(2)
    with left:
        _day("Date of the demand", key + "notice_on", today)
    with right:
        _money("Total demanded", key + "total")
    if _choice("Does the demand show how the total is made up?", key + "has_parts", builder.YES_NO) == YES:
        left, right = st.columns(2)
        with left:
            _money("Principal (the loan amount still unpaid)", key + "principal", 0)
        with right:
            _money("Interest", key + "interest", 0)
        _charges(key)


def _events(key: str, today: date) -> None:
    st.markdown("**Calls, visits and threats after the death**")
    for row in _rows(key + "events"):
        with st.container(border=True):
            what, day, clock = st.columns([3, 2, 2])
            with what:
                kind = _choice("What happened?", f"{key}event{row}_kind", builder.EVENTS, radio=False)
            with day:
                _day("Date", f"{key}event{row}_on", today)
            if kind in {"CALL", "VISIT"}:
                with clock:
                    _keep(st.time_input, "Time (optional)", f"{key}event{row}_at", value=None, step=300)
            _remove_button("Remove", key + "events", row)
    _add_button("Add a call, visit or threat", key + "events")


def _loan(row: int, today: date) -> None:
    key = f"loan{row}_"
    left, right = st.columns(2)
    with left:
        _text("Lender", key + "lender")
        _day("Date the loan was taken", key + "taken_on", today)
    with right:
        _money("Original loan amount", key + "amount")
        if _names():
            _choice("Who is the lender asking to pay?", key + "person", _names(), radio=False)
    _choice("Did that person sign the loan, as co-borrower or guarantor?", key + "signed", builder.YES_NO_UNSURE)
    _demand(key, today)
    if _choice("Does the loan have life insurance (loan cover)?", key + "cover", builder.YES_NO_UNSURE) == YES:
        insurer, policy, start = st.columns(3)
        with insurer:
            _text("Insurer", key + "insurer")
        with policy:
            _text("Policy number", key + "policy_number")
        with start:
            _day("Policy start date", key + "policy_start", today)
    _events(key, today)
    if _choice("Have you complained to this lender in writing?", key + "complained", builder.YES_NO) == YES:
        _day("Date of the complaint", key + "complained_on", today)
    _remove_button("Remove this loan", "loans", row)


def _loans(today: date) -> None:
    for number, row in enumerate(_rows("loans"), start=1):
        with st.expander(f"Loan {number}", expanded=True):
            _loan(row, today)
    _add_button("Add a loan", "loans")
    if not _rows("loans"):
        st.caption("No loan? Go to the next step.")


# --- From the store to the builder --------------------------------------------------------------

def _under(prefix: str) -> dict:
    return {k[len(prefix):]: v for k, v in _store().items() if k.startswith(prefix)}


def answers() -> dict:
    """The stored answers in the shape the builder expects. Removed rows are left out."""
    loans = []
    for row in _rows("loans"):
        key = f"loan{row}_"
        loans.append({**_under(key), "charges": [_under(f"{key}charge{r}_") for r in _rows(key + "charges")],
                      "events": [_under(f"{key}event{r}_") for r in _rows(key + "events")]})
    plain = ("name", "dob", "died", "place", "religion", "gender", "will", "applicant", "dispute", "all_listed")
    return {**{k: _store().get(k) for k in plain}, "heirs": [_under(f"heir{r}_") for r in _rows("heirs")],
            "accounts": [_under(f"account{r}_") for r in _rows("accounts")], "loans": loans}


def _age(heir: dict) -> str:
    if heir.get("age") is not None:
        return str(heir["age"])
    return {builder.YES: "18 or older", builder.NO: "Under 18"}.get(heir.get("adult"), "Not sure")


def _summary(given: dict) -> None:
    """Everything entered, for a last look."""
    st.markdown(f"**{builder.clean(given['name'])}**, born {given['dob']:%d %b %Y}, died {given['died']:%d %b %Y}")
    st.table([{"Family member": builder.clean(h["name"]), "Relation": builder.RELATIONS[h["relation"]], "Age": _age(h)}
              for h in given["heirs"]])
    if given["accounts"]:
        st.table([{"Account": builder.account_id(i), "Bank": builder.clean(x["bank"]), "Balance": rupees(x["amount"]),
                   "Claim": builder.STAGES[x["stage"]]} for i, x in enumerate(given["accounts"])])
    if given["loans"]:
        st.table([{"Lender": builder.clean(x["lender"]), "Demand": rupees(x["total"]), "Asked to pay": x["person"],
                   "Signed the loan": builder.YES_NO_UNSURE[x["signed"]]} for x in given["loans"]])


def _show_problems(problems: list[str]) -> None:
    st.error("Please complete or correct these points:\n\n" + "\n".join(f"- {p}" for p in problems))


def _go(step: int) -> None:
    st.session_state[STEP] = step
    st.rerun()


def save_answer(fact: str, answer: str, case: CaseFile) -> None:
    """Write an answer given to the Case Agent into the form, so it is still there when the family changes something else."""
    group, target = family_facts.kind(fact), fact.partition("_")[2]
    if group == family_facts.WILL:
        found = {"will": answer}
    elif group == family_facts.AGE:
        row = _rows("heirs")[[h.name for h in case.heirs].index(target)]
        found = {f"heir{row}_adult": answer}
    elif group == family_facts.NOMINEE:
        row = _rows("accounts")[[a.account_id for a in case.accounts].index(target)]
        named = answer != family_facts.NO_NOMINEE
        found = {f"account{row}_has_nominee": builder.YES if named else builder.NO,
                 f"account{row}_nominee": answer if named else ""}
    elif group == family_facts.PAPERS:
        row = _rows("accounts")[[a.account_id for a in case.accounts].index(target)]
        found = {f"account{row}_stage": "incomplete"} if answer == family_facts.NO else {
            f"account{row}_stage": "complete", f"account{row}_complete_on": date.fromisoformat(answer)}
    else:
        facts = [family_facts.signed_fact(case, x) if group == family_facts.SIGNED else f"{group}_{x.lender}" for x in case.loans]
        row = _rows("loans")[facts.index(fact)]
        if group == family_facts.COVER and answer == builder.YES:
            return  # the form then needs the policy details, which the family does not have yet
        found = {f"loan{row}_{'signed' if group == family_facts.SIGNED else 'cover'}": answer}
    for key, value in found.items():
        _store()[key] = value
        st.session_state.pop(PREFIX + key, None)


def clear() -> None:
    """Forget every answer."""
    for key in [k for k in st.session_state if str(k).startswith((PREFIX, "add_", "remove_", FILE))] + [STORE, STEP, MESSAGE]:
        st.session_state.pop(key, None)


# --- Save and continue later -----------------------------------------------------------------------

def _restore(saved: dict) -> dict:
    """Saved answers in the shape of the store, with new row numbers."""
    store: dict = {k: v for k, v in saved.items() if k not in ("heirs", "accounts", "loans")}
    store["next_id"] = 1

    def add_rows(list_key: str, prefix: str, rows: list[dict]) -> None:
        store[list_key] = []
        for given in rows:
            row, store["next_id"] = store["next_id"], store["next_id"] + 1
            store[list_key].append(row)
            for name, value in given.items():
                if name == "charges":
                    add_rows(f"{prefix}{row}_charges", f"{prefix}{row}_charge", value)
                elif name == "events":
                    add_rows(f"{prefix}{row}_events", f"{prefix}{row}_event", value)
                else:
                    store[f"{prefix}{row}_{name}"] = value

    add_rows("heirs", "heir", saved["heirs"] or [{}])
    add_rows("accounts", "account", saved["accounts"])
    add_rows("loans", "loan", saved["loans"])
    return store


def _file_key() -> str:
    """A new key after each opened file, so the upload box starts empty and Streamlit drops the old file."""
    return f"{FILE}_{st.session_state.get(OPENED, 0)}"


def _open_file(today: date, forget: Callable[[], None]) -> None:
    """Replace the answers with the ones in the chosen file. The present answers stay if the file cannot be read."""
    chosen = st.session_state.get(_file_key())
    if chosen is None:
        return
    try:
        saved = saved_case.load(chosen.getvalue(), today)
    except saved_case.SavedCaseError as exc:
        st.session_state[MESSAGE] = ("error", str(exc))
        return
    forget()
    st.session_state[OPENED] = st.session_state.get(OPENED, 0) + 1
    st.session_state[STORE], st.session_state[STEP] = _restore(saved.answers), saved.step
    when = f" saved on {saved.saved_on:%d %b %Y}" if saved.saved_on else ""
    st.session_state[MESSAGE] = ("warning", f"The case{when} is open, but {saved.left_out} answer(s) could not be used. Go "
                                 "back through each step and check it.") if saved.left_out else (
        "success", f"The case{when} is open. Check that the answers are still right.")


def _open_panel(today: date, forget: Callable[[], None]) -> None:
    with st.expander("Continue a case you saved before"):
        chosen = st.file_uploader("Choose your saved case file", type="json", key=_file_key(), max_upload_size=1)
        st.caption("Opening it replaces any answers already here. The file is read once and not kept.")
        st.button("Open this case", key="case_open", on_click=_open_file, args=(today, forget), disabled=chosen is None)


def save_panel(today: date, step: int | None = None) -> None:
    """Download the answers as a file. In a popover, because opening it also takes in the last thing typed."""
    with st.popover("Save and continue later", icon=":material/save:"):
        st.markdown("This downloads your answers as a file. Open the same file here later to continue.")
        st.markdown("The file has names, dates and amounts, and no password. **Keep it private**, and do not leave it on a "
                    "shared computer.")
        st.download_button("Download my case", saved_case.dump(answers(), len(builder.CHECKS) if step is None else step, today),
                           file_name=f"lexlegatum_case_{today:%Y-%m-%d}.json", mime="application/json", key="case_save",
                           on_click="ignore")


def render(today: date, forget: Callable[[], None]) -> Built | None:
    """Draw the current step. Returns the finished case when the family asks for the results.

    `forget` clears the earlier case and everything made from it, before a saved one is opened.
    """
    step = st.session_state.setdefault(STEP, 0)
    st.subheader(f"Step {step + 1} of {len(STEP_NAMES)}: {STEP_NAMES[step]}")
    st.progress((step + 1) / len(STEP_NAMES))
    st.warning(TRIAL_NOTICE)
    st.caption("Your answers are kept only while this page is open, and refreshing the page clears them. To continue another day, "
               "use \"Save and continue later\" below.")
    if MESSAGE in st.session_state:
        kind, words = st.session_state.pop(MESSAGE)
        {"error": st.error, "warning": st.warning, "success": st.success}[kind](words)
    if step == 0:
        _open_panel(today, forget)
    given = None
    if step < len(builder.CHECKS):
        [lambda: _person(today), _family, lambda: _accounts(today), lambda: _loans(today)][step]()
    else:
        given = answers()
        built = builder.build(given, today)
        if built.case is None:
            _show_problems(built.problems)
        else:
            _summary(given)
    back, forward, _, save = st.columns([1, 2, 2, 2])
    with save:
        save_panel(today, step)
    if not step:
        forward = back
    elif back.button("Back", key="case_back"):
        _go(step - 1)
    if step < len(builder.CHECKS):
        if forward.button("Next", key="case_next", type="primary"):
            problems = builder.CHECKS[step](answers(), today)
            if not problems:
                _go(step + 1)
            _show_problems(problems)
        return None
    if built.case and forward.button("Show my results", key="case_done", type="primary"):
        return built
    return None
