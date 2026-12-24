"""Apply for real: open the posting in Chrome, read the form, let the ApplyAgent
decide every field, fill it, and stop where a person is needed.

    runner = BrowserApplier(jobfit, profile, cv_en="CV_EN.pdf", cv_it="CV_IT.pdf")
    with runner:
        result = runner.apply(url, ad_text, company="Acme", submit=False)

Rules that hold whatever the page says:
- A form that *requires* a protected question (nationality, birth date...) is not
  filled at all: the job is skipped and the reason logged.
- CAPTCHA, login, e-mailed code: stop, keep nothing, report "needs you".
- Submit only when `submit=True` AND every required field has a sourced answer.
  The default is a dry run that fills and stops.
Every run appends one JSON line to the log: url, status, and for each field the
action, value and source, so any answer can be traced afterwards.

Field reading is adapted from jobpilot (the same author's autopilot), which was
tested on Greenhouse, Lever, Ashby, Workable and LinkedIn forms.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self

from .apply import ApplyAgent, Decision, FormField, Profile
from .pipeline import JobFit

log = logging.getLogger(__name__)

Status = Literal["applied", "filled", "needs_you", "skipped", "failed"]
SUBMITTING = "submit pressed"

CAPTCHA_FRAME = re.compile(r"recaptcha|hcaptcha|turnstile|challenges\.cloudflare|arkoselabs|funcaptcha", re.IGNORECASE)
CAPTCHA_TEXT = re.compile(r"verify (that )?you are (a )?human|are you a robot|i'?m not a robot|checking your browser", re.IGNORECASE)
LOGIN_TEXT = re.compile(r"sign in to (apply|continue)|log ?in to apply|create an account to apply|"
                        r"enter the code (we|that was) sent|verification code|codice di verifica", re.IGNORECASE)
CLOSED_TEXT = re.compile(r"no longer (accepting|available|open)|position (has been )?(filled|closed)|"
                         r"job (is )?(closed|expired|not found)|this job (posting )?has expired|page not found", re.IGNORECASE)
SUCCESS_TEXT = re.compile(r"thank(s| you) for (your )?(applying|application|interest)|application (has been )?"
                          r"(received|submitted|sent)|we('ve| have) received your application|candidatura (inviata|ricevuta)",
                          re.IGNORECASE)
APPLY_BUTTON = re.compile(r"^\s*(apply( now| for this (job|position|role)| here)?|i'?m interested|candidati( ora)?|postuler)\s*$",
                          re.IGNORECASE)
SUBMIT_BUTTON = re.compile(r"^\s*(submit( application)?|send( application)?|apply( now)?|invia( candidatura)?|candidati)\s*$",
                           re.IGNORECASE)
CONSENT = re.compile(r"privacy|gdpr|consent|i agree|i accept|acconsento|accetto|trattamento dei dati|data protection|"
                     r"i have read", re.IGNORECASE)
# Extra permissions beyond this application (talent pool, demographics, marketing): never ticked.
EXTRA_CONSENT = re.compile(r"demographic|future (job )?opportunit|other (roles|positions|openings)|talent (pool|community)|"
                           r"marketing|newsletter|stay in touch|keep me (updated|informed)", re.IGNORECASE)
AGREE = re.compile(r"^(yes|i agree|i accept|i confirm|i acknowledge|i have read|acconsento|accetto|si|sì)\b",
                   re.IGNORECASE)
COVER_FILE = re.compile(r"cover|motivation|lettera", re.IGNORECASE)
ITALIAN = re.compile(r"\b(il|della|per|con|che|sviluppatore|esperienza|lavoro|requisiti|conoscenza)\b", re.IGNORECASE)

# Every visible control with its human label; marks each with data-jf=<id>.
COLLECT_JS = r"""
() => {
  const vis = el => {
    if (el.type === 'file') return true;
    const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
  };
  const clean = t => (t || '').replace(/\s+/g, ' ').replace(/[*✱]/g, '').trim();
  const labelOf = el => {
    // Lever custom questions: the question sits in .application-label, the input only says
    // "Type your response" or has a generated name like cards[...][field3].
    const lq = el.closest('.application-question');
    const ll = lq && lq.querySelector('.application-label');
    if (ll && clean(ll.innerText)) return clean(ll.innerText);
    if (el.getAttribute('aria-label')) return clean(el.getAttribute('aria-label'));
    const by = el.getAttribute('aria-labelledby');
    if (by) { const t = by.split(' ').map(id => document.getElementById(id)?.innerText).join(' '); if (clean(t)) return clean(t); }
    if (el.id) { const l = document.querySelector(`label[for="${CSS.escape(el.id)}"]`); if (l) return clean(l.innerText); }
    const wrap = el.closest('label'); if (wrap) return clean(wrap.innerText);
    const box = el.closest('.field, .form-group, .application-question, .question, [class*="field"], [class*="Field"], li, fieldset');
    if (box) { const l = box.querySelector('label, legend, .label, [class*="label"], [class*="Label"]'); if (l) return clean(l.innerText); }
    return clean(el.placeholder || el.name || el.id);
  };
  const out = []; const radios = {}; let n = 0;
  for (const el of document.querySelectorAll('input, select, textarea')) {
    const type = (el.type || el.tagName).toLowerCase();
    if (['hidden', 'submit', 'button', 'reset', 'image', 'search'].includes(type)) continue;
    if (!vis(el) || el.disabled || (el.readOnly && type !== 'file')) continue;
    // Greenhouse/react-select mirror inputs and invisible reCAPTCHA fields are not questions.
    if (el.getAttribute('aria-hidden') === 'true' || /recaptcha/i.test(el.name || el.id)) continue;
    if (el.tabIndex < 0 && type !== 'file' && el.getAttribute('role') !== 'combobox') continue;
    // Ashby's "autofill from resume" box would overwrite answers with parsed guesses.
    if (type === 'file' && /autofill/i.test((el.closest('div') && el.closest('div').parentElement || {}).innerText || '')) continue;
    const required = el.required || el.getAttribute('aria-required') === 'true' ||
      /\*/.test((el.closest('label, .field, .form-group, fieldset, li') || {}).innerText || '');
    if (type === 'radio') {
      const key = el.name || labelOf(el);
      const fs = el.closest('.application-question') || el.closest('fieldset, [role="radiogroup"], .field, .form-group, li');
      const q = fs ? clean((fs.querySelector('.application-label, legend, label, .label') || fs).innerText.split('\n')[0]) : key;
      if (!radios[key]) { radios[key] = { id: 'r' + (n++), label: q, kind: 'radio', options: [], required }; out.push(radios[key]); }
      const opt = clean((el.closest('label') || document.querySelector(`label[for="${CSS.escape(el.id || '_')}"]`) || {}).innerText || el.value);
      radios[key].options.push(opt);
      el.setAttribute('data-jf', radios[key].id + ':' + opt);
      continue;
    }
    const id = 'f' + (n++);
    el.setAttribute('data-jf', id);
    let label = labelOf(el);
    if (type === 'file') {
      const key = `${el.id} ${el.name}`;
      if (/cover/i.test(key)) label = 'Cover Letter';
      else if (/resume|cv\b|curriculum/i.test(key)) label = 'Resume/CV';
      else if (!label || /^(attach|upload|browse|dropbox|google drive)/i.test(label)) {
        let up = el.parentElement;
        for (let i = 0; i < 5 && up; i++, up = up.parentElement) {
          const l = up.querySelector('label, legend, [class*="label"]');
          if (l && !/^(attach|upload|browse)/i.test(clean(l.innerText))) { label = clean(l.innerText); break; }
        }
      }
    }
    const kind = el.getAttribute('role') === 'combobox' && el.tagName !== 'SELECT' ? 'combobox'
      : type === 'select-one' ? 'select' : type;
    const item = { id, label, kind, options: [], required,
                   value: el.type === 'checkbox' ? String(el.checked) : (el.value || '') };
    if (el.tagName === 'SELECT') item.options = [...el.options].map(o => clean(o.text)).filter(t => t && !/^(select|choose|seleziona|--)/i.test(t));
    out.push(item);
  }
  return out;
}
"""

KIND_TO_TYPE = {"combobox": "select", "text": "text", "email": "email", "tel": "tel", "url": "url", "number": "number",
                "textarea": "textarea", "select": "select", "radio": "select", "checkbox": "checkbox",
                "file": "file"}


@dataclass
class ApplyResult:
    url: str
    status: Status
    reason: str = ""
    company: str = ""
    title: str = ""
    verdict: str = ""
    score: float = 0
    decisions: list[dict[str, Any]] = field(default_factory=list)
    needs_you: list[str] = field(default_factory=list)
    at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False)


# Where someone comes from: a job whose form insists on it is skipped. Other protected
# questions (pronouns, gender...) are never filled either, but a required one only leaves the
# application waiting for the person, who decides whether to answer.
ORIGIN = re.compile(
    r"nationalit|citizenship|cittadinanza|nazionalit|passport|country of (birth|origin)|place of birth|"
    r"luogo di nascita|date of birth|birth ?date|data di nascita|\bage\b|ethnic|\brac(e|ial)\b(?!\s+condition)|religio",
    re.IGNORECASE,
)


def required_protected(fields: list[dict[str, Any]]) -> list[str]:
    """Labels of required questions about origin (nationality, citizenship, birth date...)."""
    return [f["label"] for f in fields if f["required"] and ORIGIN.search(f["label"] or "")]


class BrowserApplier:
    def __init__(self, jobfit: JobFit, profile: Profile, cv_en: str | Path, cv_it: str | Path | None = None,
                 log_path: str | Path = "applications.jsonl", headless: bool = True,
                 executable_path: str | None = None, user_data_dir: str | Path | None = None) -> None:
        self.jf, self.profile = jobfit, profile
        self.agent = ApplyAgent(jobfit, profile)
        self.cv_en, self.cv_it = Path(cv_en), Path(cv_it) if cv_it else None
        self.log_path = Path(log_path)
        self.headless, self.executable_path, self.user_data_dir = headless, executable_path, user_data_dir
        self._pw = self._browser = self.ctx = None

    # ---- lifecycle ----
    def __enter__(self) -> Self:
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        kw: dict[str, Any] = {"headless": self.headless, "viewport": {"width": 1280, "height": 900}}
        if self.executable_path:
            kw["executable_path"] = self.executable_path
        else:
            kw["channel"] = "chrome"
        if self.user_data_dir:  # keeps logins between runs
            self.ctx = self._pw.chromium.launch_persistent_context(str(self.user_data_dir), **kw)
        else:
            self._browser = self._pw.chromium.launch(**{k: v for k, v in kw.items() if k != "viewport"})
            self.ctx = self._browser.new_context(viewport=kw["viewport"])
        return self

    def __exit__(self, *exc) -> None:
        for obj in (self.ctx, self._browser):
            if obj:
                obj.close()
        if self._pw:
            self._pw.stop()

    # ---- one job ----
    def apply(self, url: str, ad: str, company: str = "", submit: bool = False, location: str = "") -> ApplyResult:
        report = self.jf.analyze(ad, with_letter=True)
        self.agent.job_location = location
        result = ApplyResult(url=url, status="failed", company=company, title=report.title,
                             verdict=report.verdict, score=report.score)
        page = self.ctx.new_page()
        try:
            self._run(page, url, ad, report, result, submit)
        except Exception as e:  # noqa: BLE001 - one broken site must not stop a batch
            if result.reason == SUBMITTING:
                # The application may have gone out: never "failed" (failed jobs are retried), a person checks.
                result.status, result.reason = "needs_you", f"error after pressing submit: {str(e)[:150]}"
                result.needs_you.append(f"Check whether it was sent: {url}")
            else:
                result.status, result.reason = "failed", f"{e.__class__.__name__}: {str(e)[:200]}"
        finally:
            page.close()
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(result.to_json() + "\n")
        return result

    def _run(self, page, url: str, ad: str, report, result: ApplyResult, submit: bool) -> None:
        page.goto(url, wait_until="domcontentloaded", timeout=45000)
        page.wait_for_timeout(1500)
        for _ in range(3):
            if self._blocked(page, result):
                return
            fields = self._collect(page)
            if self._looks_like_form(fields):
                break
            if not self._click_apply(page):
                result.status, result.reason = "needs_you", "no application form found"
                result.needs_you = [f"Apply manually: {page.url}"]
                return
        else:
            result.status, result.reason = "needs_you", "could not reach the form"
            return

        # Rule: a form that requires a protected answer is skipped entirely.
        if protected := required_protected(fields):
            result.status = "skipped"
            result.reason = f"Form requires a protected question ({protected[0]}). Skipped by rule."
            return

        cv = self._cv_for(ad)
        for f in fields:
            d = self._decide(f, report, cv)
            result.decisions.append({"label": f["label"], "required": f["required"], "action": d.action,
                                     "value": d.value[:300], "source": d.source, "reason": d.reason})
            if d.action in ("fill", "attach"):
                try:
                    self._set(page, f, d)
                except Exception as e:  # noqa: BLE001 - any widget error means a person must do it
                    d.action, d.reason = "ask", f"could not fill: {str(e)[:80]}"
                    result.decisions[-1].update(action="ask", reason=d.reason)
            if d.action in ("ask", "refuse") and f["required"]:
                result.needs_you.append(f"{f['label']}: {d.reason}")

        if self._blocked(page, result):
            return
        if result.needs_you:
            result.status, result.reason = "needs_you", "required questions need a person"
            return
        if not submit:
            result.status, result.reason = "filled", "dry run: every required field filled, not submitted"
            return
        self._submit(page, result)

    # ---- decisions ----
    def _decide(self, f: dict[str, Any], report, cv: Path) -> Decision:
        label, kind = f["label"] or "(no label)", f["kind"]
        if CONSENT.search(label) and kind in ("checkbox", "radio", "select", "combobox"):
            if EXTRA_CONSENT.search(label) and not f["required"]:
                return Decision(field_id=f["id"], label=label, action="refuse",
                                reason="Optional extra permission (talent pool, demographics, marketing): left unticked.")
            if kind == "checkbox":
                return Decision(field_id=f["id"], label=label, action="fill", value="true",
                                source="rule: privacy consent for this application")
            agree = next((o for o in f.get("options", []) if AGREE.search(o)), None)
            if agree is None and kind == "combobox":
                agree = "I acknowledge" if re.search(r"acknowledge", label, re.IGNORECASE) else "Yes"
            if agree:
                return Decision(field_id=f["id"], label=label, action="fill", value=agree,
                                source="rule: privacy consent for this application")
        if kind == "file":
            if COVER_FILE.search(label):
                return Decision(field_id=f["id"], label=label, action="ask",
                                reason="Wants a cover letter file; the letter text is in the log.")
            if not cv.exists():
                return Decision(field_id=f["id"], label=label, action="ask", reason=f"CV file not found: {cv}")
            return Decision(field_id=f["id"], label=label, action="attach", value=str(cv), source=f"CV file {cv.name}")
        ff = FormField(id=f["id"], label=label, type=KIND_TO_TYPE.get(kind, "text"),
                       options=f.get("options", []), required=f["required"])
        return self.agent.decide(ff, report)

    def _cv_for(self, ad: str) -> Path:
        italian = len(ITALIAN.findall(ad[:3000])) > 12
        return self.cv_it if italian and self.cv_it and self.cv_it.exists() else self.cv_en

    # ---- page helpers ----
    def _collect(self, page) -> list[dict[str, Any]]:
        return page.evaluate(COLLECT_JS)

    @staticmethod
    def _looks_like_form(fields: list[dict[str, Any]]) -> bool:
        labels = " ".join((f["label"] or "").lower() for f in fields)
        return any(f["kind"] == "file" for f in fields) or ("email" in labels and len(fields) >= 3)

    def _click_apply(self, page) -> bool:
        for role in ("link", "button"):
            loc = page.get_by_role(role, name=APPLY_BUTTON)
            if loc.count():
                loc.first.click(timeout=5000)
                page.wait_for_timeout(2000)
                return True
        return False

    def _blocked(self, page, result: ApplyResult) -> bool:
        try:
            body = page.inner_text("body", timeout=5000)[:20000]
        except Exception:  # noqa: BLE001 - a page without a readable body is treated as empty
            body = ""
        reason = ""
        if CLOSED_TEXT.search(body) and not page.query_selector("input[type=email]"):
            result.status, result.reason = "skipped", "job closed"
            return True
        if any(CAPTCHA_FRAME.search(fr.url or "") and re.search(r"anchor|challenge|hcaptcha|turnstile", fr.url)
               and "size=invisible" not in fr.url  # invisible reCAPTCHA runs on submit without a puzzle
               for fr in page.frames) or CAPTCHA_TEXT.search(body):
            reason = "CAPTCHA or human check"
        else:
            pw = page.query_selector("input[type=password]")
            if (pw and pw.is_visible()) or LOGIN_TEXT.search(body):
                reason = "login or e-mailed code"
        if reason:
            result.status, result.reason = "needs_you", reason
            result.needs_you.append(f"{reason}: {page.url}")
            return True
        return False

    @staticmethod
    def _set(page, f: dict[str, Any], d: Decision) -> None:
        sel = f'[data-jf="{f["id"]}"]'
        kind = f["kind"]
        if kind == "file":
            page.set_input_files(sel, d.value)
        elif kind == "checkbox":
            page.check(sel, timeout=3000)
        elif kind == "select":
            page.select_option(sel, label=d.value, timeout=5000)
        elif kind == "radio":
            page.check(f'[data-jf="{f["id"]}:{d.value}"]', timeout=5000)
        elif kind == "combobox":
            # Searchable dropdowns (react-select on Greenhouse, Ashby): type, then pick the first match.
            box = page.locator(sel)
            box.click(timeout=5000)
            box.fill(d.value, timeout=5000)
            page.wait_for_timeout(600)
            if page.locator('[role="option"]').count() == 0:
                page.keyboard.press("Escape")
                raise ValueError(f"no option matches {d.value!r}")
            page.keyboard.press("Enter")
        else:
            page.fill(sel, d.value, timeout=5000)

    def _submit(self, page, result: ApplyResult) -> None:
        before = page.url
        btn = None
        for role in ("button", "link"):
            loc = page.get_by_role(role, name=SUBMIT_BUTTON)
            if loc.count():
                btn = loc.last
                break
        if btn is None:
            result.status, result.reason = "needs_you", "no submit button found"
            return
        result.reason = SUBMITTING
        btn.click(timeout=8000)
        try:
            page.wait_for_load_state("networkidle", timeout=15000)
        except Exception as e:  # noqa: BLE001 - busy pages never go idle; the text check decides
            log.debug("no network idle after submit: %s", e)
        page.wait_for_timeout(1500)
        body = page.inner_text("body")[:20000]
        if SUCCESS_TEXT.search(body) or (page.url != before and re.search(r"thank|confirm|success", page.url, re.IGNORECASE)):
            result.status, result.reason = "applied", "confirmation seen"
        elif not self._blocked(page, result):
            result.status, result.reason = "needs_you", "submitted, but no confirmation seen"
            result.needs_you.append(f"Check: {page.url}")
