"""Emails: WHEN to send (one rule, tested), WHAT they say (readable in 10 seconds), and Resend behind a dry-run switch."""
import html
import logging
from typing import Protocol

import pandas as pd

logger = logging.getLogger("drift.notify")

INSUFFICIENT = "insufficient data"
RANK = {"green": 0, "amber": 1, "red": 2}
COLOR = {"green": "#1a7f37", "amber": "#b35900", "red": "#c62828", INSUFFICIENT: "#6b7280"}


def email_kind(prev, level):
    """'worse', 'recovered' or None (no email).

    green -> amber/red, amber -> red: worse.  red -> amber/green, amber -> green: recovered (or nobody knows it ended).
    Same level again: no email (it's in the digest). Insufficient on either side: no email (the store's previous level
    already skips insufficient windows). First judged window ever: an email only if it isn't green.
    """
    if level not in RANK or level == prev:
        return None
    if prev not in RANK:
        return "worse" if level != "green" else None
    return "worse" if RANK[level] > RANK[prev] else "recovered"


def top_signals(results, k=3):
    """The k worst alerting signals: red before amber, then the furthest past its amber line."""
    bad = [r for r in results if r["level"] in ("amber", "red") and r.get("alert", True)]

    def how_far(r):
        try:
            return abs(r["value"] / r["amber"])
        except (TypeError, ZeroDivisionError):
            return 0.0
    return sorted(bad, key=lambda r: (RANK[r["level"]], how_far(r)), reverse=True)[:k]


def fmt(x):
    return "-" if x is None else f"{x:.4g}"


def window_text(window):
    start, end = window
    last_day = end - pd.Timedelta(days=1)
    return f"{start:%d %b}–{last_day:%d %b %Y}"


# ---------- the messages ----------

def level_change_email(service, window, from_level, to_level, results, reasons, action, links):
    """(subject, html, text) for one level change."""
    top = top_signals(results)
    names = ", ".join(r["signal"] for r in top)
    if RANK[to_level] > RANK.get(from_level, -1):
        subject = f"[{to_level.upper()}] {service}: {names or 'level changed'} (window {window_text(window)})"
    else:
        subject = f"[{to_level.upper()}] {service} recovered from {from_level.upper()} (window {window_text(window)})"

    rows = "".join(
        f"<tr><td style='padding:4px 8px'>{html.escape(r['signal'])}</td><td style='padding:4px 8px'>{fmt(r['value'])}</td>"
        f"<td style='padding:4px 8px'>{fmt(r['amber'])}</td><td style='padding:4px 8px'>{fmt(r['red'])}</td>"
        f"<td style='padding:4px 8px;color:{COLOR[r['level']]}'>{r['level']}"
        f"{' (' + html.escape(r['reason']) + ')' if r.get('reason') else ''}</td></tr>" for r in top)
    table = ("<table style='border-collapse:collapse;font-size:14px'><tr style='background:#f3f4f6'>"
             "<th align=left style='padding:4px 8px'>signal</th><th align=left style='padding:4px 8px'>value</th>"
             "<th align=left style='padding:4px 8px'>amber</th><th align=left style='padding:4px 8px'>red</th>"
             f"<th align=left style='padding:4px 8px'>why</th></tr>{rows}</table>") if top else ""
    reason_items = "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
    link_items = " · ".join(f"<a href='{html.escape(url)}'>{html.escape(name)}</a>" for name, url in links.items() if url)
    body = (f"<div style='font-family:Arial,sans-serif;max-width:640px'>"
            f"<p><span style='background:{COLOR[to_level]};color:#fff;padding:4px 10px;border-radius:4px;"
            f"font-weight:bold'>{to_level.upper()}</span> &nbsp;<b>{html.escape(service)}</b> was "
            f"{(from_level or 'new').upper()} · window {window_text(window)}</p>{table}"
            f"<p><b>Why</b></p><ul>{reason_items or '<li>all signals back inside their lines</li>'}</ul>"
            f"<p><b>Action</b>: {html.escape(action)}</p><p>{link_items}</p></div>")

    text = [f"{service}: {(from_level or 'new').upper()} -> {to_level.upper()}  (window {window_text(window)})", ""]
    text += [f"- {r['signal']}: {fmt(r['value'])} (amber {fmt(r['amber'])}, red {fmt(r['red'])}) {r['level']}"
             for r in top]
    text += ["", "Why:"] + [f"- {r}" for r in reasons] + ["", f"Action: {action}"]
    text += [f"{name}: {url}" for name, url in links.items() if url]
    return subject, body, "\n".join(text)


def digest_email(summary):
    """summary: [{service, level, window, reasons}]. Everything current, the amber / red ones first."""
    still_bad = [s for s in summary if s["level"] in ("amber", "red")]
    subject = f"Drift digest: {len(still_bad)} of {len(summary)} services amber or red"
    order = sorted(summary, key=lambda s: -RANK.get(s["level"], -1))
    rows = "".join(f"<tr><td style='padding:4px 8px'>{html.escape(s['service'])}</td>"
                   f"<td style='padding:4px 8px;color:{COLOR.get(s['level'], '#000')}'>{s['level']}</td>"
                   f"<td style='padding:4px 8px'>{html.escape('; '.join(s['reasons'][:3]))}</td></tr>" for s in order)
    body = (f"<div style='font-family:Arial,sans-serif'><p>{subject}</p>"
            f"<table style='border-collapse:collapse;font-size:14px'>{rows}</table></div>")
    text = subject + "\n\n" + "\n".join(f"- {s['service']}: {s['level']}  {'; '.join(s['reasons'][:3])}" for s in order)
    return subject, body, text


def job_failure_email(statuses):
    failed = {k: v for k, v in statuses.items() if v != "ok"}
    subject = f"[JOB FAILED] drift job: {', '.join(failed)}"
    text = "The weekly drift job did not finish for:\n" + "\n".join(f"- {k}: {v}" for k, v in failed.items())
    text += "\n\nThe other services were checked as usual. Their results are in drift.reports."
    body = "<pre style='font-family:monospace'>" + html.escape(text) + "</pre>"
    return subject, body, text


# ---------- sending ----------

class Notifier(Protocol):
    def send(self, subject, html_body, text, key) -> str | None: ...


class ResendNotifier:
    """Sends through Resend. dry_run defaults to True: nothing leaves the machine unless asked."""

    def __init__(self, api_key, sender, to, dry_run=True):
        self.api_key = api_key
        self.sender = sender
        self.to = [a.strip() for a in to.split(",")] if isinstance(to, str) else list(to or [])
        self.dry_run = dry_run

    def send(self, subject, html_body, text, key):
        """key: also sent as Resend's idempotency key, so even a retried request can't send the email twice."""
        if self.dry_run:
            logger.info("DRY RUN email: %s", subject)
            return None
        import resend                             # only the job image needs it
        resend.api_key = self.api_key
        response = resend.Emails.send({"from": self.sender, "to": self.to, "subject": subject, "html": html_body,
                                       "text": text}, {"idempotency_key": key})
        return response["id"]                     # SendResponse is a dict with the email's id
