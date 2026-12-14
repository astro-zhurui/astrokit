"""Editable astrokit notification mail layout; no account info here."""
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
import socket
from string import Template
import sys

__all__ = []

BEIJING_TZ = timezone(timedelta(hours=8))

# Single built-in notification template; literal body text is never expanded.
TEMPLATES = {
    "notification": (
        "程序已执行到邮件通知步骤。\n\n"
        "The program has reached this notification step."
    ),
}

HTML_TEMPLATE = Template("""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>$subject</title>
</head>
<body style="margin:0;padding:0;background:#eef2f7;">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;mso-hide:all;">
$preheader
</div>
<table role="presentation" width="100%" cellspacing="0" cellpadding="0"
 style="background:#eef2f7;">
<tr><td align="center" style="padding:28px 12px;">
<table role="presentation" width="100%" cellspacing="0" cellpadding="0"
 style="max-width:620px;background:#ffffff;border:1px solid #d8e1eb;
 border-radius:10px;border-collapse:separate;overflow:hidden;
 font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,
 'PingFang SC','Hiragino Sans GB','Microsoft YaHei',sans-serif;
 color:#1f2d3d;">
<tr><td style="height:3px;line-height:3px;font-size:0;background:#3b82c4;">
&nbsp;</td></tr>
<tr><td style="padding:20px 26px;background:#16324f;">
<table role="presentation" width="100%" cellspacing="0" cellpadding="0">
<tr>
<td valign="middle">
<div style="font-size:20px;font-weight:700;letter-spacing:0.4px;
 color:#ffffff;line-height:1.2;">astrokit</div>
<div style="margin-top:4px;font-size:12px;color:#b8cce0;line-height:1.3;">
Automated Notification &middot; 自动通知</div>
</td>
<td align="right" valign="middle">
<span style="display:inline-block;padding:4px 10px;border-radius:999px;
 background:#24476b;border:1px solid #355e87;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
 font-size:11px;color:#e6f0fa;white-space:nowrap;">$host</span>
</td>
</tr>
</table>
</td></tr>
<tr><td style="padding:24px 26px 22px;">
<h1 style="margin:0 0 16px;font-size:18px;font-weight:600;line-height:1.4;
 color:#16324f;">$title</h1>
<div style="background:#f8fafc;border:1px solid #e3eaf2;
 border-left:3px solid #2b6cb0;border-radius:6px;padding:16px 18px;
 font-size:14px;line-height:1.75;color:#1f2d3d;
 overflow-wrap:anywhere;white-space:pre-wrap;">$body</div>
</td></tr>
<tr><td style="padding:16px 26px 18px;background:#f4f7fa;
 border-top:1px solid #e2e8f0;">
<table role="presentation" width="100%" cellspacing="0" cellpadding="0"
 style="font-size:12px;line-height:1.6;color:#475569;">
<tr>
<td style="width:72px;padding:2px 0;color:#64748b;font-weight:600;">Host</td>
<td style="padding:2px 0;color:#334155;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;">$host</td>
</tr>
<tr>
<td style="width:72px;padding:2px 0;color:#64748b;font-weight:600;">
Program</td>
<td style="padding:2px 0;color:#334155;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;">
$program</td>
</tr>
<tr>
<td style="width:72px;padding:2px 0;color:#64748b;font-weight:600;">Time</td>
<td style="padding:2px 0;color:#334155;
 font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;">
$timestamp</td>
</tr>
</table>
<div style="margin-top:10px;padding-top:10px;border-top:1px solid #e2e8f0;
 font-size:11px;color:#7b8da0;">
astrokit &middot; 自动通知 / Automated notification</div>
</td></tr>
</table>
</td></tr>
</table>
</body>
</html>""")


def render_email(subject, body=None, *, template="notification", context=None):
    """Build a branded plain-text/HTML pair with safely escaped user content."""
    subject = str(subject).strip()
    if not subject or "\r" in subject or "\n" in subject:
        raise ValueError("subject must be nonempty and contain no newlines")
    title = subject.removeprefix("[astrokit]").lstrip() or "Notification"
    subject = "[astrokit] " + title

    if body is None:
        source = TEMPLATES.get(str(template))
        if source is None:
            source = Path(template).expanduser().read_text(encoding="utf-8")
        try:
            body = Template(source).substitute(context or {})
        except (KeyError, ValueError):
            raise ValueError(
                "Invalid email template or missing context variables"
            ) from None
    else:
        body = str(body)

    host = socket.gethostname()
    program = Path(sys.argv[0]).name or "Python"
    timestamp = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S %z")
    first_line = next((s.strip() for s in body.splitlines() if s.strip()), "")
    preheader = " ".join(first_line.split())[:110] or title

    text = (
        f"{title}\n"
        f"{'=' * 40}\n\n"
        f"{body}\n\n"
        f"{'-' * 40}\n"
        f"Host    : {host}\n"
        f"Program : {program}\n"
        f"Time    : {timestamp}\n"
        "Source  : astrokit (Automated notification)"
    )
    html = HTML_TEMPLATE.substitute(
        subject=escape(subject, quote=True),
        preheader=escape(preheader, quote=True),
        title=escape(title, quote=True),
        body=escape(body, quote=True),
        host=escape(host, quote=True),
        program=escape(program, quote=True),
        timestamp=escape(timestamp, quote=True),
    )
    return subject, text, html
