import mimetypes
import os
import smtplib
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Optional

# Avoid rare OpenMP runtime duplication issues in some environments.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def send_email_with_attachment(
    *,
    subject: str,
    body: str,
    filename: str | None,
    sender: str,
    password: str,
    recipient: str,
    smtp_host: str = "smtp.163.com",
    smtp_port: int = 25,
    use_starttls: bool = True,
    timeout_sec: int = 30,
) -> None:
    """Send an email, optionally with one attachment."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(body)

    if filename:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"attachment not found: {path}")
        data = path.read_bytes()
        ctype, _enc = mimetypes.guess_type(str(path))
        if ctype is None:
            maintype, subtype = "application", "octet-stream"
        else:
            maintype, subtype = ctype.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=path.name)

    with smtplib.SMTP(smtp_host, smtp_port, timeout=timeout_sec) as smtp:
        smtp.ehlo()
        if use_starttls:
            smtp.starttls()
            smtp.ehlo()
        smtp.login(sender, password)  # password is SMTP auth code/token.
        smtp.send_message(msg)
    print("[Email] sent")
    time.sleep(1)


def send_progress_email_from_env(
    *,
    subject: str,
    body: str,
    attachment: Optional[str] = None,
) -> bool:
    """Send progress email using env vars; returns False if disabled/missing config."""
    sender = os.environ.get("OWKM_EMAIL_SENDER", "").strip()
    password = os.environ.get("OWKM_EMAIL_PASSWORD", "").strip()
    recipient = os.environ.get("OWKM_EMAIL_RECIPIENT", "").strip()
    smtp_host = os.environ.get("OWKM_EMAIL_SMTP_HOST", "smtp.163.com").strip()
    smtp_port = int(os.environ.get("OWKM_EMAIL_SMTP_PORT", "25"))
    use_starttls = os.environ.get("OWKM_EMAIL_STARTTLS", "1").strip() not in ("0", "false", "False")

    if not sender or not password or not recipient:
        return False

    send_email_with_attachment(
        subject=subject,
        body=body,
        filename=attachment,
        sender=sender,
        password=password,
        recipient=recipient,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        use_starttls=use_starttls,
    )
    return True
