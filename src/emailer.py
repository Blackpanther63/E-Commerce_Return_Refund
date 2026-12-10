# ============================================================
# emailer.py
# ------------------------------------------------------------
# PURPOSE:
#   Send the customer an email with their return decision,
#   so they have PROOF (case reference, decision, reason, date).
#
# HOW IT SENDS EMAIL:
#   We use Python's built-in "smtplib" (no extra library needed).
#   SMTP is the normal way programs send email. Gmail, Outlook,
#   Zoho etc. all give you an SMTP server.
#
# SETTINGS (put these in your .env file):
#   SMTP_HOST=smtp.gmail.com
#   SMTP_PORT=587
#   SMTP_USER=yourstore@gmail.com
#   SMTP_PASSWORD=your-16-letter-app-password
#   SMTP_FROM=Return Buddy <yourstore@gmail.com>   (optional)
#
#   For Gmail, SMTP_PASSWORD is NOT your normal password.
#   Turn on 2-Step Verification, then create an "App password"
#   at https://myaccount.google.com/apppasswords and paste it here.
#
# NO SETTINGS? NO PROBLEM:
#   If SMTP is not set up, we simply skip sending and tell the app.
#   The return decision still works.
# ============================================================

import os
import smtplib                          # sends email using SMTP
from datetime import date
from email.message import EmailMessage  # helps build a proper email

from dotenv import load_dotenv

load_dotenv()   # read the SMTP_... settings from .env


def is_valid_email(email):
    """
    A simple check that the text looks like an email address.
    Not perfect, but catches common typos like "abc" or "abc@gmail".

    Rules:
      - exactly one "@"
      - something before the "@"
      - a "." somewhere after the "@", with text on both sides
      - no spaces
    """
    if email is None:
        return False
    email = email.strip()

    if " " in email or email.count("@") != 1:
        return False

    name, domain = email.split("@")
    if name == "" or "." not in domain:
        return False
    if domain.startswith(".") or domain.endswith("."):
        return False

    return True


def email_is_configured():
    """True if the SMTP settings needed to send email are in .env."""
    host = os.getenv("SMTP_HOST")
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    return bool(host and user and password)


def build_email(to_address, case_ref, order, decision_text, reason_text):
    """
    Build the email message (subject + body). Does NOT send it.
    Kept separate so it is easy to test and easy to change the wording.
    """
    message = EmailMessage()
    message["Subject"] = "Return request " + case_ref + ": " + decision_text
    message["From"] = os.getenv("SMTP_FROM") or os.getenv("SMTP_USER") or "Return Buddy"
    message["To"] = to_address

    # Plain-text body. Every line here is part of the "proof".
    body = (
        "Hello " + order.get("customer", "Customer") + ",\n\n"
        "Here is the result of your return request.\n\n"
        "Case reference : " + case_ref + "\n"
        "Order ID       : " + order["order_id"] + "\n"
        "Item           : " + order["item"] + "\n"
        "Decision       : " + decision_text + "\n"
        "Reason         : " + reason_text + "\n"
        "Date           : " + date.today().strftime("%d %b %Y") + "\n\n"
        "Please keep this email as proof of your return request.\n"
        "If you have questions, reply to this email with your case reference.\n\n"
        "Thank you,\n"
        "Return Buddy Support\n"
    )
    message.set_content(body)
    return message


def send_decision_email(to_address, case_ref, order, decision_text, reason_text):
    """
    Send the decision email.

    Returns two values:
        sent    -> True if the email was sent, False if not
        message -> short text to show in the app (why it failed, if it failed)

    It never crashes the app: any problem is caught and returned as a message.
    """
    if not is_valid_email(to_address):
        return False, "Email address looks invalid."

    if not email_is_configured():
        return False, "Email sending is not set up yet (SMTP settings missing in .env)."

    message = build_email(to_address.strip(), case_ref, order, decision_text, reason_text)

    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))   # 587 is the usual port for secure SMTP
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")

    try:
        # "with" closes the connection automatically when we are done.
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls()               # switch to an encrypted connection
            server.login(user, password)    # log in to the email account
            server.send_message(message)    # send it
        return True, "Confirmation email sent to " + to_address.strip() + "."
    except Exception as error:
        # Wrong password, no internet, blocked port ... show a short reason.
        return False, "Could not send email (" + error.__class__.__name__ + ")."
