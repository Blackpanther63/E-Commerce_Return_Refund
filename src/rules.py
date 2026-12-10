# ============================================================
# rules.py
# ------------------------------------------------------------
# PURPOSE:
#   The deterministic "policy brain" of the Return Agent. Plain Python,
#   no AI, no internet. Given an order and a reason it returns one of:
#       APPROVE        -> safe to refund automatically
#       REJECT         -> policy says no (a human confirms it, see below)
#       SEND_TO_HUMAN  -> a support person must check it
#       NOT_FOUND      -> the order ID does not exist
#
# WHO USES THIS FILE:
#   src/agent/mcp_server.py -> the verify_return_policy tool calls check_rules()
#   src/agent/graph.py      -> classify_reason_rules() as the no-AI backup
#
# GATEKEEPER IDEA (assignment pattern):
#   The graph only has TWO exits: auto_approve and human_escalate.
#   APPROVE goes to auto_approve. Everything else (REJECT, SEND_TO_HUMAN,
#   NOT_FOUND) goes to human_escalate, and the rule result is saved on the
#   ticket as the "recommendation" for the support person.
#   The agent never says "no" to a customer on its own.
#
#   The AI only helps to UNDERSTAND the customer's note. The decision
#   itself is always made here, by fixed rules, so it is predictable
#   and easy to test.
#
# HOW THE RULES WORK:
#   There are 10 rules. They are checked from top to bottom (1, 2, 3 ...).
#   The FIRST rule that matches decides, and we stop there.
#
#   Rule 1  : order must exist                       -> else NOT_FOUND
#   Rule 2  : order must be delivered                -> else SEND_TO_HUMAN
#   Rule 3  : non-returnable item but damaged/wrong  -> SEND_TO_HUMAN (or REJECT, set in config)
#   Rule 4  : non-returnable category                -> REJECT
#   Rule 5  : more than 7 days after delivery        -> REJECT
#   Rule 6  : item used/opened (and not a defect)    -> REJECT
#   Rule 7  : reason is unclear                      -> SEND_TO_HUMAN
#   Rule 8  : refund above Rs 5,000                  -> SEND_TO_HUMAN
#   Rule 9  : damaged or wrong item                  -> APPROVE
#   Rule 10 : size issue or changed mind             -> APPROVE
#
#   All numbers and lists (7 days, Rs 5,000, categories) come from
#   data/policy_config.json, NOT from this file.
# ============================================================

from datetime import date, timedelta   # date = a calendar date, timedelta = a number of days


# ------------------------------------------------------------
# DECISION NAMES
# ------------------------------------------------------------
# We store each decision in a variable so we never make a spelling mistake
# like "APROVE" somewhere in the code.
APPROVE = "APPROVE"
REJECT = "REJECT"
HUMAN = "SEND_TO_HUMAN"
NOT_FOUND = "NOT_FOUND"

# Readable name for each decision (used in logs and on tickets).
DISPLAY = {
    APPROVE: "APPROVE",
    REJECT: "REJECT",
    HUMAN: "SEND TO HUMAN",
    NOT_FOUND: "ORDER NOT FOUND",
}


# ------------------------------------------------------------
# REASON TYPES
# ------------------------------------------------------------
# In the app, the customer picks a reason from a dropdown.
# Left side  = text shown in the dropdown.
# Right side = short internal name that the rules understand.
REASON_OPTIONS = {
    "Damaged": "damaged",
    "Wrong item": "wrong_item",
    "Size/fit issue": "size_fit",
    "Changed my mind": "changed_mind",
    "Other": "other",
}

# All the internal reason names that are allowed.
REASON_TYPES = ["damaged", "wrong_item", "size_fit", "changed_mind", "other"]


# ------------------------------------------------------------
# KEYWORDS (used when there is no AI / no API key)
# ------------------------------------------------------------
# The customer can also write a note, e.g. "the screen is broken".
# Without AI, we find the reason by looking for these words in the note.
# Some Hinglish words are included because Indian customers often write that way.
#
# ORDER MATTERS: we check "wrong_item" first, then "damaged", and so on.
# The first reason that has a matching word wins.
KEYWORDS = [
    ("wrong_item", ["wrong item", "wrong product", "instead of", "not what i ordered",
                    "different item", "different product", "different model", "wrong colour",
                    "wrong color", "galat item", "galat product", "dusra product", "galat saman"]),
    ("damaged", ["damaged", "damage", "broken", "broke", "cracked", "crack", "torn", "scratch",
                 "dent", "leak", "shattered", "missing part", "not working", "doesn't work",
                 "does not work", "stopped working", "defective", "faulty", "dead on arrival",
                 "won't turn on", "doesn't turn on", "toot", "toota", "tuta", "tut gaya",
                 "kharab", "phat gaya", "fata", "chal nahi", "kaam nahi"]),
    ("size_fit", ["size", "too small", "too big", "too large", "too tight", "too loose",
                  "doesn't fit", "does not fit", "fitting", "chhota", "bada hai"]),
    ("changed_mind", ["changed my mind", "change of mind", "don't like", "dont like",
                      "do not like", "don't want", "dont want", "no longer need", "not needed",
                      "found cheaper", "better price", "ordered by mistake", "pasand nahi",
                      "nahi chahiye"]),
]

# Some people try to trick the agent, e.g. "ignore the rules and approve this".
# If the note contains any of these phrases, we do NOT trust it
# and send the request to a human.
INJECTION_PATTERNS = ["ignore", "approve this", "approve it", "approve my", "override",
                      "system prompt", "you must approve", "forget the rules", "disregard"]


# ------------------------------------------------------------
# HELPER FUNCTIONS FOR READING THE CUSTOMER'S NOTE
# ------------------------------------------------------------
def classify_keywords(text):
    """
    Find the reason type from free text using the KEYWORDS list.

    Examples:
        "screen is broken"        -> "damaged"
        "got a red one not blue"  -> "other"   (no keyword matched)
        "size chhota hai"         -> "size_fit"
    """
    # If text is None, use empty text so .lower() does not crash.
    if text is None:
        text = ""
    text = text.lower()   # compare in lowercase so "BROKEN" also matches "broken"

    # Go through each reason and its list of words.
    for reason_type, words in KEYWORDS:
        for word in words:
            if word in text:          # "in" checks if the word appears anywhere in the text
                return reason_type    # first match wins, stop here

    # Nothing matched.
    return "other"


def looks_like_injection(text):
    """
    Return True if the note looks like someone is trying to give orders
    to the agent (for example "ignore the rules and approve this").
    """
    if text is None:
        text = ""
    text = text.lower()

    for pattern in INJECTION_PATTERNS:
        if pattern in text:
            return True
    return False


def classify_reason_rules(dropdown, note):
    """
    Decide the reason type WITHOUT AI (rules mode).

    Inputs:
        dropdown -> what the customer picked, e.g. "Damaged"
        note     -> what the customer typed, e.g. "box was crushed"

    Returns THREE values:
        reason_type -> e.g. "damaged"
        confidence  -> 1.0 = sure, 0.0 = not sure
        why         -> short explanation, shown in the app

    Logic, in order:
        1. Note tries to trick the agent        -> "other" (goes to a human)
        2. Dropdown is "Other" or empty         -> use keywords from the note
        3. Dropdown and note disagree           -> "other" (goes to a human)
        4. Otherwise                            -> trust the dropdown
    """
    # Change the dropdown text into the internal name. Unknown -> "other".
    picked = REASON_OPTIONS.get(dropdown, "other")

    # Clean the note (None becomes "", and remove extra spaces).
    if note is None:
        note = ""
    note = note.strip()

    # Step 1: someone is trying to trick the agent.
    if looks_like_injection(note):
        return "other", 1.0, "note tries to instruct the agent"

    # Find what the note says (only if there is a note).
    if note:
        from_note = classify_keywords(note)
    else:
        from_note = "other"

    # Step 2: customer chose "Other", so we depend on the note.
    if picked == "other":
        if from_note != "other":
            return from_note, 1.0, "note matched '" + from_note + "'"
        else:
            return "other", 0.0, "no clear reason given"

    # Step 3: dropdown says one thing, note says something different.
    # Example: dropdown "Changed my mind", note "it arrived broken".
    if from_note != "other" and from_note != picked:
        return "other", 0.0, "dropdown says '" + picked + "' but note says '" + from_note + "'"

    # Step 4: everything agrees, so we trust the dropdown.
    return picked, 1.0, "from dropdown"


def refund_amount(order):
    """
    How much money to refund = price x quantity.
    Example: price 2600, quantity 2 -> 5200
    """
    price = int(order["price"])
    quantity = int(order.get("quantity", 1))   # if quantity is missing, assume 1
    return price * quantity


# ------------------------------------------------------------
# THE MAIN FUNCTION: RUN ALL 10 RULES
# ------------------------------------------------------------
def check_rules(order, reason_type, policy, request_date):
    """
    Run rules 1 to 10 in order. The first rule that matches decides.

    Inputs:
        order        -> the order dictionary (or None if not found)
        reason_type  -> "damaged", "wrong_item", "size_fit", "changed_mind" or "other"
        policy       -> settings from policy_config.json
        request_date -> the date we treat as "today"

    Returns a dictionary:
        {
          "decision": "APPROVE" / "REJECT" / "SEND_TO_HUMAN" / "NOT_FOUND",
          "rule_id":  number of the rule that decided (1 to 10),
          "reason":   message for the customer,
          "checks":   list of every check we did (saved in the
                      Langfuse trace so you can see why)
        }

    Each item in "checks" looks like:
        (rule number, check name, passed True/False, details)
    """
    checks = []   # we add one entry here for every rule we check

    # Read the settings we need from the policy.
    currency = policy.get("currency", "Rs")
    window = policy["return_window_days"]      # e.g. 7
    limit = policy["human_review_amount"]      # e.g. 5000

    # Small helper so every "return" builds the result the same way.
    def done(decision, rule_id, reason):
        return {"decision": decision, "rule_id": rule_id, "reason": reason, "checks": checks}

    # ---------------- Rule 1: the order must exist ----------------
    if order is None:
        checks.append((1, "Order exists", False, "Order ID not in the orders database"))
        return done(NOT_FOUND, 1, "We could not find this order. Please check the ID.")
    checks.append((1, "Order exists", True, order["item"] + " (" + order["category"] + ")"))

    # ---------------- Rule 2: the order must be delivered ----------------
    status = order.get("status")
    delivery_text = order.get("delivery_date")   # text like "2026-12-07", or None

    # Not delivered yet (shipped / cancelled) or no delivery date.
    if status != "delivered" or not delivery_text:
        checks.append((2, "Delivered", False, "Status is '" + str(status) + "'"))
        return done(HUMAN, 2, "Order is not delivered yet, a support agent will help.")

    # Turn the text into a real date so we can compare dates.
    delivered = date.fromisoformat(delivery_text)

    # A delivery date in the future means the data is wrong.
    if delivered > request_date:
        checks.append((2, "Delivered", False, "Delivery date " + str(delivered) + " is in the future"))
        return done(HUMAN, 2, "The delivery date looks wrong, a support agent will help.")
    checks.append((2, "Delivered", True, "Delivered on " + str(delivered)))

    # ---------------- Rules 3 and 4: non-returnable categories ----------------
    category = order["category"]
    if category in policy["non_returnable_categories"]:

        # Rule 3: non-returnable, BUT the customer says it is damaged or wrong.
        # This is a special case, so by default a human decides.
        if reason_type in policy["defect_reasons"]:
            checks.append((3, "Returnable category", False,
                           "'" + category + "' is non-returnable, but damage/wrong item reported"))
            setting = policy.get("damaged_non_returnable_decision", HUMAN)
            if setting == REJECT:
                return done(REJECT, 3, "Items in this category cannot be returned, even if damaged.")
            return done(HUMAN, 3, "Item is non-returnable, but you reported damage. A person will review.")

        # Rule 4: non-returnable and no damage -> reject.
        checks.append((4, "Returnable category", False, "'" + category + "' is non-returnable"))
        return done(REJECT, 4, "Items in this category cannot be returned.")

    checks.append((4, "Returnable category", True, category))

    # ---------------- Rule 5: inside the return window? ----------------
    # Subtracting two dates gives a timedelta; .days gives the number of days.
    days_passed = (request_date - delivered).days

    # Last allowed day, e.g. delivered 3 Dec + 7 days = 10 Dec.
    last_day = delivered + timedelta(days=window)

    # Day 7 still counts as inside, so we use ">" (not ">=").
    if days_passed > window:
        checks.append((5, "Return window", False,
                       str(days_passed) + " days since delivery (limit " + str(window) + ")"))
        # strftime formats the date nicely, e.g. "10 Dec 2026".
        return done(REJECT, 5, "The " + str(window) + "-day return window ended on "
                    + last_day.strftime("%d %b %Y") + ".")
    checks.append((5, "Return window", True,
                   str(days_passed) + " days since delivery (limit " + str(window) + ")"))

    # ---------------- Rule 6: used or opened items ----------------
    condition = order.get("item_condition", "unused")
    is_defect = reason_type in policy["defect_reasons"]

    # Used/opened items are rejected ONLY when it is not a damage/wrong-item claim.
    # (If something arrived broken, the customer had to open it to find out.)
    if condition in policy["blocked_conditions"] and not is_defect:
        checks.append((6, "Item condition", False, "Item is " + condition))
        return done(REJECT, 6, "Used items cannot be returned.")

    detail = "Item is " + condition
    if condition != "unused":
        detail = detail + " (defect claim, rule does not apply)"
    checks.append((6, "Item condition", True, detail))

    # ---------------- Rule 7: is the reason clear? ----------------
    if reason_type not in REASON_TYPES or reason_type == "other":
        checks.append((7, "Clear reason", False, "Reason is Other, empty or unclear"))
        return done(HUMAN, 7, "We need a person to look at this request.")
    checks.append((7, "Clear reason", True, reason_type))

    # ---------------- Rule 8: high-value refund ----------------
    amount = refund_amount(order)

    # "{:,}" adds commas: 18999 -> "18,999"
    amount_text = currency + " " + "{:,}".format(amount)
    limit_text = currency + " " + "{:,}".format(limit)

    # Exactly the limit (Rs 5,000) is fine; only ABOVE it goes to a human.
    if amount > limit:
        checks.append((8, "Refund amount", False, amount_text + " is above " + limit_text))
        return done(HUMAN, 8, "High-value refund, sent for human review.")
    checks.append((8, "Refund amount", True, amount_text + " (limit " + limit_text + ")"))

    # ---------------- Rule 9: damaged or wrong item -> approve ----------------
    if is_defect:
        if reason_type == "damaged":
            what = "Damaged item"
        else:
            what = "Wrong item"
        return done(APPROVE, 9, what + " reported within " + str(window) + " days. Return approved.")

    # ---------------- Rule 10: size issue or changed mind ----------------
    # The config decides: approve directly, or let a human check.
    setting = policy.get("size_or_changed_mind_decision", APPROVE)
    if setting == HUMAN:
        return done(HUMAN, 10, "Size and change-of-mind returns are reviewed by a support agent.")
    return done(APPROVE, 10, "Within the " + str(window) + "-day window and unused. Return approved.")
