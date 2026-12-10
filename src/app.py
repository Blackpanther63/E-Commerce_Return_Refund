# ============================================================
# app.py
# ------------------------------------------------------------
# PURPOSE:
#   The web page the customer sees. Built with Streamlit.
#
# HOW TO RUN (from the project folder):
#   python -m streamlit run src/app.py
#   Then open http://localhost:8501 in your browser.
#
# HOW STREAMLIT WORKS (simple version):
#   - You write a normal Python script, top to bottom.
#   - Every st.something(...) line draws something on the page.
#   - Every time the user clicks or types, Streamlit runs the WHOLE
#     script again from the top. That is normal.
#
# WHAT THIS PAGE HAS (customer-facing, production style):
#   Form   : order ID, reason dropdown, note box, optional damage photo
#            (only for Damaged / Wrong item), "Check return" button
#   Result : coloured box (APPROVED / SENT FOR REVIEW), the reason in
#            plain words, and the ticket number
#   Internal details (rules, model, tools) are NOT shown to the customer.
#   They are in the terminal log and in Langfuse.
#
# This file does NOT make any decision. It only collects the input,
# calls run_return_request() from src/agent/graph.py, and shows the result.
# ============================================================

import os
import sys
import uuid

# Streamlit runs this file from the src/ folder, so Python would not find
# "src" as a package. We add the project folder (one level up) to the
# list of places Python searches, BEFORE importing anything from src.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st   # noqa: E402  ("st" is the short name everyone uses)

from src import rules                      # noqa: E402
from src.agent.graph import run_return_request   # noqa: E402

# Browser tab title and icon. This must be the first Streamlit command.
st.set_page_config(page_title="Return Buddy", page_icon="📦", layout="centered")

# Text and colour for each final decision (the two graph exits).
# decision -> (text to show, background colour)
BADGE = {
    "approved": ("APPROVED", "#1f9d55"),          # green
    "escalated": ("SENT FOR REVIEW", "#e8a317"),  # orange
}

# One Langfuse session per browser tab. st.session_state keeps values
# between the re-runs of this script, so the id stays the same while
# the tab is open. All requests from this tab are grouped in Langfuse.
if "session_id" not in st.session_state:
    st.session_state["session_id"] = "web-" + uuid.uuid4().hex[:8]

# ============================================================
# STYLING AND ANIMATIONS (CSS)
# ------------------------------------------------------------
# Streamlit lets us add our own CSS with st.markdown(..., unsafe_allow_html=True).
# CSS controls colours, shadows and MOTION on the page.
#
# Animations used here:
#   fadeUp    -> things slide up and fade in when they appear
#   gradient  -> the header background slowly moves its colours
#   pop       -> the decision box "pops" in (grows a little, then settles)
#   pulse     -> the decision box glows softly, again and again
#   float     -> the box icon in the header gently moves up and down
# ============================================================
st.markdown("""
<style>
/* ---------- Keyframes: the steps of each animation ---------- */
@keyframes fadeUp   { from {opacity:0; transform:translateY(18px);} to {opacity:1; transform:translateY(0);} }
@keyframes gradient { 0% {background-position:0% 50%;} 50% {background-position:100% 50%;} 100% {background-position:0% 50%;} }
@keyframes pop      { 0% {transform:scale(0.6); opacity:0;} 70% {transform:scale(1.06); opacity:1;} 100% {transform:scale(1);} }
@keyframes pulse    { 0%,100% {box-shadow:0 0 0 0 rgba(0,0,0,0.25);} 50% {box-shadow:0 0 0 12px rgba(0,0,0,0);} }
@keyframes float    { 0%,100% {transform:translateY(0);} 50% {transform:translateY(-6px);} }

/* ---------- Header banner with moving gradient ---------- */
.rb-hero {
    background: linear-gradient(120deg, #6a11cb, #2575fc, #00c6ff, #6a11cb);
    background-size: 300% 300%;
    animation: gradient 8s ease infinite, fadeUp 0.8s ease;
    color: white; padding: 28px 24px; border-radius: 18px;
    text-align: center; margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(37,117,252,0.35);
}
.rb-hero h1  { color: white; margin: 0; font-size: 40px; }
.rb-hero p   { margin: 6px 0 0; opacity: 0.9; }
.rb-icon     { display: inline-block; animation: float 3s ease-in-out infinite; }

/* ---------- Form fields fade in ---------- */
div[data-testid="stTextInput"], div[data-testid="stSelectbox"], div[data-testid="stTextArea"] {
    animation: fadeUp 0.7s ease both;
}

/* ---------- Main button: gradient + lift on hover ---------- */
div.stButton > button {
    background: linear-gradient(90deg, #6a11cb, #2575fc);
    color: white; border: none; border-radius: 12px;
    padding: 10px 28px; font-weight: 700;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div.stButton > button:hover {
    transform: translateY(-3px) scale(1.03);
    box-shadow: 0 8px 20px rgba(106,17,203,0.4);
    color: white;
}

/* ---------- Decision box ---------- */
.rb-badge {
    color: white; padding: 18px; border-radius: 14px;
    font-size: 28px; font-weight: 800; text-align: center; letter-spacing: 1px;
    animation: pop 0.6s ease, pulse 2s ease-in-out 0.6s infinite;
}

/* ---------- Result card (reason text) slides in ---------- */
.rb-card {
    background: rgba(127,127,127,0.08); border-radius: 12px;
    padding: 14px 18px; margin-top: 14px;
    animation: fadeUp 0.6s ease 0.2s both;
}
</style>
""", unsafe_allow_html=True)


# Hide Streamlit's own menu, footer and sidebar button so the page
# looks like a normal website, not a developer tool.
st.markdown("""
<style>
#MainMenu, footer, header, [data-testid="stSidebarCollapsedControl"] {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# MAIN FORM
# ============================================================
# Animated header banner (styled by the .rb-hero CSS above).
st.markdown(
    "<div class='rb-hero'>"
    "<h1><span class='rb-icon'>📦</span> Return Buddy</h1>"
    "<p>Enter your order ID and why you want to return it. We'll check it against our policy.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# Text box for the order ID.
order_id = st.text_input("Order ID", placeholder="e.g. ORD1001")

# Dropdown with the reasons from rules.py ("Damaged", "Wrong item", ...).
# index=None means nothing is selected at the start.
reason = st.selectbox(
    "Return reason",
    list(rules.REASON_OPTIONS),
    index=None,
    placeholder="Choose a reason",
)

# Bigger text box for extra details (optional).
note = st.text_area("Tell us more (optional)", placeholder="e.g. The screen arrived cracked")

# ---------------- Damage photo (optional) ----------------
# Shown only for "Damaged" and "Wrong item", the two reasons a photo can prove.
# The photo is optional: without it the agent works exactly as before.
MAX_PHOTO_MB = 5            # bigger photos are slow for a 4B model on a CPU
photo = None                # the uploaded file, or None
photo_too_big = False

if reason == "Damaged" or reason == "Wrong item":
    photo = st.file_uploader(
        "Photo of the problem (optional, helps us approve faster)",
        type=["jpg", "jpeg", "png"],
    )
    if photo is not None:
        # photo.size is in bytes. 1 MB = 1024 x 1024 bytes.
        if photo.size > MAX_PHOTO_MB * 1024 * 1024:
            photo_too_big = True
            st.caption("Please upload a photo smaller than " + str(MAX_PHOTO_MB) + " MB.")
        else:
            st.image(photo, width=220)   # small preview so the customer sees what they sent

# The button works only when order ID and reason are filled in
# (and the photo, if any, is not too big).
ready = order_id.strip() != "" and reason is not None and not photo_too_big
if not ready:
    st.caption("Please fill in order ID and reason.")


# ============================================================
# WHEN THE BUTTON IS CLICKED
# ============================================================
# st.button returns True only in the run right after the user clicks it.
if st.button("Check return", type="primary", disabled=not ready):

    # Show a loading spinner while the agent works.
    with st.spinner("Checking your order and our policy..."):
        # Read the photo (if any) as bytes, plus its type, e.g. "image/png".
        photo_bytes = None
        photo_mime = "image/jpeg"
        if photo is not None:
            photo_bytes = photo.getvalue()
            photo_mime = photo.type

        # This one line runs the whole LangGraph agent from graph.py.
        result = run_return_request(order_id, reason, note,
                                    session_id=st.session_state["session_id"],
                                    photo_bytes=photo_bytes, photo_mime=photo_mime)

    decision = result["decision"]                       # "approved" or "escalated"
    recommendation = result["policy"]["recommendation"]  # APPROVE / REJECT / SEND_TO_HUMAN / NOT_FOUND
    ticket_id = result["ticket"]["ticket_id"]

    # Every request gets a case reference from its ticket number, e.g. "RB-00007".
    reference = "RB-" + str(ticket_id).zfill(5)   # zfill(5): 7 -> "00007"

    # ---------------- Show the decision ----------------
    if recommendation == rules.NOT_FOUND:
        # Red error box: wrong order ID.
        st.error(result["customer_message"])
    else:
        label, colour = BADGE[decision]

        # A big coloured box that pops in and glows (see .rb-badge in the CSS).
        box_html = ("<div class='rb-badge' style='background:" + colour + "'>"
                    + label + "</div>")
        st.markdown(box_html, unsafe_allow_html=True)

        # The reason in plain words, inside a card that slides in.
        st.markdown("<div class='rb-card'><b>Reason:</b> " + result["customer_message"] + "</div>",
                    unsafe_allow_html=True)
        st.write("")   # small empty space

        if decision == "escalated":
            st.info("A support agent will review this request. Case reference: **" + reference + "**")
        else:
            st.caption("Case reference: " + reference)
