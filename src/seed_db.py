# ============================================================
# seed_db.py
# ------------------------------------------------------------
# PURPOSE:
#   Create (or reset) the SQLite database data/orders.db with
#   15 sample orders. Every order is an "edge case" that tests
#   one rule of the return policy.
#
# HOW TO RUN (from the project folder):
#   python -m src.seed_db
#
#   Run it again any time you want a clean database. It deletes
#   the old tables and creates them fresh.
#
# WHAT IS INSIDE THE DATABASE:
#   Table "orders"  -> one row per order (the 15 below)
#   Table "tickets" -> empty at the start. Every time the agent
#                      makes a decision, the log_ticket_decision
#                      tool (src/agent/mcp_server.py) adds a row.
#
# WHO USES THIS FILE:
#   - You, once, before starting the app.
#   - eval/run_eval.py, before every test case, so each case
#     starts from the same clean database.
#   - tests/test_graph.py, for the same reason.
#
# "TODAY" FOR THESE ORDERS:
#   data/policy_config.json fixes "today" to 2026-12-10, so the
#   delivery dates below always give the same results.
# ============================================================

import os        # to build file paths that work on Windows, Mac and Linux
import sqlite3   # SQLite comes built into Python, nothing to install


# ------------------------------------------------------------
# FILE PATHS
# ------------------------------------------------------------
# __file__ is the path of THIS file: .../src/seed_db.py
SRC_FOLDER = os.path.dirname(os.path.abspath(__file__))    # .../src
PROJECT_ROOT = os.path.dirname(SRC_FOLDER)                 # the project folder
DB_PATH = os.path.join(PROJECT_ROOT, "data", "orders.db")  # .../data/orders.db


# ------------------------------------------------------------
# THE 15 SAMPLE ORDERS
# ------------------------------------------------------------
# Each line is one order, in this column order:
#   (order_id, customer, item, category, price, quantity,
#    status, order_date, delivery_date, item_condition)
#
# None means "empty" (NULL in the database), for example an order
# that was never delivered has no delivery date.
#
# The comment after each line says which rule it tests
# (today = 2026-12-10, window = 7 days, human review above Rs 5,000).
ORDERS = [
    ("ORD1001", "Aarav Sharma",   "Wireless Headphones", "electronics",     2499,  1, "delivered", "2026-12-03", "2026-12-07", "unused"),  # day 3, normal approve
    ("ORD1002", "Priya Nair",     "Cotton T-Shirt",      "clothing",        799,   1, "delivered", "2026-11-27", "2026-12-01", "unused"),  # day 9, window over
    ("ORD1003", "Rohan Gupta",    "Smartphone X12",      "electronics",     18999, 1, "delivered", "2026-12-04", "2026-12-08", "unused"),  # high value
    ("ORD1004", "Karan Mehta",    "Innerwear Pack (3)",  "innerwear",       599,   1, "delivered", "2026-12-05", "2026-12-08", "unused"),  # non-returnable
    ("ORD1005", "Vikram Singh",   "Running Shoes",       "footwear",        3299,  1, "delivered", "2026-12-02", "2026-12-06", "used"),    # used item
    ("ORD1006", "Divya Kapoor",   "Cotton Kurta",        "clothing",        1299,  1, "delivered", "2026-11-29", "2026-12-03", "unused"),  # exactly day 7
    ("ORD1007", "Ananya Reddy",   "Mixer Grinder",       "home_appliances", 4200,  1, "shipped",   "2026-12-07", None,         "unused"),  # not delivered
    ("ORD1008", "Meera Joshi",    "Analog Watch",        "accessories",     5000,  1, "delivered", "2026-12-05", "2026-12-09", "unused"),  # exactly Rs 5,000
    ("ORD1009", "Arjun Das",      "Laptop Bag",          "accessories",     1899,  1, "delivered", "2026-12-03", "2026-12-07", "unused"),  # Hinglish note
    ("ORD1010", "Sneha Iyer",     "Face Cream",          "personal_care",   899,   1, "delivered", "2026-12-05", "2026-12-08", "opened"),  # non-returnable but damaged
    ("ORD1011", "Sameer Khan",    "Electric Kettle",     "home_appliances", 1799,  1, "delivered", "2026-12-02", "2026-12-05", "used"),    # used, but defect
    ("ORD1012", "Farhan Ali",     "Bluetooth Speaker",   "electronics",     2600,  2, "delivered", "2026-12-04", "2026-12-06", "unused"),  # 2 x 2,600 = 5,200
    ("ORD1013", "Neha Verma",     "Yoga Mat",            "sports",          999,   1, "delivered", "2026-12-09", "2026-12-12", "unused"),  # delivery date in future
    ("ORD1014", "Rahul Bose",     "Desk Lamp",           "home_decor",      1499,  1, "cancelled", "2026-12-04", None,         "unused"),  # cancelled
    ("ORD1015", "Pooja Malhotra", "Steel Water Bottle",  "kitchen",         699,   1, "delivered", "2026-12-03", "2026-12-05", "unused"),  # trick note test
]


def seed_database(db_path=DB_PATH):
    """
    Delete the old tables (if any) and create fresh ones with the 15 orders.

    Why delete first?
        So every run starts from the SAME state. The eval checks the
        database after each case, so old tickets must not be there.

    Example:
        seed_database()   -> data/orders.db now has 15 orders, 0 tickets
    """
    # Open the database file. SQLite creates the file if it does not exist.
    connection = sqlite3.connect(db_path)
    cursor = connection.cursor()   # a cursor is what runs SQL commands

    # Remove old tables so we start clean.
    cursor.execute("DROP TABLE IF EXISTS tickets")
    cursor.execute("DROP TABLE IF EXISTS orders")

    # ---------------- Table 1: orders ----------------
    # return_status starts as "none". The log_ticket_decision tool
    # changes it to "refund_approved" or "pending_review".
    cursor.execute("""
        CREATE TABLE orders (
            order_id       TEXT PRIMARY KEY,
            customer       TEXT,
            item           TEXT,
            category       TEXT,
            price          INTEGER,
            quantity       INTEGER,
            status         TEXT,
            order_date     TEXT,
            delivery_date  TEXT,
            item_condition TEXT,
            return_status  TEXT DEFAULT 'none'
        )
    """)

    # ---------------- Table 2: tickets ----------------
    # One row per decision the agent makes.
    #   decision       -> "approved" or "escalated" (the graph route)
    #   recommendation -> what the rules said: APPROVE / REJECT /
    #                     SEND_TO_HUMAN / NOT_FOUND (helps the human)
    #   photo_check    -> result of the damage photo check: none (no photo),
    #                     matches, mismatch, unclear, unchecked, not_needed
    cursor.execute("""
        CREATE TABLE tickets (
            ticket_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id       TEXT,
            decision       TEXT,
            recommendation TEXT,
            rule_id        INTEGER,
            reason_type    TEXT,
            reason         TEXT,
            session_id     TEXT,
            photo_check    TEXT DEFAULT 'none',
            created_at     TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Add the 15 orders. The ? marks are filled in by SQLite safely,
    # one value per ?, in the same order as the tuple.
    for order in ORDERS:
        cursor.execute(
            "INSERT INTO orders (order_id, customer, item, category, price, quantity, "
            "status, order_date, delivery_date, item_condition) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            order,
        )

    connection.commit()   # save the changes to the file
    connection.close()    # always close the database when done


# ------------------------------------------------------------
# RUN DIRECTLY
# ------------------------------------------------------------
# This part runs only when you type:  python -m src.seed_db
# It does NOT run when another file imports seed_database().
if __name__ == "__main__":
    seed_database()
    print("Created " + DB_PATH + " with " + str(len(ORDERS)) + " orders and an empty tickets table.")
