"""Reset the database and fill it with synthetic customers, accounts and transactions.

All people, emails, phone numbers and addresses here are fictional.
Every customer gets the password in BANKBOT_DEMO_PASSWORD, so the password itself is
never written in code. Run from the project root:

    BANKBOT_DEMO_PASSWORD='<choose one>' uv run python -m scripts.seed
"""

import os
import random
import sys
from datetime import date, datetime, time, timedelta

from app.auth import hash_password
from app.db import Base, SessionLocal, engine
from app.models import (
    Account,
    AccountType,
    Customer,
    RequestType,
    ServiceRequest,
    Transaction,
    TxnType,
)

HISTORY_DAYS = 120

CUSTOMERS = [
    ("Asha Verma", "Flat 4B, Example Residency, Pune 411001"),
    ("Ravi Kulkarni", "22 Sample Lane, Bengaluru 560001"),
    ("Meera Iyer", "7 Placeholder Road, Chennai 600001"),
    ("Kabir Shah", "15 Demo Nagar, Ahmedabad 380001"),
    ("Nisha Rao", "9 Testing Colony, Hyderabad 500001"),
]

# (description, min rupees, max rupees)
DEBITS = [
    ("UPI - Grocery store", 300, 3_000),
    ("UPI - Restaurant", 200, 2_500),
    ("Electricity bill", 800, 3_500),
    ("Mobile recharge", 199, 799),
    ("ATM withdrawal", 1_000, 10_000),
    ("Online shopping", 500, 8_000),
    ("Fuel", 500, 4_000),
]


def _paise(rupees: int) -> int:
    return rupees * 100


def _add_history(db, account: Account, rng: random.Random, start: date, salary_rupees: int) -> None:
    balance = 0
    day = start

    def post(when: datetime, txn_type: TxnType, amount: int, description: str) -> None:
        nonlocal balance
        balance += amount if txn_type is TxnType.CREDIT else -amount
        db.add(
            Transaction(
                account_id=account.id,
                posted_at=when,
                txn_type=txn_type,
                amount_paise=amount,
                description=description,
                balance_after_paise=balance,
            )
        )

    post(datetime.combine(day, time(10, 0)), TxnType.CREDIT, _paise(salary_rupees), "Opening deposit")

    while day < date.today():
        day += timedelta(days=rng.randint(1, 3))
        if day > date.today():
            break
        when = datetime.combine(day, time(rng.randint(8, 21), rng.randint(0, 59)))
        if when > datetime.now():
            break
        if day.day == 1:
            post(when, TxnType.CREDIT, _paise(salary_rupees), "Salary credit")
            continue
        description, low, high = rng.choice(DEBITS)
        amount = _paise(rng.randint(low, high))
        if amount <= balance:
            post(when, TxnType.DEBIT, amount, description)

    account.balance_paise = balance


MIN_PASSWORD_LENGTH = 8


def seed(demo_password: str) -> None:
    rng = random.Random(42)  # fixed seed: same data on every run
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    start = date.today() - timedelta(days=HISTORY_DAYS)

    with SessionLocal() as db:
        for i, (name, address) in enumerate(CUSTOMERS, start=1):
            first = name.split()[0].lower()
            customer = Customer(
                name=name,
                email=f"{first}@example.com",
                phone=f"+91-90000-0000{i}",
                address=address,
                kyc_verified_on=start - timedelta(days=365 * i),
                password_hash=hash_password(demo_password),  # own random salt per customer
            )
            db.add(customer)
            db.flush()  # assigns customer.id without committing

            account_types = [AccountType.SAVINGS] + ([AccountType.CURRENT] if i % 2 == 1 else [])
            for j, account_type in enumerate(account_types, start=1):
                account = Account(
                    account_number=f"ACC{1000 + i * 10 + j}",
                    customer_id=customer.id,
                    account_type=account_type,
                    balance_paise=0,
                    opened_on=start,
                )
                db.add(account)
                db.flush()
                _add_history(db, account, rng, start, salary_rupees=rng.choice([45_000, 60_000, 85_000]))

        db.add(
            ServiceRequest(
                customer_id=1,
                request_type=RequestType.CHEQUE_BOOK,
                details="25-leaf cheque book for ACC1011",
            )
        )
        db.commit()

        for c in db.query(Customer).order_by(Customer.id):
            numbers = ", ".join(a.account_number for a in c.accounts)
            print(f"customer {c.id}: {c.name:<14} login: {c.email:<18} accounts: {numbers}")


if __name__ == "__main__":
    password = os.getenv("BANKBOT_DEMO_PASSWORD", "")
    if len(password) < MIN_PASSWORD_LENGTH:
        sys.exit(f"Set BANKBOT_DEMO_PASSWORD (at least {MIN_PASSWORD_LENGTH} characters) to the "
                 "password every synthetic customer will log in with.")
    seed(password)
