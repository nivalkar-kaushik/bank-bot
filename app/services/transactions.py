from datetime import date, datetime, time, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Transaction
from app.schemas import StatementOut, TransactionOut, paise_to_rupees
from app.services.accounts import get_account_row
from app.services.errors import InvalidInputError, NotFoundError

MAX_STATEMENT_DAYS = 366


def _to_out(t: Transaction) -> TransactionOut:
    return TransactionOut(
        id=t.id,
        posted_at=t.posted_at,
        txn_type=t.txn_type,
        amount=paise_to_rupees(t.amount_paise),
        description=t.description,
        balance_after=paise_to_rupees(t.balance_after_paise),
    )


def list_recent_transactions(
    db: Session, customer_id: int, account_number: str, limit: int = 10
) -> list[TransactionOut]:
    """Most recent transactions on one of the customer's accounts, newest first."""
    account = get_account_row(db, customer_id, account_number)
    rows = db.scalars(
        select(Transaction)
        .where(Transaction.account_id == account.id)
        .order_by(Transaction.posted_at.desc(), Transaction.id.desc())
        .limit(limit)
    )
    return [_to_out(t) for t in rows]


def get_transaction(
    db: Session, customer_id: int, account_number: str, transaction_id: int
) -> TransactionOut:
    """One transaction, looked up within the given account of the customer only."""
    account = get_account_row(db, customer_id, account_number)
    txn = db.scalar(
        select(Transaction).where(
            Transaction.id == transaction_id, Transaction.account_id == account.id
        )
    )
    if txn is None:
        raise NotFoundError(f"Transaction {transaction_id} not found on account {account_number}")
    return _to_out(txn)


def get_statement(
    db: Session, customer_id: int, account_number: str, from_date: date, to_date: date
) -> StatementOut:
    """Transactions between two dates (inclusive), oldest first, with opening and closing balances."""
    if from_date > to_date:
        raise InvalidInputError("from_date must be on or before to_date")
    if (to_date - from_date).days > MAX_STATEMENT_DAYS:
        raise InvalidInputError(f"Statement range cannot exceed {MAX_STATEMENT_DAYS} days")

    account = get_account_row(db, customer_id, account_number)
    start = datetime.combine(from_date, time.min)
    end = datetime.combine(to_date + timedelta(days=1), time.min)

    last_before = db.scalar(
        select(Transaction)
        .where(Transaction.account_id == account.id, Transaction.posted_at < start)
        .order_by(Transaction.posted_at.desc(), Transaction.id.desc())
        .limit(1)
    )
    opening_paise = last_before.balance_after_paise if last_before else 0

    rows = list(
        db.scalars(
            select(Transaction)
            .where(
                Transaction.account_id == account.id,
                Transaction.posted_at >= start,
                Transaction.posted_at < end,
            )
            .order_by(Transaction.posted_at, Transaction.id)
        )
    )
    closing_paise = rows[-1].balance_after_paise if rows else opening_paise

    return StatementOut(
        account_number=account.account_number,
        from_date=from_date,
        to_date=to_date,
        opening_balance=paise_to_rupees(opening_paise),
        closing_balance=paise_to_rupees(closing_paise),
        transactions=[_to_out(t) for t in rows],
    )
