from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Account, Customer
from app.schemas import AccountOut, BalanceOut, paise_to_rupees
from app.services.errors import NotFoundError


def get_account_row(db: Session, customer_id: int, account_number: str) -> Account:
    """The account, only if customer_id owns it.

    Another customer's account gets the same "not found" as a missing one, so a caller
    cannot probe which account numbers exist.
    """
    account = db.scalar(
        select(Account).where(
            Account.account_number == account_number, Account.customer_id == customer_id
        )
    )
    if account is None:
        raise NotFoundError(f"Account {account_number} not found")
    return account


def list_accounts(db: Session, customer_id: int) -> list[AccountOut]:
    """All accounts held by a customer."""
    if db.get(Customer, customer_id) is None:
        raise NotFoundError(f"Customer {customer_id} not found")
    rows = db.scalars(
        select(Account).where(Account.customer_id == customer_id).order_by(Account.id)
    )
    return [
        AccountOut(
            account_number=a.account_number,
            account_type=a.account_type,
            balance=paise_to_rupees(a.balance_paise),
            opened_on=a.opened_on,
        )
        for a in rows
    ]


def get_balance(db: Session, customer_id: int, account_number: str) -> BalanceOut:
    """Current balance of one of the customer's accounts."""
    account = get_account_row(db, customer_id, account_number)
    return BalanceOut(
        account_number=account.account_number,
        balance=paise_to_rupees(account.balance_paise),
        as_of=datetime.now(),
    )
