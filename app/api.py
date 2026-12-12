"""HTTP routes. Each route parses the request, calls one service function, and returns its result.

Every route needs a bearer token (see app/auth.py). The customer id comes from that
token, so there is no customer id in any path: /me means "the customer who logged in".
"""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Query, status

from app.auth import CurrentCustomer
from app.db import DB
from app.schemas import (
    AccountOut,
    BalanceOut,
    ServiceRequestCreate,
    ServiceRequestOut,
    StatementOut,
    TransactionOut,
)
from app.services import accounts, service_requests, transactions

router = APIRouter()


# Accounts
@router.get("/me/accounts", response_model=list[AccountOut], tags=["accounts"])
def list_accounts(customer_id: CurrentCustomer, db: DB):
    return accounts.list_accounts(db, customer_id)


@router.get("/accounts/{account_number}/balance", response_model=BalanceOut, tags=["accounts"])
def get_balance(account_number: str, customer_id: CurrentCustomer, db: DB):
    return accounts.get_balance(db, customer_id, account_number)


# Transactions
@router.get(
    "/accounts/{account_number}/transactions",
    response_model=list[TransactionOut],
    tags=["transactions"],
)
def list_transactions(
    account_number: str,
    customer_id: CurrentCustomer,
    db: DB,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
):
    return transactions.list_recent_transactions(db, customer_id, account_number, limit)


@router.get(
    "/accounts/{account_number}/transactions/{transaction_id}",
    response_model=TransactionOut,
    tags=["transactions"],
)
def get_transaction(account_number: str, transaction_id: int, customer_id: CurrentCustomer, db: DB):
    return transactions.get_transaction(db, customer_id, account_number, transaction_id)


@router.get("/accounts/{account_number}/statement", response_model=StatementOut, tags=["transactions"])
def get_statement(
    account_number: str, from_date: date, to_date: date, customer_id: CurrentCustomer, db: DB
):
    return transactions.get_statement(db, customer_id, account_number, from_date, to_date)


# Service requests
@router.post(
    "/me/service-requests",
    response_model=ServiceRequestOut,
    status_code=status.HTTP_201_CREATED,
    tags=["service"],
)
def create_service_request(body: ServiceRequestCreate, customer_id: CurrentCustomer, db: DB):
    return service_requests.create_service_request(db, customer_id, body.request_type, body.details)


@router.get("/me/service-requests", response_model=list[ServiceRequestOut], tags=["service"])
def list_service_requests(customer_id: CurrentCustomer, db: DB):
    return service_requests.list_service_requests(db, customer_id)
