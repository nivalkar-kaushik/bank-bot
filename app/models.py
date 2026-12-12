"""Database tables.

Money is stored as integer paise (1 rupee = 100 paise). Floats cannot represent
values like 0.1 exactly, so summing float rupees drifts; integers do not.
"""

from datetime import date, datetime
from enum import StrEnum

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class AccountType(StrEnum):
    SAVINGS = "savings"
    CURRENT = "current"


class TxnType(StrEnum):
    CREDIT = "credit"
    DEBIT = "debit"


class RequestType(StrEnum):
    ADDRESS_CHANGE = "address_change"
    CHEQUE_BOOK = "cheque_book"
    KYC_UPDATE = "kyc_update"


class RequestStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str] = mapped_column(String(200), unique=True)
    phone: Mapped[str] = mapped_column(String(20))
    address: Mapped[str] = mapped_column(String(300))
    kyc_verified_on: Mapped[date | None]
    password_hash: Mapped[str] = mapped_column(String(200))  # scrypt, see app/auth.py

    accounts: Mapped[list["Account"]] = relationship(back_populates="customer")


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[int] = mapped_column(primary_key=True)
    account_number: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    account_type: Mapped[AccountType]
    balance_paise: Mapped[int]
    opened_on: Mapped[date]

    customer: Mapped[Customer] = relationship(back_populates="accounts")


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("accounts.id"), index=True)
    posted_at: Mapped[datetime] = mapped_column(index=True)
    txn_type: Mapped[TxnType]
    amount_paise: Mapped[int]
    description: Mapped[str] = mapped_column(String(200))
    balance_after_paise: Mapped[int]


class ServiceRequest(Base):
    __tablename__ = "service_requests"

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    request_type: Mapped[RequestType]
    status: Mapped[RequestStatus] = mapped_column(default=RequestStatus.OPEN)
    details: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(default=datetime.now)
