"""Login and token checks.

POST /auth/token exchanges an email and password for a signed JWT. Protected routes
depend on current_customer_id, which verifies the token and returns the customer id
inside it. That id comes from the token, never from the URL, the request body or the
chat text, so a caller can only act as the customer who logged in.
"""

import hashlib
import hmac
import os
import secrets
from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy import select

from app.db import DB
from app.models import Customer
from app.schemas import TokenOut

JWT_ALGORITHM = "HS256"
TOKEN_MINUTES = int(os.getenv("BANKBOT_TOKEN_MINUTES", "30"))
MIN_SECRET_LENGTH = 32
_SCRYPT_PARAMS = {"n": 2**14, "r": 8, "p": 1}  # about 16 MB and 50 ms per hash: slow on purpose


def jwt_secret() -> str:
    """The key that signs and verifies tokens. Read from the environment, never from code."""
    secret = os.getenv("BANKBOT_JWT_SECRET", "")
    if len(secret) < MIN_SECRET_LENGTH:
        raise RuntimeError(
            f"BANKBOT_JWT_SECRET must be set to a random value of at least {MIN_SECRET_LENGTH} "
            "characters, for example: export BANKBOT_JWT_SECRET=$(openssl rand -hex 32)"
        )
    return secret


def hash_password(password: str) -> str:
    """Salted scrypt hash, stored as scrypt$<salt hex>$<digest hex>."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT_PARAMS)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    _, salt_hex, digest_hex = stored_hash.split("$")
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), **_SCRYPT_PARAMS)
    # compare_digest takes the same time wherever the bytes differ, so timing reveals nothing.
    return hmac.compare_digest(digest, bytes.fromhex(digest_hex))


# Checked when the email is unknown, so a wrong email takes as long as a wrong password
# and response time does not reveal which emails have an account.
_UNKNOWN_USER_HASH = hash_password(secrets.token_hex(16))


def create_access_token(customer_id: int) -> str:
    now = datetime.now(UTC)
    claims = {"sub": str(customer_id), "iat": now, "exp": now + timedelta(minutes=TOKEN_MINUTES)}
    return jwt.encode(claims, jwt_secret(), algorithm=JWT_ALGORITHM)


# Reads "Authorization: Bearer <token>" and adds the Authorize button to /docs.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")


def decode_token(token: str) -> tuple[int, int]:
    """Verify a token's signature and expiry and return (customer_id, expires_at).

    Raises jwt.InvalidTokenError or ValueError for any token that fails a check. Shared
    by the REST API and the MCP server so both accept exactly the same tokens.
    """
    # algorithms is fixed: a token cannot choose a weaker algorithm (or "none") for itself.
    claims = jwt.decode(
        token, jwt_secret(), algorithms=[JWT_ALGORITHM], options={"require": ["sub", "exp"]}
    )
    return int(claims["sub"]), int(claims["exp"])


def current_customer_id(token: Annotated[str, Depends(oauth2_scheme)]) -> int:
    """Verify the token's signature and expiry and return the customer id it was issued to."""
    try:
        customer_id, _ = decode_token(token)
        return customer_id
    except (jwt.InvalidTokenError, ValueError) as exc:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


CurrentCustomer = Annotated[int, Depends(current_customer_id)]

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/token", response_model=TokenOut)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DB) -> TokenOut:
    """Log in with email (the "username" field) and password. Returns a bearer token."""
    customer = db.scalar(select(Customer).where(Customer.email == form.username.strip().lower()))
    password_ok = verify_password(form.password, customer.password_hash if customer else _UNKNOWN_USER_HASH)
    if customer is None or not password_ok:
        # One message for both cases, so the response does not reveal which emails exist.
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenOut(access_token=create_access_token(customer.id), expires_in=TOKEN_MINUTES * 60)
