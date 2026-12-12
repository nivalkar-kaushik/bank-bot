from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Customer, RequestType, ServiceRequest
from app.schemas import ServiceRequestOut
from app.services.errors import NotFoundError


def _to_out(r: ServiceRequest) -> ServiceRequestOut:
    return ServiceRequestOut(
        id=r.id,
        request_type=r.request_type,
        status=r.status,
        details=r.details,
        created_at=r.created_at,
    )


def _require_customer(db: Session, customer_id: int) -> None:
    if db.get(Customer, customer_id) is None:
        raise NotFoundError(f"Customer {customer_id} not found")


def create_service_request(
    db: Session, customer_id: int, request_type: RequestType, details: str
) -> ServiceRequestOut:
    """Raise a service request (address change, cheque book, KYC update) for a customer."""
    _require_customer(db, customer_id)
    request = ServiceRequest(customer_id=customer_id, request_type=request_type, details=details)
    db.add(request)
    db.commit()
    db.refresh(request)
    return _to_out(request)


def list_service_requests(db: Session, customer_id: int) -> list[ServiceRequestOut]:
    """All service requests raised by a customer, newest first."""
    _require_customer(db, customer_id)
    rows = db.scalars(
        select(ServiceRequest)
        .where(ServiceRequest.customer_id == customer_id)
        .order_by(ServiceRequest.created_at.desc(), ServiceRequest.id.desc())
    )
    return [_to_out(r) for r in rows]
