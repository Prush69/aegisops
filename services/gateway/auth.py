from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Iterable

import jwt
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from services.gateway.db import Tenant, User, VirtualKey


class Role(str, Enum):
    ADMIN = "admin"
    OPERATOR = "operator"
    ANALYST = "analyst"
    VIEWER = "viewer"


@dataclass(frozen=True)
class TokenClaims:
    user_id: str
    tenant_id: str
    role: Role


@dataclass(frozen=True)
class CallerContext:
    tenant_id: str
    role: Role
    user_id: str | None = None
    key_id: str | None = None
    rpm_limit: int = 60
    tpm_limit: int = 120_000
    budget_limit_usd: float = 50.0


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000)
    return f"pbkdf2_sha256$200000${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iters_str, salt, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iters_str))
        return hmac.compare_digest(dk.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def hash_virtual_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def create_access_token(
    user_id: str,
    tenant_id: str,
    role: Role,
    secret: str,
    algorithm: str = "HS256",
    expire_minutes: int = 1440,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "tenant_id": tenant_id,
        "role": role.value,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, secret: str, algorithm: str = "HS256") -> TokenClaims:
    payload = jwt.decode(token, secret, algorithms=[algorithm])
    return TokenClaims(
        user_id=str(payload["sub"]),
        tenant_id=str(payload["tenant_id"]),
        role=Role(payload["role"]),
    )


def require_role(role: Role, allowed: Iterable[Role]) -> None:
    if role not in set(allowed):
        raise PermissionError(f"Role '{role.value}' lacks required permission.")


async def get_db_session(request: Request):
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session


async def authenticate_caller(
    request: Request,
    authorization: str | None = Header(default=None),
    session: AsyncSession = Depends(get_db_session),
) -> CallerContext:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    settings = request.app.state.settings

    if token.startswith("ags_"):
        key_hash = hash_virtual_key(token)
        result = await session.execute(
            select(VirtualKey, Tenant)
            .join(Tenant, Tenant.id == VirtualKey.tenant_id)
            .where(VirtualKey.key_hash == key_hash, VirtualKey.is_active.is_(True))
        )
        row = result.first()
        if row is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or inactive API key")
        vkey, tenant = row
        return CallerContext(
            tenant_id=tenant.id,
            role=Role(vkey.role),
            user_id=vkey.created_by_user_id,
            key_id=vkey.id,
            rpm_limit=vkey.rpm_limit,
            tpm_limit=vkey.tpm_limit,
            budget_limit_usd=min(vkey.budget_limit_usd, tenant.monthly_budget_usd),
        )

    try:
        claims = decode_access_token(token, secret=settings.jwt_secret, algorithm=settings.jwt_algorithm)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid JWT token") from exc

    user_row = (
        await session.execute(
            select(User, Tenant)
            .join(Tenant, Tenant.id == User.tenant_id)
            .where(User.id == claims.user_id, User.is_active.is_(True))
        )
    ).first()
    if user_row is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")
    user, tenant = user_row
    return CallerContext(
        tenant_id=tenant.id,
        role=Role(user.role),
        user_id=user.id,
        budget_limit_usd=tenant.monthly_budget_usd,
    )


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=8)
    tenant_name: str = Field(..., min_length=2, max_length=100)
    role: Role = Role.ADMIN
    monthly_budget_usd: float = Field(default=50.0, gt=0.0)


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    tenant_id: str
    role: Role


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    role: Role = Role.OPERATOR
    rpm_limit: int = Field(default=60, ge=1, le=10_000)
    tpm_limit: int = Field(default=120_000, ge=100, le=10_000_000)
    budget_limit_usd: float = Field(default=25.0, gt=0.0)


class KeyMetadataResponse(BaseModel):
    id: str
    tenant_id: str
    name: str
    key_prefix: str
    role: Role
    rpm_limit: int
    tpm_limit: int
    budget_limit_usd: float


class CreatedKeyResponse(KeyMetadataResponse):
    api_key: str


router = APIRouter(tags=["auth"])


@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
async def register(
    body: RegisterRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> AuthResponse:
    existing_user = (await session.execute(select(User).where(User.email == body.email))).scalar_one_or_none()
    if existing_user is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    tenant = (await session.execute(select(Tenant).where(Tenant.name == body.tenant_name))).scalar_one_or_none()
    if tenant is None:
        tenant = Tenant(
            id=f"ten_{uuid.uuid4().hex[:12]}",
            name=body.tenant_name,
            monthly_budget_usd=body.monthly_budget_usd,
        )
        session.add(tenant)
        await session.flush()

    user = User(
        id=f"usr_{uuid.uuid4().hex[:12]}",
        tenant_id=tenant.id,
        email=body.email,
        password_hash=hash_password(body.password),
        role=body.role.value,
    )
    session.add(user)
    await session.commit()

    settings = request.app.state.settings
    token = create_access_token(
        user_id=user.id,
        tenant_id=tenant.id,
        role=Role(user.role),
        secret=settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
        expire_minutes=settings.jwt_expire_minutes,
    )
    return AuthResponse(access_token=token, user_id=user.id, tenant_id=tenant.id, role=Role(user.role))


@router.post("/auth/login", response_model=AuthResponse)
async def login(
    body: LoginRequest,
    request: Request,
    session: AsyncSession = Depends(get_db_session),
) -> AuthResponse:
    user = (await session.execute(select(User).where(User.email == body.email))).scalar_one_or_none()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    settings = request.app.state.settings
    token = create_access_token(
        user_id=user.id,
        tenant_id=user.tenant_id,
        role=Role(user.role),
        secret=settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
        expire_minutes=settings.jwt_expire_minutes,
    )
    return AuthResponse(access_token=token, user_id=user.id, tenant_id=user.tenant_id, role=Role(user.role))


@router.post("/v1/keys", response_model=CreatedKeyResponse, status_code=status.HTTP_201_CREATED)
async def create_virtual_key(
    body: CreateKeyRequest,
    caller: CallerContext = Depends(authenticate_caller),
    session: AsyncSession = Depends(get_db_session),
) -> CreatedKeyResponse:
    try:
        require_role(caller.role, {Role.ADMIN, Role.OPERATOR})
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    raw_key = f"ags_{secrets.token_urlsafe(24)}"
    vkey = VirtualKey(
        id=f"key_{uuid.uuid4().hex[:12]}",
        tenant_id=caller.tenant_id,
        created_by_user_id=caller.user_id or "system",
        name=body.name,
        key_prefix=raw_key[:12],
        key_hash=hash_virtual_key(raw_key),
        role=body.role.value,
        rpm_limit=body.rpm_limit,
        tpm_limit=body.tpm_limit,
        budget_limit_usd=body.budget_limit_usd,
    )
    session.add(vkey)
    await session.commit()

    return CreatedKeyResponse(
        id=vkey.id,
        tenant_id=vkey.tenant_id,
        name=vkey.name,
        key_prefix=vkey.key_prefix,
        role=Role(vkey.role),
        rpm_limit=vkey.rpm_limit,
        tpm_limit=vkey.tpm_limit,
        budget_limit_usd=vkey.budget_limit_usd,
        api_key=raw_key,
    )


@router.get("/v1/keys", response_model=list[KeyMetadataResponse])
async def list_virtual_keys(
    caller: CallerContext = Depends(authenticate_caller),
    session: AsyncSession = Depends(get_db_session),
) -> list[KeyMetadataResponse]:
    rows = (
        await session.execute(
            select(VirtualKey).where(VirtualKey.tenant_id == caller.tenant_id, VirtualKey.is_active.is_(True))
        )
    ).scalars().all()
    return [
        KeyMetadataResponse(
            id=r.id,
            tenant_id=r.tenant_id,
            name=r.name,
            key_prefix=r.key_prefix,
            role=Role(r.role),
            rpm_limit=r.rpm_limit,
            tpm_limit=r.tpm_limit,
            budget_limit_usd=r.budget_limit_usd,
        )
        for r in rows
    ]
