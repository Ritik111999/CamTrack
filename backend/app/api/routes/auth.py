"""Authentication and first-run admin setup routes."""

from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_session
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    login_rate_limiter,
    verify_password,
)
from app.models.database import AuditLog, User, UserRole
from app.schemas.api import LoginRequest, SetupRequest, Token, UserCreate, UserRead

router = APIRouter(prefix="/auth", tags=["auth"])


async def get_current_user(
    authorization: Optional[str] = Header(default=None, alias="authorization"),
    session: AsyncSession = Depends(get_session),
):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    token = authorization.split(" ", 1)[1]
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
    user_id = payload.get("sub")
    result = await session.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User inactive")
    return user


def require_role(allowed: list):
    async def dependency(user=Depends(get_current_user)):
        if user.role not in allowed:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient role")
        return user
    return dependency


@router.get("/setup-status")
async def setup_status(session: AsyncSession = Depends(get_session)):
    """Check whether first-run administrator creation is required."""
    count = (await session.execute(select(func.count(User.id)))).scalar() or 0
    return {"needs_setup": count == 0}


@router.post("/setup", response_model=Token, status_code=status.HTTP_201_CREATED)
async def first_run_setup(data: SetupRequest, session: AsyncSession = Depends(get_session)):
    """Create the initial administrator account when no users exist yet."""
    count = (await session.execute(select(func.count(User.id)))).scalar() or 0
    if count > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Administrator account already exists",
        )
    user = User(
        email=data.email.strip().lower(),
        hashed_password=hash_password(data.password),
        role=UserRole.administrator.value,
        is_active=True,
    )
    session.add(user)
    await session.flush()
    session.add(
        AuditLog(
            user_id=user.id,
            action="first_run_admin_created",
            entity_type="user",
            entity_id=user.id,
            details=f"Initial administrator {user.email} created",
        )
    )
    await session.commit()
    await session.refresh(user)
    token = create_access_token({"sub": user.id, "email": user.email, "role": user.role})
    return {"access_token": token, "token_type": "bearer", "user": user}


@router.post("/login", response_model=Token)
async def login(
    data: LoginRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    client_ip = request.client.host if request.client else "unknown"
    rate_key = f"{client_ip}:{data.email.lower()}"
    if not login_rate_limiter.check_and_record(rate_key):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Please wait a minute.",
        )

    result = await session.execute(select(User).where(User.email == data.email.strip().lower()))
    user = result.scalar_one_or_none()
    if not user or not verify_password(data.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    login_rate_limiter.reset(rate_key)
    token = create_access_token({"sub": user.id, "email": user.email, "role": user.role})
    return {"access_token": token, "token_type": "bearer", "user": user}


@router.post("/users", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def create_user(
    data: UserCreate,
    session: AsyncSession = Depends(get_session),
    admin=Depends(require_role(["administrator"])),
):
    existing = (await session.execute(select(User).where(User.email == data.email.strip().lower()))).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail="Email already exists")
    user = User(
        email=data.email.strip().lower(),
        hashed_password=hash_password(data.password),
        role=data.role,
        is_active=data.is_active,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return user


@router.post("/logout")
async def logout():
    return {"detail": "logged out"}


@router.get("/me", response_model=UserRead)
async def me(user=Depends(get_current_user)):
    return user
