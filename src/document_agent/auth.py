"""First-party authentication with opaque revocable sessions."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import re
import secrets
from threading import BoundedSemaphore, Lock
from time import monotonic, time
from urllib.parse import urlsplit
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pymongo.errors import DuplicateKeyError
from starlette.concurrency import run_in_threadpool

from .store import LocalStore, MongoStore

ROOT = Path(__file__).resolve().parents[2]
TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
EMAIL = re.compile(r"[A-Za-z0-9!#$%&'*+/=?^_\x60{|}~.-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}")
HASHER = PasswordHasher(memory_cost=19456, time_cost=2, parallelism=1)
HASH_SLOTS = BoundedSemaphore(4)
router = APIRouter(prefix="/auth")


def error(status, code, headers=None):
    return HTTPException(status, {"code": code}, headers=headers)


class PublicUser(BaseModel):
    user_id: str
    full_name: str
    email: str


class UserRecord(PublicUser):
    normalized_email: str
    password_hash: str
    is_active: bool = True
    created_at: float
    updated_at: float


class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email: str = Field(max_length=254)
    password: str = Field(min_length=1, max_length=256, repr=False)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        value = value.strip()
        if not EMAIL.fullmatch(value):
            raise ValueError("Invalid email address")
        local, domain = value.rsplit("@", 1)
        if (len(local) > 64 or local.startswith(".") or local.endswith(".") or ".." in local
                or any(not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
                       for label in domain.split("."))):
            raise ValueError("Invalid email address")
        return value

    @field_validator("password")
    @classmethod
    def unicode_password(cls, value):
        value.encode("utf-8")
        return value


class Registration(Credentials):
    password: str = Field(min_length=15, max_length=256, repr=False)
    full_name: str = Field(min_length=2, max_length=100)

    @field_validator("full_name", mode="before")
    @classmethod
    def clean_name(cls, value):
        if isinstance(value, str):
            if any(not c.isprintable() for c in value):
                raise ValueError("Invalid name")
            return " ".join(value.split())
        return value


@dataclass(frozen=True)
class Settings:
    origin: str
    secure: bool
    idle_seconds: int
    absolute_seconds: int

    @property
    def cookie(self):
        return "__Host-documind_session" if self.secure else "documind_session_dev"

    @property
    def csrf_cookie(self):
        return "__Host-documind_csrf" if self.secure else "documind_csrf_dev"


def settings():
    origin = os.getenv("AGENT_PUBLIC_ORIGIN", "").rstrip("/")
    dev = os.getenv("AGENT_AUTH_LOCAL_HTTP") == "1"
    try:
        site = urlsplit(origin)
        idle = int(os.getenv("AGENT_SESSION_IDLE_SECONDS", "1800"))
        absolute = int(os.getenv("AGENT_SESSION_ABSOLUTE_SECONDS", "43200"))
        if (not site.hostname or site.path or site.query or site.fragment or site.username is not None
                or (dev and (site.scheme != "http" or site.hostname != "localhost"))
                or (not dev and site.scheme != "https")
                or not 1 <= idle <= absolute <= 604800):
            raise ValueError
    except ValueError:
        raise error(503, "auth_configuration_unavailable") from None
    return Settings(origin, not dev, idle, absolute)


def transport(request: Request):
    cfg = settings()
    if cfg.secure and request.url.scheme != "https":
        raise error(403, "https_required")
    if not cfg.secure and request.url.hostname not in ("localhost", "127.0.0.1"):
        raise error(403, "localhost_required")
    return cfg


def safe_token(value):
    return value if value and TOKEN.fullmatch(value) else None


def csrf_check(request: Request):
    cfg = transport(request)
    cookie = safe_token(request.cookies.get(cfg.csrf_cookie))
    header = safe_token(request.headers.get("x-csrf-token"))
    if (request.headers.get("origin") != cfg.origin
            or request.headers.get("sec-fetch-site") not in (None, "same-origin")
            or not cookie or not header or not hmac.compare_digest(cookie, header)):
        raise error(403, "csrf_rejected")


class JsonAccounts(LocalStore):
    """Reuse the file lock and atomic replace used by the document store."""
    def _read(self):
        try:
            return json.loads(self.filepath.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"users": {}, "sessions": {}}

    def create(self, user):
        with self._edit() as state:
            if user.normalized_email in state["users"]:
                return False
            state["users"][user.normalized_email] = user.model_dump()
        return True

    def user(self, email):
        return self._read()["users"].get(email)

    def upgrade(self, email, previous, new, timestamp):
        with self._edit() as state:
            user = state["users"].get(email)
            if user and user["password_hash"] == previous:
                user.update(password_hash=new, updated_at=timestamp)

    def issue(self, token_hash, record, now):
        with self._edit() as state:
            sessions = state["sessions"]
            for key in [key for key, value in sessions.items() if value["expires_at"] <= now]:
                del sessions[key]
            sessions[token_hash] = record

    def refresh(self, token_hash, now, idle):
        with self._edit() as state:
            session = state["sessions"].get(token_hash)
            if not session or min(session["expires_at"], session["idle_until"]) <= now:
                return None
            user = state["users"].get(session["email"])
            if not user or user["user_id"] != session["user_id"] or not user["is_active"]:
                return None
            session["idle_until"] = min(session["expires_at"], max(session["idle_until"], now + idle))
            return user

    def revoke(self, token_hash):
        with self._edit() as state:
            state["sessions"].pop(token_hash, None)


class MongoAccounts:
    def __init__(self, db):
        self.users = db["documind_users"]
        self.sessions = db["documind_sessions"]

    def create(self, user):
        try:
            self.users.insert_one({"_id": user.normalized_email, **user.model_dump()})
        except DuplicateKeyError:
            return False
        return True

    def user(self, email):
        return self.users.find_one({"_id": email})

    def upgrade(self, email, previous, new, timestamp):
        self.users.update_one({"_id": email, "password_hash": previous},
                              {"$set": {"password_hash": new, "updated_at": timestamp}})

    def issue(self, token_hash, record, now):
        self.sessions.insert_one({"_id": token_hash, **record})

    def refresh(self, token_hash, now, idle):
        from pymongo import ReturnDocument

        session = self.sessions.find_one_and_update(
            {"_id": token_hash, "expires_at": {"$gt": now}, "idle_until": {"$gt": now}},
            {"$max": {"idle_until": now + idle}}, return_document=ReturnDocument.AFTER)
        if session:
            return self.users.find_one({"_id": session["email"], "user_id": session["user_id"], "is_active": True})
        return None

    def revoke(self, token_hash):
        self.sessions.delete_one({"_id": token_hash})


@lru_cache(maxsize=1)
def accounts():
    if os.getenv("AGENT_BACKEND", "local").lower() == "mongodb":
        from .api import get_store
        store = get_store()
        if not isinstance(store, MongoStore):
            raise RuntimeError("Authentication store unavailable")
        return MongoAccounts(store.catalog.database)
    if os.getenv("AGENT_BACKEND", "local").lower() != "local":
        raise RuntimeError("Authentication store unavailable")
    return JsonAccounts(Path(os.getenv("AGENT_LOCAL_DATA_DIR", ROOT / "data/app")) / "accounts.json")


class RateLimit:
    def __init__(self):
        self.windows = {}
        self.lock = Lock()

    def check(self, request, action):
        key = action, request.client.host if request.client else "unknown"
        now = monotonic()
        limit = 8 if action == "login" else 5
        with self.lock:
            expiry, count = self.windows.get(key, (0, 0))
            if expiry <= now:
                if len(self.windows) >= 4096:
                    self.windows = {k: v for k, v in self.windows.items() if v[0] > now}
                if len(self.windows) >= 4096:
                    raise error(429, "auth_rate_limited", {"Retry-After": "60"})
                expiry, count = now + 60, 0
            if count >= limit:
                raise error(429, "auth_rate_limited", {"Retry-After": str(max(1, int(expiry - now) + 1))})
            self.windows[key] = expiry, count + 1


limits = RateLimit()


def token_digest(token):
    return sha256(token.encode("ascii")).hexdigest()


def public(row):
    return PublicUser(user_id=row["user_id"], full_name=row["full_name"], email=row["email"])


def current_user(request: Request) -> PublicUser:
    cfg = transport(request)
    token = safe_token(request.cookies.get(cfg.cookie))
    if not token:
        raise error(401, "authentication_required")
    try:
        row = accounts().refresh(token_digest(token), time(), cfg.idle_seconds)
        if row:
            return public(row)
    except Exception:
        raise error(503, "authentication_unavailable") from None
    raise error(401, "authentication_required")


def set_cookie(response, name, value, cfg, max_age):
    response.set_cookie(name, value, httponly=True, secure=cfg.secure, samesite="strict",
                        path="/", max_age=max_age)


@router.get("/csrf")
def csrf(request: Request, response: Response):
    cfg = transport(request)
    if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
        raise error(403, "csrf_rejected")
    token = safe_token(request.cookies.get(cfg.csrf_cookie)) or secrets.token_urlsafe(32)
    set_cookie(response, cfg.csrf_cookie, token, cfg, cfg.absolute_seconds)
    return {"csrf_token": token}


async def bounded_payload(request, schema):
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/json":
        raise error(415, "json_required")
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > 16384:
            raise error(413, "auth_payload_too_large")
        data.extend(block)
    try:
        return schema.model_validate_json(data)
    except ValidationError:
        raise error(422, "invalid_auth_input") from None


@lru_cache(maxsize=1)
def dummy_hash():
    return HASHER.hash(secrets.token_urlsafe(32))


def authenticate(request, response, credentials, action):
    cfg = transport(request)
    if not HASH_SLOTS.acquire(blocking=False):
        raise error(429, "auth_rate_limited", {"Retry-After": "1"})
    try:
        store = accounts()
        email = credentials.email.lower()
        timestamp = time()
        if action == "register":
            record = UserRecord(user_id=uuid4().hex, full_name=credentials.full_name,
                                email=credentials.email, normalized_email=email,
                                password_hash=HASHER.hash(credentials.password),
                                created_at=timestamp, updated_at=timestamp)
            if not store.create(record):
                raise error(409, "registration_unavailable")
            row = record.model_dump()
        else:
            row = store.user(email)
            fallback_hash = dummy_hash()
            encoded = row["password_hash"] if row else fallback_hash
            try:
                HASHER.verify(encoded, credentials.password)
            except (InvalidHashError, VerificationError):
                raise error(401, "invalid_credentials") from None
            if not row or not row["is_active"]:
                raise error(401, "invalid_credentials")
            if HASHER.check_needs_rehash(encoded):
                store.upgrade(email, encoded, HASHER.hash(credentials.password), timestamp)
        previous = safe_token(request.cookies.get(cfg.cookie))
        if previous:
            store.revoke(token_digest(previous))
        token = secrets.token_urlsafe(32)
        now = time()
        store.issue(token_digest(token), {"email": email, "user_id": row["user_id"],
                    "expires_at": now + cfg.absolute_seconds, "idle_until": now + cfg.idle_seconds}, now)
        set_cookie(response, cfg.cookie, token, cfg, cfg.absolute_seconds)
        return public(row)
    except HTTPException:
        raise
    except Exception:
        raise error(503, "authentication_unavailable") from None
    finally:
        HASH_SLOTS.release()


@router.post("/register", response_model=PublicUser, status_code=201, dependencies=[Depends(csrf_check)])
async def register(request: Request, response: Response):
    limits.check(request, "register")
    payload = await bounded_payload(request, Registration)
    return await run_in_threadpool(authenticate, request, response, payload, "register")


@router.post("/login", response_model=PublicUser, dependencies=[Depends(csrf_check)])
async def login(request: Request, response: Response):
    limits.check(request, "login")
    payload = await bounded_payload(request, Credentials)
    return await run_in_threadpool(authenticate, request, response, payload, "login")


@router.get("/me", response_model=PublicUser)
def me(request: Request):
    return request.state.workspace_user


@router.post("/logout", status_code=204, dependencies=[Depends(csrf_check)])
def logout(request: Request, response: Response):
    cfg = transport(request)
    expected_owner = request.headers.get("x-workspace-user")
    if expected_owner and current_user(request).user_id != expected_owner:
        raise error(401, "workspace_session_changed")
    token = safe_token(request.cookies.get(cfg.cookie))
    if token:
        try:
            accounts().revoke(token_digest(token))
        except Exception:
            raise error(503, "authentication_unavailable") from None
    response.delete_cookie(cfg.cookie, path="/", httponly=True, secure=cfg.secure, samesite="strict")
    response.delete_cookie(cfg.csrf_cookie, path="/", httponly=True, secure=cfg.secure, samesite="strict")
