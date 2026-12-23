"""Authentication, credential encryption, URL validation, and security utilities."""

import base64
import hashlib
import ipaddress
import re
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import bcrypt
from jose import JWTError, jwt

from app.config import get_rtsp_allowed_networks, settings

ALLOWED_STREAM_SCHEMES = {"rtsp", "rtsps", "http", "https"}


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


def create_access_token(
    data: Dict[str, Any], expires_delta: Optional[timedelta] = None
) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        return jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
    except JWTError:
        return None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------- Reversible Credential Encryption (for camera RTSP/HTTP passwords) ----------

def _get_fernet():
    """Derive a Fernet key from SECRET_KEY (uses cryptography, installed with python-jose)."""
    from cryptography.fernet import Fernet

    digest = hashlib.sha256(settings.secret_key.encode("utf-8")).digest()
    key = base64.urlsafe_b64encode(digest)
    return Fernet(key)


def encrypt_secret(plaintext: str) -> str:
    """Encrypt a camera credential before persisting to DB."""
    if not plaintext:
        return ""
    try:
        return "enc:" + _get_fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")
    except Exception:
        # Never store plaintext if encryption unexpectedly fails
        raise RuntimeError("Failed to encrypt camera credential")


def decrypt_secret(ciphertext: Optional[str]) -> Optional[str]:
    """Decrypt a stored camera credential for internal stream connection only."""
    if not ciphertext:
        return None
    if not ciphertext.startswith("enc:"):
        return None
    try:
        return _get_fernet().decrypt(ciphertext[4:].encode("utf-8")).decode("utf-8")
    except Exception:
        return None


def mask_stream_url(url: Optional[str]) -> Optional[str]:
    """Strip embedded username/password from stream URLs before returning or logging."""
    if not url:
        return url
    try:
        parsed = urlparse(url)
        if parsed.username or parsed.password:
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            port = f":{parsed.port}" if parsed.port else ""
            netloc = f"***:***@{host}{port}"
            return urlunparse(parsed._replace(netloc=netloc))
        return url
    except Exception:
        return re.sub(r"://[^/@]+@", "://***:***@", url)


def inject_stream_credentials(
    url: str, username: Optional[str], password: Optional[str]
) -> str:
    """Internal helper to build an authenticated URL for OpenCV only. Never log result."""
    if not url or not username:
        return url
    try:
        parsed = urlparse(url)
        if parsed.username:
            return url
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port else ""
        from urllib.parse import quote

        u = quote(username, safe="")
        p = quote(password or "", safe="")
        netloc = f"{u}:{p}@{host}{port}" if password else f"{u}@{host}{port}"
        return urlunparse(parsed._replace(netloc=netloc))
    except Exception:
        return url


def validate_stream_url(url: Optional[str], camera_type: str = "rtsp") -> Tuple[bool, str]:
    """Validate camera stream URL protocol and target network allowlist."""
    if not url:
        return True, "ok"
    if camera_type == "file":
        return True, "ok"
    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Malformed stream URL"
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_STREAM_SCHEMES:
        return False, f"Disallowed stream protocol '{scheme}'. Allowed: {', '.join(sorted(ALLOWED_STREAM_SCHEMES))}"
    host = parsed.hostname
    if not host:
        return False, "Stream URL must include a host"
    # Validate IP allowlist if host is an IP address
    allowed_nets = get_rtsp_allowed_networks()
    if allowed_nets:
        try:
            ip = ipaddress.ip_address(host)
            if not any(ip in ipaddress.ip_network(n, strict=False) for n in allowed_nets):
                return False, f"Camera IP {host} is outside administrator-approved networks"
        except ValueError:
            # Hostname (DNS) allowed only if not blatantly local metadata IP; admins can configure
            if host.lower() in {"metadata.google.internal"}:
                return False, "Disallowed camera hostname"
    return True, "ok"


# ---------- Simple In-Memory Login Rate Limiter ----------

class LoginRateLimiter:
    """Sliding-window rate limiter to protect /auth/login from brute force."""

    def __init__(self, max_attempts: int = 10, window_seconds: int = 60):
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._attempts: Dict[str, List[float]] = defaultdict(list)

    def check_and_record(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self.window_seconds
        with self._lock:
            recent = [t for t in self._attempts[key] if t > cutoff]
            if len(recent) >= self.max_attempts:
                self._attempts[key] = recent
                return False
            recent.append(now)
            self._attempts[key] = recent
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._attempts.pop(key, None)


login_rate_limiter = LoginRateLimiter()
