import pytest

from services.gateway.auth import (
    Role,
    create_access_token,
    decode_access_token,
    hash_password,
    hash_virtual_key,
    require_role,
    verify_password,
)


def test_password_hash_and_verify():
    hashed = hash_password("S3cur3P@ssword!")
    assert hashed != "S3cur3P@ssword!"
    assert verify_password("S3cur3P@ssword!", hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_jwt_roundtrip_preserves_tenant_and_role():
    secret = "unit-test-secret-at-least-32-bytes"
    token = create_access_token(
        user_id="usr_1",
        tenant_id="ten_alpha",
        role=Role.OPERATOR,
        secret=secret,
        expire_minutes=60,
    )
    claims = decode_access_token(token, secret=secret)
    assert claims.user_id == "usr_1"
    assert claims.tenant_id == "ten_alpha"
    assert claims.role == Role.OPERATOR


def test_rbac_enforcement():
    require_role(Role.ADMIN, {Role.ADMIN, Role.OPERATOR})
    with pytest.raises(PermissionError):
        require_role(Role.VIEWER, {Role.ADMIN, Role.OPERATOR})


def test_virtual_key_hashing_is_deterministic_and_opaque():
    raw = "ags_live_1234567890abcdef"
    digest = hash_virtual_key(raw)
    assert len(digest) == 64
    assert raw not in digest
    assert digest == hash_virtual_key(raw)
