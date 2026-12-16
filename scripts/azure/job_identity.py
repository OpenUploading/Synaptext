"""The identity of an Azure ML job submitted with AZ_IDENTITY=user (scripts/azure/submit.sh), on the node.

    job_identity.py probe                 what identity the job runs as; reads no secret, prints no token
    job_identity.py secret <vault> <name> the value of one Key Vault secret, on stdout only

A user_identity job gets its submitter's tokens through Azure ML's on-behalf-of endpoint (AzureMLOnBehalfOfCredential).
`secret` is for a step script that captures the value into its own process environment, as
families/attempted_speech/azure_dryad.sh does: VALUE="$(python -I job_identity.py secret ...)". It writes the value
to stdout and nothing else; every message goes to stderr and names the vault, the secret and the error code, never a
value or a token. Run it with the env az_identity_python (scripts/azure/lib.sh) builds, with -I.
"""
import base64
import json
import os
import sys

VAULT_SCOPE = "https://vault.azure.net/.default"


def _err(msg: str) -> int:
    print(f"job_identity: {msg}", file=sys.stderr)
    return 1


def _code(e: Exception) -> str:
    """An exception's type, HTTP status and error code: never its message, which may quote a request."""
    status = getattr(e, "status_code", None)
    code = getattr(getattr(e, "error", None), "code", None)
    return " ".join(str(p) for p in (type(e).__name__, status, code) if p)


def _credential():
    from azure.ai.ml.identity import AzureMLOnBehalfOfCredential
    return AzureMLOnBehalfOfCredential()


def probe() -> int:
    names = sorted(k for k in os.environ if any(t in k.upper() for t in ("OBO", "MSI", "IDENTITY")))
    print(f"identity variables set (names only): {' '.join(names) or 'none'}")
    try:
        token = _credential().get_token(VAULT_SCOPE).token
    except Exception as e:  # noqa: BLE001: report what failed, then stop
        return _err(f"no on-behalf-of token for Key Vault: {_code(e)}")
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except Exception as e:  # noqa: BLE001
        return _err(f"token is not a readable JWT: {type(e).__name__}")
    print("on-behalf-of token for Key Vault: obtained (not shown)")
    print(f"  idtyp={claims.get('idtyp', '-')} (user = the submitting account; app = a service principal or managed identity)")
    print(f"  aud={claims.get('aud', '-')}  object id present: {'oid' in claims}")
    return 0


def secret(vault: str, name: str) -> int:
    if not vault.replace("-", "").isalnum() or not name.replace("-", "").isalnum():
        return _err("vault and secret names are letters, digits and dashes")
    from azure.keyvault.secrets import SecretClient
    try:
        value = SecretClient(f"https://{vault}.vault.azure.net", _credential()).get_secret(name).value
    except Exception as e:  # noqa: BLE001
        return _err(f"cannot read secret {name} from vault {vault}: {_code(e)}")
    if not value or not value.strip():
        return _err(f"secret {name} in vault {vault} is empty")
    sys.stdout.write(value.strip())
    return 0


def main(argv: list) -> int:
    if argv[:1] == ["probe"] and len(argv) == 1:
        return probe()
    if argv[:1] == ["secret"] and len(argv) == 3:
        return secret(argv[1], argv[2])
    return _err("usage: job_identity.py probe | job_identity.py secret <vault> <name>")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
