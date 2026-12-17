#!/usr/bin/env bash
# Whether a job submitted with AZ_IDENTITY=user runs as the submitting account. Reads no secret and prints no token:
#   AZ_IDENTITY=user AZ_TIMEOUT=1800 scripts/azure/submit.sh identity-probe scripts/azure/identity_probe.sh
# Prints the node user, the names (not values) of the identity variables Azure ML set, and the type and audience of
# an on-behalf-of token for Key Vault (scripts/azure/job_identity.py probe). A policy that refuses user_identity
# command jobs stops the submission itself; a job that starts but gets no token fails here with the error code.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
echo "identity_probe: node user $(whoami)"
py="$(az_identity_python)"
"$py" -I "$SYNAPTEXT_ROOT/repo/scripts/azure/job_identity.py" probe
