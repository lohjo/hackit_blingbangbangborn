# Security policy

## Reporting a vulnerability

Report it privately through GitHub security advisories:
[Security tab, Report a vulnerability](https://github.com/lohjo/hackit_blingbangbangborn/security/advisories/new).

Please do not open a public issue for a vulnerability.

Include what you did, what happened and which commit you tested. Expect
a first reply within a few days. This is a small hobby project and there
is no bounty.

## Supported versions

Only the current `main` branch.

## What this project does with your keys

API keys are read from `.env` at startup by `app/config.py` and passed
to the provider SDKs. No code path prints or stores a key value, but
provider exceptions are logged verbatim, so treat server logs as
sensitive. `.env` is gitignored and a test fails if it is ever tracked;
only `.env.example` is in the repository.

## Known limitations

This is a single-process hackathon service, not a hardened one. Running
it on a public address exposes an unauthenticated image generation
endpoint that spends your API credits. Keep it on a local network, or
put authentication in front of it.
