# Contributing

Thanks for taking a look.

## Before you open a pull request

```bash
pip install -r requirements-dev.txt
./scripts/check.sh
```

That is the same command CI runs. It needs no API keys and makes no
network calls, so it should pass on a fresh clone.

Read [AGENTS.md](AGENTS.md) first. It lists the things about this
repository that will surprise you, such as the server having to be
started from `app/` and two modules defining routes that nothing mounts.

## What makes a change easy to accept

- One concern per pull request, with a commit message that says why.
- A test that fails without your change. For image or bitmap work, assert
  on bytes, not on "it looked right".
- No new dependency for something a few lines of the standard library
  can do.
- Documentation that matches the code. If a route or a flag does not
  exist, do not describe it.

## Things to leave alone unless that is the point of the change

- The duplication between `app/main.py` and `app/utils.py`. It is known
  and tracked, and splitting it apart halfway is worse than either state.
- The startup check in `app/config.py` that raises when a required key is
  missing. Set the variable instead of softening the check.
- Public route paths and response shapes. An ESP32 in the field reads
  them.

## Reporting a bug

Open an issue with the command you ran, what you expected and what
happened. For anything security related, follow [SECURITY.md](SECURITY.md)
instead of opening an issue.
