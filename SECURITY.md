# Security policy

ARMOR runs untrusted x86 code: the programs and games it translates. It is not a sandbox, and translated code runs with the same privileges as the process that hosts it. Bugs that matter here include:

- translated code escaping the guest's intended behaviour (writing or executing host memory it shouldn't, bypassing W^X or `PAGE_GUARD` semantics, running stale code after a write);
- memory-safety bugs in the runtime reachable from guest code or guest-controlled data (PE headers, `.pdata`, ELF headers, `.armorcache` files);
- `.armorcache` handling that loads a record for code that doesn't match it;
- `armor-linux` syscall, `ptrace` or seccomp handling that lets a guest do what the equivalent native process couldn't.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | ✅ |

## Reporting a vulnerability

Please report privately through GitHub: the repository's **Security** tab → **Report a vulnerability**, or by email to `ignacio@post.com`. Do not open a public issue.

Include the ARMOR version or commit, host (SoC or CPU, OS, kernel, Wine/Proton version), which frontend (ARM64EC DLL, WoW64 DLL, `armor-linux`), and a reproducer: ideally a small program or the instruction bytes.

We acknowledge reports within 7 days, agree on a disclosure date with you (90 days at most by default), and credit you in the release notes unless you prefer otherwise.
