---
name: blue-demon-access
description: How to reach the blue-demon experiment server (credentials location, ssh pattern, gotchas)
metadata:
  type: reference
---

Blue-demon is the short/medium experiment host assigned by the current matrix. Host
`192.168.241.149`, user `iarroyof`, repo `~/set-attention`, 2× RTX 4090. Lizmark is
`192.168.241.205`, the same user/repo, 2× RTX 6000 Ada. Each host is authoritative only for its
assigned cells; the local workspace holds canonical documentation and merged analysis.

HOST PREFERENCE (user directive 2026-07-20): if a test/probe/launch needs
≤24 GB VRAM, use **blue-demon** — its RTX 4090s are faster. Reserve Lizmark
for work that needs >24 GB (or massive parallelism). Applies to probes,
tests, and any launch that fits a 4090.

OFF-LAN ACCESS (verified 2026-07-23): Tailscale network `ai.deploys@gmail.com`.

**Always use `scripts/sa_ssh.sh` for host access** — it auto-detects the
network (LAN probe, 10-min cache) and falls back to Tailscale on access
error, retrying once in the other mode (user directive 2026-07-23: LAN is
the normal path; Tailscale is temporary fallback only):

- `scripts/sa_ssh.sh blue|lizmark [cmd...]`
- `scripts/sa_ssh.sh blue|lizmark scp <args>`
- `scripts/sa_ssh.sh mode` (print detected mode: `lan` or `tailscale`)

Underlying routes, for reference:

- blue-demon Tailscale IP: `100.64.104.123` (tailscaled on the host). From
  anywhere: `sshpass -f ~/.ssh/.sshpass ssh iarroyof@100.64.104.123`.
- Lizmark has NO Tailscale; reach it through blue-demon as jump host:
  `sshpass -f ~/.ssh/.sshpass ssh -J iarroyof@100.64.104.123 iarroyof@192.168.241.205`
  (sshpass answers both password prompts; same password file). `scp`/`ssh -J`
  works the same way (`scp -J ...` or `-o ProxyJump=`).
- Local machine: Tailscale runs on the Windows host (this laptop,
  100.67.206.68); WSL2 routes through it — no tailscale client needed inside
  WSL. The Windows Tailscale app must be running and logged in.
- Optional hardening: install Tailscale on Lizmark (needs sudo + `tailscale
  up` login) to drop the jump hop; not required.

CREDENTIALS (do not print or commit the secret): use `sshpass -f ~/.ssh/.sshpass` for both hosts.
Do not parse structured repo-parent credential files.

ACCESS PATTERN: from WSL/Linux use
`sshpass -f ~/.ssh/.sshpass ssh iarroyof@<host>`. Run project/PyTorch commands in the
`set-attention:latest` container. For multi-line remote commands, prefer a checked-in script or
`ssh ... 'bash -s'`.

FROM BLUE-DEMON ITSELF TO LIZMARK (set up 2026-09-07): blue-demon has no
`sshpass`/password file of its own (that pattern is WSL/Windows-workspace
only) and had no prior key trust to Lizmark. A dedicated keypair now exists:
`~/.ssh/id_lizmark` on blue-demon (ed25519, no passphrase, scoped only to
this one purpose — not reused for GitHub or anything else), installed into
Lizmark's `~/.ssh/authorized_keys`. `~/.ssh/config` on blue-demon has a
`Host lizmark` alias (`HostName 192.168.241.205`, `User iarroyof`,
`IdentityFile ~/.ssh/id_lizmark`), so from blue-demon just run
`ssh lizmark <cmd>` / `scp ... lizmark:...` — no password, no sshpass, no
`scripts/sa_ssh.sh` needed for this leg. Verified with `-o BatchMode=yes`
(pure key auth, no password fallback). If this trust is ever lost (new
Lizmark install, rotated keys), re-bootstrap once via `ssh-copy-id` with the
Lizmark password, then it's durable again.

CLAUDE CODE PERMISSION PROMPTS FOR THIS LEG: `.claude/settings.local.json` on
blue-demon (gitignored, host-local, not synced by git/GitHub) carries an
allowlist so routine `ssh lizmark ...` / `scp ... lizmark:...` calls don't
prompt every time:

```json
{
  "permissions": {
    "allow": [
      "Bash(ssh lizmark *)",
      "Bash(scp * lizmark:*)",
      "Bash(scp lizmark:* *)"
    ]
  }
}
```

Deliberately narrow: no generic `ssh *`, no `docker run`, no launch/training
scripts — those must keep prompting. Because this file is gitignored, a fresh
clone or a different agent/host will NOT have it; recreate it (same content,
under `~/set-attention/.claude/settings.local.json` on blue-demon) if it's
missing and the key-auth setup above is already in place. Do not commit it —
it's host-local convenience, not project policy.

Follow `docs/sd_dense_paper5_matrix.md` for host ownership and `audit/phase_sd_status.md` for live
state. Verify completion from processes, metadata, epoch rows, and logs before summarizing.
