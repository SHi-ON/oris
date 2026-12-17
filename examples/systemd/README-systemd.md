# Running `oris serve` under systemd (user service)

This is a draft example for running the Oris speech server as a
systemd **user** service. It is not installed by anything in this
repository. It assumes a Linux host with a systemd user manager, a
release binary, and downloaded models.

The unit binds `127.0.0.1:18080` only. See "Why loopback only"
below before considering any other bind address.

## Files

- `oris.service` — the user unit. Edit the binary path and models
  directory in `ExecStart` if your layout differs from the defaults
  (`~/.local/bin/oris` and `~/oris-models`).

## Install

```sh
# 1. Put the binary where the unit expects it (or edit ExecStart).
mkdir -p ~/.local/bin ~/oris-models
cp /path/to/oris ~/.local/bin/oris
chmod +x ~/.local/bin/oris

# 2. Fetch the models the unit will load. The engine loads before
#    binding, so missing models mean the service exits at startup.
~/.local/bin/oris --models-dir ~/oris-models models download --all
~/.local/bin/oris --models-dir ~/oris-models models list

# 3. Install the unit into the user manager and start it.
mkdir -p ~/.config/systemd/user
cp examples/systemd/oris.service ~/.config/systemd/user/oris.service
systemctl --user daemon-reload
systemctl --user enable --now oris.service

# 4. Check it.
systemctl --user status oris.service
curl -fsS http://127.0.0.1:18080/health/ready
```

To pick the unit up from a checkout instead of copying it (so edits
to the file apply immediately), symlink it:

```sh
ln -sfn "$PWD/examples/systemd/oris.service" ~/.config/systemd/user/oris.service
systemctl --user daemon-reload
```

A `systemctl --user link` of the absolute path works the same way.
Copying is the boring option and is what the steps above use.

## Logs and day-to-day control

```sh
journalctl --user -u oris.service -f      # follow logs
journalctl --user -u oris.service -n 100  # last 100 log lines
systemctl --user restart oris.service
systemctl --user stop oris.service
systemctl --user disable --now oris.service
```

`oris serve` logs its startup (engine load, listen address) and its
shutdown signal to stderr, which the unit sends to the journal.

## Why loopback only

`oris serve` has no authentication. Its `--host` default is
`127.0.0.1`, the server prints a warning when asked to bind a
non-loopback address, and this unit passes `--host 127.0.0.1`
explicitly so nobody widens exposure by editing defaults.

Keep it that way. If another machine needs the service:

- Reach it over an encrypted tunnel you control (for example SSH
  forwarding, `ssh -L 18080:127.0.0.1:18080 <host>`), so the traffic
  and the trust decision stay with you.
- Or put a reverse proxy or tunnel front door that you own in front
  of the loopback port, with its own access controls.

Do not expose the port directly to a public network without an
explicit owner decision. Anyone who can reach an unauthenticated
speech server can use it, and the request body cap (50 MiB) is the
only built-in limit.

## Hardening in the unit, directive by directive

| Directive | Why it is there |
| --- | --- |
| `PrivateTmp=true` | The service gets a private `/tmp`, so it cannot read other processes' temp files or be tricked by planted ones. |
| `PrivateDevices=true` | No access to host devices. The server needs only sockets and files. |
| `ProtectSystem=strict` | The whole filesystem hierarchy is read-only outside API filesystems. A compromised or buggy process cannot rewrite the system, other services, or the binary. |
| `ReadWritePaths=%h/oris-models` | The single writable exception: the models directory, which holds downloaded models and any engine cache. Everything else stays read-only. |
| `ProtectHome=read-only` | Home is readable (the models live there) but not writable, except through the `ReadWritePaths` exception above. |
| `ProtectKernelTunables=true`, `ProtectKernelModules=true`, `ProtectControlGroups=true` | The service cannot change kernel parameters, load modules, or tamper with cgroup limits. |
| `NoNewPrivileges=true` | The process can never gain privileges through setuid/setgid binaries or file capabilities. |
| `CapabilityBoundingSet=` (empty) | Drops all Linux capabilities. Binding an unprivileged port (18080) and reading model files need none. |
| `RestrictSUIDSGID=true` | Belt and braces next to `NoNewPrivileges`: setuid/setgid creation is blocked in the service's namespace. |
| `MemoryMax=8G` | Speech models run at roughly 1 to 2G RSS. 8G leaves headroom for model load plus concurrent requests while stopping a runaway process from taking the whole host. Lower it on small hosts. |
| `LimitNOFILE=65536` | Raises the file-descriptor ceiling above the usual user soft limit of 1024 for concurrent uploads and engine threads. This is a ceiling, not an allocation. |
| `UMask=0077` | Files the service creates are private to the user by default. |
| `Restart=on-failure`, `RestartSec=5s`, `StartLimitBurst=5` per 60s | A crashed server comes back after a short pause, but a persistently broken install stops restart-looping and leaves the failure visible in `systemctl --user status`. |
| `TimeoutStopSec=30s` | Gives the server's graceful SIGTERM shutdown time to finish in-flight work before systemd escalates. |

Deliberately not set: `MemoryDenyWriteExecute=true` and a syscall
allowlist. Native inference libraries (the sherpa-onnx and nspeech
backends) may need writable executable mappings or syscalls a stock
allowlist would reject. Add those only after testing on the target
host, and treat a failure there as a host-specific finding, not a
reason to loosen the rest of the unit.

## Configuration alternatives

- **Engine.** The unit uses `--engine sherpa`, the CLI default.
  For the nspeech backend, change it to `--engine nspeech` in
  `ExecStart` and restart. The binary must have been built with
  that feature, or the service exits at load time.
- **Models directory.** The precedence is: `--models-dir` flag,
  then the `ORIS_MODELS_DIR` environment variable, then `./models`.
  The unit uses the flag. To use the environment variable instead,
  drop `--models-dir` from `ExecStart` and uncomment the
  `Environment=ORIS_MODELS_DIR=...` line in the unit, then run
  `systemctl --user daemon-reload`.
- **Threads.** `--threads` defaults to 4 in the CLI. Add it to
  `ExecStart` if the host needs a different count.

## Upgrade

```sh
# 1. Stop, replace the binary, start again.
systemctl --user stop oris.service
cp /path/to/new/oris ~/.local/bin/oris
systemctl --user start oris.service
curl -fsS http://127.0.0.1:18080/health/ready
```

If the new build expects newer models, re-run the download step
from "Install" while the service is stopped, then start it.

## Rollback

Keep the previous binary until the new one is verified:

```sh
# Before upgrading, park the current binary:
cp ~/.local/bin/oris ~/.local/bin/oris.previous

# Roll back:
systemctl --user stop oris.service
cp ~/.local/bin/oris.previous ~/.local/bin/oris
systemctl --user start oris.service
curl -fsS http://127.0.0.1:18080/health/ready
journalctl --user -u oris.service -n 50
```

If the unit file itself changed during the upgrade, restore the
old copy of `oris.service` in `~/.config/systemd/user/` and run
`systemctl --user daemon-reload` before starting.

## Uninstall

```sh
systemctl --user disable --now oris.service
rm ~/.config/systemd/user/oris.service
systemctl --user daemon-reload
# Optional: remove ~/.local/bin/oris and ~/oris-models.
```

## Open questions for the host owner (Viva)

These are flagged, not solved, in this draft:

1. **Lingering user manager.** A `--user` service starts at login
   and normally stops at logout. For the server to survive logout,
   reboot, and run unattended, the user needs logind lingering
   enabled (`sudo loginctl enable-linger <user>`), which is a host
   policy decision. Without it the service is a login-session
   service only.
2. **Boot ordering.** Even with lingering, confirm the user manager
   starts early enough at boot for whatever depends on
   `127.0.0.1:18080`.
3. **Remote access path.** If anything off-host must reach the
   server, decide the tunnel or front-door approach explicitly
   (see "Why loopback only"). Do not change `--host` to a public
   interface as a shortcut.
4. **Resource ceilings.** `MemoryMax=8G` and `LimitNOFILE=65536`
   are starting points sized for a dedicated host. Confirm them
   against the host's total RAM and what else runs there.
5. **Binary and models location.** The defaults
   (`~/.local/bin/oris`, `~/oris-models`) suit a fresh user
   install. A host that keeps checkouts and models elsewhere
   should edit `ExecStart` and `ReadWritePaths` together (the
   models path must be in both).

## Validation

On a systemd host, check the unit before installing it:

```sh
systemd-analyze verify ~/.config/systemd/user/oris.service
```

This parses the unit and reports problems such as unknown
directives or a missing `ExecStart` binary. It does not prove the
models directory exists or that the engine loads. Confirm those
with `models list` and the readiness check above.
