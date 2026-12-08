# distributed/ - machines for distributed execution

Status: interface and data model only. The scheduler (task assignment, rebalancing, checkpoints) does NOT exist and is decided separately.

## Done
- `models.py`: fields of a machine, validation, persistence in `distributed/machines.json` (created on the first save, atomic write; a corrupted file is not overwritten), JSON import/export.
- `remote.py`: connection check (TCP on the SSH port, then `ssh ... echo ok` if the client exists) and profiling (system, python, `nvidia-smi`, RAM, disk).
- `web_ui/machines_bp.py` (blueprint `bp`) and `web_ui/templates/machines.html` (page `/machines`).
- Tests: `tests/test_machines.py` (localhost and mocks only).

Fields per machine: name, host/IP, port, user, authentication (`agent` or `key` with ONLY the private key path), host key policy (`strict` by default, `accept-new` only if chosen), operating system, number and model of GPUs, RAM (GB), remote working directory, labels, notes, enabled, status (`non_verificata`, `online`, `offline`, `errore` + message + date), detected profile.

## API
| Method and path | Function |
|---|---|
| `GET /machines` | page |
| `GET /api/machines` | list, `count`, `enabled_count`, `ssh_client` |
| `POST /api/machines` | adds (201; 400 with `fields` if invalid) |
| `PUT /api/machines/<id>` | partial update |
| `DELETE /api/machines/<id>` | removes (the confirmation is in the page) |
| `POST /api/machines/<id>/check` | checks the connection and saves the status |
| `POST /api/machines/<id>/profile` | profiles and saves the profile (501 without an ssh client, 502 if the connection fails) |
| `GET /api/machines/export` | downloads the JSON |
| `POST /api/machines/import` | adds machines from JSON; all or nothing, no existing entry is overwritten |

Registration in `web_ui/app.py` (by whoever owns it): `from web_ui.machines_bp import bp as machines_bp; app.register_blueprint(machines_bp)`.

## Placeholder (to be defined)
The "Task assignment" section of the page: choice of the enabled machines (display only), empty algorithm x dataset x machine table, disabled start button. No API, no logic.

## Security
- Never passwords or key contents in the file: the fields `password`, `passphrase`, `private_key` and the like are rejected; only the key path is stored, and it is never read.
- Remote commands: only the fixed allowlist `REMOTE_COMMANDS` in `remote.py`, chosen by internal name; the client cannot send commands.
- `subprocess` with an argument list, never a shell. Host, user, port and key path are validated in the model and revalidated before building `ssh`; no values starting with `-`; `--` before the host.
- `BatchMode=yes`, `PasswordAuthentication=no`, `ConnectTimeout=5`: no password prompt. `StrictHostKeyChecking=yes` unless the machine explicitly chooses `accept-new`.
- Requests that modify data with an `Origin` different from the host are rejected (403).
- Known limits: no authentication on the APIs (like the rest of the web UI, meant for local use); "Check connection" opens a TCP connection to the host given by whoever uses the page, so the UI must not be exposed on untrusted networks. ssh error messages are shown in the page and may contain the key path. `machines.json` contains IPs and users of the lab: it must not be published.
- Profiling uses Linux/macOS commands (`uname`, `free`, `df`): on Windows machines the corresponding fields come out as errors, shown in the profile.
