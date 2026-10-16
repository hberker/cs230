# Label viewer

Review labelled chat parquet files: read chats, confirm / flip / flag / remove labels.

```
.venv/bin/python data/viewer/app.py [path.parquet]        # opens http://127.0.0.1:8765
.venv/bin/python data/viewer/app.py export path.parquet   # writes <name>.reviewed.parquet
```
Shortcut from any directory: `data/viewer/launch.sh [path.parquet]` (cds to the repo root, then runs the above).
Env: `PORT=1234` to change the port, `NO_BROWSER=1` to not open a tab.
Without a path, pick a file from the dropdown (every parquet under `data/`; files without the required columns are greyed out).

- Source parquet is never modified. Decisions autosave to `<name>.review.json` next to it; reopen to resume.
- Export: removed rows dropped, flips applied, `review_action` (ok/flip/flag/unreviewed) and `review_note` columns added. Flagged rows are kept unchanged.
- Long earlier messages are collapsed (click to expand). The last assistant message is always full, `key_span` highlighted.
- Filters: label, status, one metadata column=value, text search (messages, key_span, metadata).

## Shortcuts
| Key | Action |
|---|---|
| `j` / `→`, `k` / `←` | next / prev |
| `o` | OK |
| `f` | Flip |
| `b` | Flag (uses the note box) |
| `d` | Remove |
| `u` | Undo last action (this session) |
| `n` | focus note, `/` focus search, `Esc` leave field |

After an action the viewer advances to the next example.
