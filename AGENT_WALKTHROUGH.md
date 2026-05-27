# Agent walkthrough — the FCM k-picker

A guided tour of the code in `agents/fcm_k_picker.py` and
`run_fcm_agent.py`. Read this top to bottom alongside the source files;
it explains *why* each piece is there, not just *what* it does.

If you've never built a Claude agent before, the three concepts you'll
walk away understanding are:

1. **The agent loop** — Claude in a turn-by-turn conversation with the
   ability to call tools.
2. **Custom tools** — Python functions you expose to Claude via the SDK,
   one of which doubles as the structured-output channel.
3. **System prompt design** — telling Claude what it's doing and giving
   it a hard exit condition.

---

## 1. The big picture

```
       you, at the terminal
              |
              v
   +-----------------------+
   |  run_fcm_agent.py     |   <-- orchestrator: scripts the whole flow
   +-----------------------+
              |
              | step A: edits config, runs run_parallel.py for sweep
              | step B: calls propose_k_for_varnames(...)
              | step C: prints proposals, asks "y/edit/abort?"
              | step D: edits config (writes chosen_classes), runs final fit
              v
   +-----------------------+
   |  agents/fcm_k_picker  |   <-- the agent definition
   +-----------------------+
              |
              | spawns Claude with:
              |   - system prompt (FCM context + exit rule)
              |   - built-in Read tool (PNGs + CSVs)
              |   - one custom tool: submit_proposals
              v
        Claude reads each
        elbow plot + table
        and calls submit_proposals
        with all proposals
              |
              v
        propose_k_for_varnames
        returns list[KProposal]
```

The split is deliberate: the *agent* does only the part that needs
judgement and vision (look at plot, pick k). The *orchestrator* does
everything else (run subprocesses, edit YAML, prompt for confirmation).
Small focused agents are easier to debug and behave more reliably than
"do everything" agents.

---

## 2. Setup (one-time)

### 2a. Install the Python deps

From the project root:

```
pip install -r requirements_agent.txt
```

This pulls in `claude-agent-sdk` (which itself ships with the Claude
Code CLI bundled) and `ruamel.yaml` (so editing `config_fcm.yml`
preserves the comments).

### 2b. Authenticate with Claude

You have two options. Pick one.

**Option 1 — API key.** Get one at
https://console.anthropic.com/settings/keys. Then set the environment
variable. On Windows PowerShell:

```
setx ANTHROPIC_API_KEY "sk-ant-..."
```

(open a new terminal after `setx` for it to take effect)

Or for the current shell session only:

```
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

**Option 2 — Claude.ai subscription.** If you have a Claude Pro or
Claude Max subscription, you can log into Claude Code with it instead
of getting an API key. The bundled CLI inside `claude-agent-sdk` is
Claude Code, so this works:

```
python -m claude_agent_sdk.cli login
```

(or, if you have Claude Code installed system-wide, just `claude login`)

Either path produces a working setup. API key is more predictable for
unattended/scheduled runs; subscription is fine for interactive use.

### 2c. Sanity check

```
python -c "from claude_agent_sdk import query; print('ok')"
```

Should print `ok` with no error.

---

## 3. Walking `agents/fcm_k_picker.py`

### 3a. The system prompt

(constant `SYSTEM_PROMPT` near the top of the file)

A few deliberate choices to call out:

- **Context up front.** The first paragraph explains FCM and what
  "membership" means. Without this, Claude has only a vague prior on what
  an "elbow" looks like in a fuzzy-clustering context.
- **Exact file paths described.** We tell Claude the naming convention
  (`<V>_fcm_elbow.png`, `<V>_dfMeanMemb.csv`) so it can construct paths
  itself rather than relying on the user message for every one.
- **An explicit exit rule.** "Call submit_proposals exactly once with
  all proposals, then stop." Without this, agents have a tendency to add
  chatty epilogues that waste tokens.
- **Guardrails.** "k must be an integer in [centres_min, centres_max]."
  These are repeated in the orchestrator (we re-validate after the agent
  returns) — defense in depth.

### 3b. The custom tool

`submit_proposals` is the *only* custom tool we define. The pattern:

```python
@tool(
    "submit_proposals",
    "Submit final k proposals for every varname. Call exactly once.",
    {"proposals": list},
)
async def submit_proposals(args):
    ...
```

Three things to notice:

1. **Schema as a dict.** The third arg, `{"proposals": list}`, is the
   input schema. Simple type per argument. The SDK constructs a JSON
   schema from this; Claude sees it and will pass `proposals` as a list.
2. **Async function returning content blocks.** Tool functions are
   coroutines that return `{"content": [{"type": "text", "text": "..."}]}`.
   That return value becomes the `tool_result` Claude sees in the next
   turn.
3. **The capture-via-closure trick.** We create a fresh `capture` dict
   per agent run and bind it into the tool with a factory function
   (`_make_submit_tool`). When Claude calls the tool, the tool stashes
   the args into the capture dict. The orchestrator reads that dict
   after the loop ends. This is how you get structured data *out* of an
   agent reliably.

### 3c. Why use a custom tool as the output channel?

You could ask Claude to "print a JSON array at the end" and parse the
text. We don't, for three reasons:

- The SDK validates the schema before the tool function runs. Bad JSON
  never reaches your code.
- The tool's existence in the prompt nudges Claude toward calling it
  rather than narrating. Models follow tool affordances better than they
  follow "please output X" requests.
- It composes. Today the tool just captures. Tomorrow you could have it
  immediately write to a database, send a Slack message, kick off the
  next phase — and the prompt doesn't change.

### 3d. The `ClaudeAgentOptions` block

```python
options = ClaudeAgentOptions(
    system_prompt=SYSTEM_PROMPT,
    allowed_tools=["Read", "mcp__k_picker__submit_proposals"],
    mcp_servers={"k_picker": server},
    max_turns=120,
    permission_mode="bypassPermissions",
    cwd=str(out_fcm_root.parent.parent),
)
```

- `allowed_tools`: the agent's tool allow-list. We give it `Read` (built
  in; covers both images and CSVs) and our custom tool. We do **not**
  give it Write/Edit/Bash — this agent has no business mutating files.
- The custom tool's wire name is `mcp__<server-name>__<tool-name>`.
  Server name is `k_picker` (set in `create_sdk_mcp_server`), tool name
  is `submit_proposals` (set in `@tool`). So:
  `mcp__k_picker__submit_proposals`.
- `permission_mode="bypassPermissions"` skips the interactive "Claude
  wants to use Read, allow?" prompt. Safe because the only tools it
  *can* use are already on the allowlist.
- `max_turns=120` is generous. A turn is roughly one Claude message +
  one tool call. For 22 varnames that's ~3 turns each (read PNG, read
  CSV, submit) plus a few for thinking, so 80 is enough; 120 is the
  safety margin.

### 3e. The agent loop itself

```python
async with ClaudeSDKClient(options=options) as client:
    await client.query(user_message)
    async for _ in client.receive_response():
        pass
```

This is the entire loop. `query(...)` sends the user message;
`receive_response()` is an async iterator that yields each message as
it streams. We don't care about the messages (the result comes via the
custom tool), but we must iterate to drive the loop forward.

If you want to log what the agent is doing — useful while you're still
trusting/debugging it — replace the `pass` with `print(_)`. You'll see
text blocks, tool calls, and tool results stream past.

---

## 4. Walking `run_fcm_agent.py`

### 4a. Why a separate orchestrator at all

The orchestrator's job is deterministic plumbing: edit YAML, fire off
subprocesses, prompt the user. None of that needs an LLM, and putting
it inside the agent would (a) waste tokens, (b) require granting the
agent Write + Bash, which means it could in principle do anything.
Keeping it outside the agent makes the agent's blast radius tiny.

### 4b. The YAML round-trip dance

PyYAML's `safe_dump` strips comments and reorders keys. Your
`config_fcm.yml` has lots of helpful comments. So we prefer
`ruamel.yaml` (which round-trips comments and key order). If
`ruamel.yaml` isn't installed we fall back to PyYAML with a loud
warning so you notice and install it.

### 4c. Running `run_parallel.py` as a subprocess

We could import the orchestrator and call its functions directly, but
`run_parallel.py` uses `ProcessPoolExecutor`, which gets unhappy when
imported and re-entered. A plain `subprocess.run([sys.executable,
"run_parallel.py", "fcm"])` is cleaner.

### 4d. The interactive confirmation prompt

The `interactive_confirm` function loops until the user is happy. The
prompt accepts:

- `<enter>` or `y` — accept the table as shown
- `q` — abort
- `VAR=k VAR=k ...` — override specific rows

Overrides accumulate across re-prompts, so you can do `BPH=9` then
`HL=6` separately and both take effect. Wrong input gives a per-line
error and re-prompts.

If you'd rather skip the prompt entirely (for a scheduled/headless run),
pass `--auto-confirm`.

### 4e. Verification at the end

After the final FCM run, we check that every
`data/out_fcm/<varname>/<varname>_fcm.csv` exists. If any are missing,
exit non-zero so a CI/cron caller notices. This is the "audit step"
mentioned in your process summary, applied to just the FCM phase.

---

## 5. Running it

### First run (full flow)

```
cd C:\Users\jsambatti\Documents\fcm_lda_zscores
python run_fcm_agent.py
```

This will:

1. Force `optimization: true` in `config_fcm.yml`.
2. Run the sweep across all 22 varnames (your existing R subprocesses).
   *This is the slow part — same time as `python run_parallel.py fcm`.*
3. Call the agent, which reads 22 elbow PNGs and 22 dfMeanMemb CSVs.
4. Print the proposal table; you confirm/edit.
5. Write `chosen_classes` and flip `optimization: false`.
6. Re-run `run_parallel.py fcm` for the final fits.
7. Verify and print summary.

### Debug subsets

Just one or two varnames at a time while you're getting comfortable:

```
python run_fcm_agent.py --varnames BPH HL
```

### Reusing an existing sweep

If you already have elbow plots from a previous run and just want to
re-do the k picking + final fit:

```
python run_fcm_agent.py --skip-sweep
```

### Just see what the agent suggests, no final fit

```
python run_fcm_agent.py --skip-final
```

### Test the agent in isolation

Without running any R scripts at all (useful for iterating on the
prompt):

```
python -m agents.fcm_k_picker --varnames BPH HL --out-root ./data/out_fcm
```

---

## 6. What to read next

- `examples/` in the
  [claude-agent-sdk-python repo](https://github.com/anthropics/claude-agent-sdk-python/tree/main/examples) —
  particularly `mcp_calculator.py` for a clean second look at the
  custom-tool pattern.
- [Hooks](https://docs.claude.com/en/api/agent-sdk/hooks) — Python
  callbacks that fire before/after every tool call. The natural next
  upgrade if you want to e.g. log every PNG the agent reads, or block
  it from reading anything outside `data/out_fcm/`.
- [Permissions](https://docs.claude.com/en/api/agent-sdk/permissions)
  — for tightening `bypassPermissions` to something safer if this
  agent ever runs against untrusted input.

---

## 7. Where to extend next (for the rest of the pipeline)

This file only covers FCM. The same pattern translates straight to
LDA and z-scores, but those phases don't actually need an agent —
they have no judgement step, just deterministic computation. So the
"agent" mental model is overkill there; a plain orchestrator script
extension (LDA → z-scores) is the right thing. We can build that next
once you're happy with this.

If you *do* want to add an audit agent (checking outputs make sense,
flagging anomalies), that's a natural follow-on. Same pattern as
fcm_k_picker.py but pointed at a different set of files.
