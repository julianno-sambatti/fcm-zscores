# Setting up the local-LLM k-picker

The pipeline can use a **local** open-source LLM (running on your own
machine via [Ollama](https://ollama.com)) instead of the cloud Claude
agent or the deterministic numeric picker. This is text-only — the
local LLM reads `dfMeanMemb.csv` and `cluster_sizes.csv` and applies
the C1–C5 criteria. No vision, no cloud calls, no API key.

This doc walks you through installing Ollama, pulling a model, and
pointing the pipeline at it.


## 1. Install Ollama

Ollama is free, MIT-licensed, and runs on Linux, Mac, and Windows.

### Linux / WSL

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

After install, the Ollama server should be running on
`http://localhost:11434`. Check:

```bash
curl http://localhost:11434/api/tags
```

You should see a JSON response (empty `models` list is fine).

### macOS

Download from https://ollama.com/download — it's a normal `.app`. Launch
it once and it runs in the menu bar. Same URL: `http://localhost:11434`.

### Windows (native, not WSL)

Download the installer from https://ollama.com/download/windows. After
install it auto-starts; check `http://localhost:11434` in your browser.

If you're running the pipeline from WSL but Ollama on Windows native,
the pipeline should still reach `http://localhost:11434` from inside
WSL. If not, use `http://host.docker.internal:11434` or your Windows
host's IP.


## 2. Pull a model

The picker is text-only, so you can use any decent text model. Tested
combinations (smaller = faster, larger = better reasoning):

| Model | Disk | Speed (CPU) | Notes |
|---|---|---|---|
| `qwen2.5:7b` | ~5 GB | 5–15 s/varname | Default. Good balance. |
| `llama3.1:8b` | ~5 GB | 5–15 s/varname | Meta's. Solid alternative. |
| `mistral:7b` | ~4 GB | 5–15 s/varname | A bit older, still fine. |
| `phi3.5:3.8b` | ~2.5 GB | 2–5 s/varname | Smallest sensible option; lower quality. |
| `qwen2.5:14b` | ~9 GB | 15–60 s/varname (CPU) | More capable; needs GPU for speed. |

Pull whichever you want:

```bash
ollama pull qwen2.5:7b
```

The first pull downloads several GB; subsequent runs are local-only.

Verify it works:

```bash
ollama run qwen2.5:7b "Say hi in three words."
```


## 3. Hardware reality check

| You have... | Recommendation |
|---|---|
| Plain laptop, no GPU | `qwen2.5:7b` or `phi3.5:3.8b`. CPU inference, ~10s/varname. Workable. |
| Laptop with 8 GB+ GPU | `qwen2.5:7b` on GPU. ~1–3 s/varname. |
| M-series Mac with 16 GB+ unified RAM | Same as 8 GB GPU; Ollama uses Apple Metal. |
| Desktop with 16 GB+ GPU | Try `qwen2.5:14b`. Better reasoning, still fast. |

The picker calls the LLM once per varname. For 16 varnames at 10 s
each that's ~3 minutes total. The R sweep is still the bottleneck for
the whole pipeline.


## 4. Run the pipeline with `--local`

### CLI

From the project root, after the usual setup:

```bash
python run_fcm_agent.py --varnames all --local
```

To pick a different model:

```bash
python run_fcm_agent.py --varnames all --local --local-model llama3.1:8b
```

To use a remote Ollama (e.g. on another machine in your office):

```bash
python run_fcm_agent.py --varnames all --local --local-host http://192.168.1.42:11434
```

If you hit `[FATAL] local LLM picker failed: ...`, check:
- Is the Ollama server running? (`curl http://localhost:11434/api/tags`)
- Did you `ollama pull <model>` first?
- Is the host URL correct?

### GUI

```bash
streamlit run streamlit_app.py
```

In the wizard at "Step 3 — K-picker settings", pick **"Local LLM
(Ollama, runs on this machine)"**. Two text fields appear: model name
and host URL. Both default to `qwen2.5:7b` and
`http://localhost:11434`.

### Standalone (debug)

```bash
python -m agents.local_k_picker --varnames BPH HL --out-root ./data/out_fcm
```

This calls the picker directly without running the rest of the
pipeline. Useful to verify Ollama is reachable and the model returns
sensible JSON before committing to a full run.


## 5. What the local picker actually does

For each varname it:

1. Reads `data/out_fcm/<varname>/<varname>_dfMeanMemb.csv` and
   `<varname>_cluster_sizes.csv`.
2. Formats them as two compact text tables.
3. Sends those + the C1–C5 system prompt to Ollama's `/api/chat`
   endpoint with `format=json`.
4. Parses the JSON response into a `KProposal`.

Output schema (what the model is asked to produce):

```json
{
  "k": 8,
  "confidence": "high",
  "reasoning": "best_memb=0.847 at k=6; k=7,8 in-band; k=9 drops 2.8% out; no upticks; default to best_memb's k."
}
```

The picker is defensive about malformed responses — it strips markdown
fences, finds the outer `{...}` block as a fallback, and validates that
k is within the swept range before accepting.


## 6. Quality vs the other pickers

Honest comparison on this specific task:

| Picker | Cost | Quality | Reproducibility |
|---|---|---|---|
| Numeric (default) | Free | Matches rules deterministically | Byte-identical across runs |
| Local LLM (this) | Free | ~75–90% of cloud quality; varies by model | Mostly stable, occasional drift |
| Cloud LLM (`--agent`) | $0.20–0.70/run | Best; can spot subtle patterns | Stable but not byte-identical |

Use the local picker when:
- You want LLM-generated reasoning text in human language.
- You're OK with occasional reasoning that's slightly off from the
  numeric rules.
- You want to avoid cloud calls (sensitive data, no API budget).

Use the numeric picker when:
- You want byte-reproducible results.
- You want fastest possible iteration.
- The C1–C5 rules already match your preferences.

Use the cloud agent when:
- You need vision (spotting visual cluster patterns in boxplots).
- Quality matters more than cost and you have the subscription.


## 7. Troubleshooting

### "Could not reach Ollama at http://localhost:11434/api/chat"

Ollama isn't running. Start it:
- **Linux/WSL:** `ollama serve` in a separate terminal, or check the
  systemd service: `systemctl --user status ollama`.
- **Mac:** Launch the Ollama app from `/Applications`.
- **Windows:** Look for the Ollama icon in the system tray.

### "model 'qwen2.5:7b' not found"

You haven't pulled it. `ollama pull qwen2.5:7b`.

### "Local LLM for X returned non-JSON"

The model produced text wrapped in markdown fences or extra prose. The
picker tries to recover by stripping fences and finding the outer
`{...}` block, but if that fails too:
- Try a more capable model: `qwen2.5:14b`, `llama3.1:8b`.
- Or use the numeric picker for that varname (override `--local` with
  a one-off `python -m agents.numeric_k_picker --varnames X`).

### Local picker is too slow

- Smaller model: `phi3.5:3.8b`.
- Run on GPU: install CUDA drivers (Linux/Windows) or use an M-series
  Mac. Ollama detects them automatically.
- Use the numeric picker for bulk runs; reserve `--local` for
  individual varnames you want a second opinion on.

### Want to share a single Ollama install with the team

Run Ollama on a server, expose it on the network (`OLLAMA_HOST=0.0.0.0`
env var), and have everyone pass `--local-host http://that-server:11434`.
For 5–10 people on one decent box this works well; the model stays
loaded in VRAM between requests.
