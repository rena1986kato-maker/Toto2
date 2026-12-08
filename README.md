# Toto2

## HTML Workbench

The browser Workbench is the persistent conversation interface. It uses only Python's standard library and the existing local Ollama service.

From PowerShell:

```powershell
Set-Location C:\Toto2
python src\web_main.py
```

Open `http://127.0.0.1:8765/` in a browser. The default listener accepts connections only from this PC.

To allow other devices on a trusted local network to connect:

```powershell
python src\web_main.py --host 0.0.0.0 --port 8765
```

Then open `http://<this-PC's-local-IP>:8765/` on the other device. The server has no authentication; do not expose it to the internet or an untrusted network. Configure the PC firewall to allow access only from the intended local network.

The browser Workbench stores conversations and comparison records in `experiments\toto2.sqlite3`. Its schema is migrated on startup; the v1-to-v2 migration preserves existing conversations, and other `experiment_*.sqlite3` files are not migrated or overwritten. Conversations can be selected to resume, and the page shows the latest ten turns and comparison records. The LLM receives at most the latest ten completed turns in chronological order. If its configured context budget requires older turns to be omitted, the page reports that; the saved history is retained.

SQLite data confirmation logs are written as UTF-8 JSON Lines to `logs\sqlite\sqlite_YYYY-MM-DD.log` (UTC date). They contain actual returned or changed row values, including unmasked Stimulus and Agent response text. The current and previous 29 UTC-date files are retained; older matching log files are removed at startup and when a log write first occurs on a new UTC date. Logs are local, unencrypted, sensitive files and are excluded from Git. If a log write fails, the database operation continues and the failure is reported in the server console; the corresponding data-log entry may be missing.

Choose **会話重視** for a single-call conversational response or **熟考重視** for a two-call analysis-and-answer flow. Both modes use fixed Purpose `P000` for database linkage, but its ID, name, and description are not included in conversation-mode LLM prompts. Mode-specific prompt IDs define response policy, while existing `P001`–`P005` Purpose meanings and the Tkinter experiment flow are unchanged. Purpose selection is not run in this conversation flow.

Deep Thinking asks Ollama for a concise analysis summary (about 300 Japanese characters) and caps that first call at 768 generated tokens. When Ollama provides `eval_count`, it is used to check the analysis output budget; a conservative text estimate is used only if that metadata is absent. If the generation reaches its output limit, the turn still fails explicitly rather than using a potentially incomplete summary.

Both conversation prompts instruct the Agent to use the same conversation history, answer directly, avoid inventing uncertain facts or proper names, correct acknowledged errors, and not claim external searches that were not performed. These prompt rules are not an automatic quality guarantee. Set `TOTO2_CONVERSATION_PROMPT=v1` (default) or `v2` to select the conversation prompt; any other value falls back to v1. The v2 prompt adds a short-response instruction only for short acknowledgements, thanks, and greetings matching the configured prefix list. The deep-thinking prompts are unchanged.

Use **同じ履歴で両モードを比較** to send one input to both modes using the same completed pre-send history and the same context-budget selection. Comparison inputs and per-mode outcomes are stored separately from normal conversation turns and are shown in the dedicated comparison panel; they are not added to later LLM conversation history. If one mode fails, its error and the other mode's outcome are retained independently. By default, the comparison does not fix Ollama sampling settings. Set `TOTO2_OLLAMA_TEMPERATURE` and `TOTO2_OLLAMA_SEED` to pass the same values on every conversation/deep-thinking request. A fixed seed does not guarantee identical output across different model or runtime versions.

Conversation mode can optionally evaluate its answer: tick **回答評価を有効にする** in the Workbench (off by default; the single-call behavior is unchanged when off). With evaluation on, the initial answer is evaluated by the same model; if it is judged NG, one corrected answer is generated and re-evaluated, for at most four LLM calls per turn. Evaluation is a self-check by the same model; it does not verify facts. Every evaluation-related prompt (evaluation, correction, re-evaluation) must fit the context budget. When evaluation is on, history selection also reserves room for the worst-case evaluation and correction prompts, so fewer history turns may be used than with evaluation off; if they cannot fit even without history, the answer-generation budget alone is used. The exact prompts are checked again before each step, and a step that does not fit is skipped: a skipped evaluation or correction returns the initial answer, and a correction that cannot be re-evaluated is discarded in favor of the initial answer. Skips are recorded with `evaluation_status` `evaluation_skipped_budget` or a `failure_reason` beginning with `context_budget:` followed by `evaluation`, `correction` or `re_evaluation`, which is distinct from technical failures and from `corrected_tentative` (a corrected answer that was re-evaluated as NG and is still returned). Evaluation logs are written locally under `logs/conversation_evaluation/` (excluded from Git) and include the input, the history, the answers and the raw evaluation output.

Deep Thinking can optionally search DuckDuckGo's HTML endpoint. Its first LLM call decides whether a short search query is needed; only that query is sent, never the conversation history. A domain is appended as a `site:` restriction only when the current message contains an explicit `http://` or `https://` URL. The standard-library provider submits a form POST, reads result snippets only (not source pages), returns up to five results, uses a 10-second timeout, and retries only URL/timeout failures once. HTTP 202/403/429, challenge pages, and unrecognized result markup are treated as unavailable; no access restriction is bypassed. Results are cached in process memory for five minutes. Up to three results are passed to the final-answer call as untrusted data. The final-answer context budget can trim the result count and then the text per result; if no result fits, the final prompt treats search as unavailable. History selection does not reserve space for search results. The Workbench shows the search status and transient metadata directly below the response; query, result metadata, and source URLs are not stored in the database, conversation history, or SQLite logs. The generated final response itself is persisted as usual and may include a citation or URL. Set `TOTO2_SEARCH_ENABLED=0` to disable search; the default is enabled, and the Step 1 prompt then omits search-query instructions. Conversation mode never searches.

This provider depends on DuckDuckGo's currently observed HTML structure. Its terms of use, long-term availability, and result relevance have not been independently established; a successful request is not a guarantee of search quality or answer accuracy.

The Ollama settings are read from:

- `TOTO2_OLLAMA_BASE_URL` (default `http://127.0.0.1:11434`)
- `TOTO2_OLLAMA_MODEL` (default `qwen3.5:4b`)
- `TOTO2_OLLAMA_TIMEOUT_SECONDS` (default `120`)
- `TOTO2_OLLAMA_CONTEXT_LENGTH` (default `4096`; used for the application context budget and sent as Ollama `options.num_ctx` on every HTML conversation/deep-thinking request)
- `TOTO2_OLLAMA_TEMPERATURE` (optional float; omitted from Ollama options when unset)
- `TOTO2_OLLAMA_SEED` (optional integer; omitted from Ollama options when unset)
- `TOTO2_CONVERSATION_PROMPT` (`v1` by default, or `v2`; invalid values use `v1`)

For HTML conversation/deep-thinking requests, configured temperature and seed are sent in every `/api/generate` request. Deep Thinking Step 1 also retains its `num_predict` limit. Explicitly sending `num_ctx` changes Ollama's previous default-context behavior for these two modes. The existing Tkinter single-experiment flow does not use these new conversation options and remains unchanged.

Ollama must be running and the configured model must be available before sending a message. The application does not install or start Ollama.

## Existing Tkinter Workbench

The existing interface remains available:

```powershell
Set-Location C:\Toto2
python src\main.py
```

It retains the original single-experiment flow and per-run `experiment_*.sqlite3` database behavior.
