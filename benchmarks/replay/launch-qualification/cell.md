# Frozen cell and receipt

Run `python score.py FROZEN-PLAN.json RECEIPT.json` with Python 3.10 or newer. The command returns 0 for a passing cell, 1 for a failed, open or unranked cell, and 2 for invalid data. It consumes a private plan and a receipt derived from a completed or interrupted run.

## Plan fields

| Fields | Value |
| --- | --- |
| `id`, `case`, `workflow`, `kind` | Unique cell ID, short case description, workflow label and `peer` or `baseline` |
| `host`, `cpu`, `filesystem`, `cache_state`, `concurrency`, `process_state`, `timer` | Exact host/native target, CPU and pinning, filesystem, cache and network conditions, concurrency and workers, fresh or retained processes and stores, and monotonic clock boundary |
| `deliverable`, `oracle`, `oracle_sha256`, `input_sha256` | Shared timed deliverable specification, independent grade reference and its SHA-256, and list of all exact original input SHA-256 digests |
| `zword_commit`, `zword_lock_sha256`, `zword_toolchain_and_features`, `zword_archive_sha256`, `zword_executable_sha256`, `zword_route` | Full source commit, lockfile digest, compiler and options, exact distribution archive and unpacked executable digests, and commands/adapter reference |
| `peer_name`, `peer_version`, `peer_access_evidence`, `peer_archive_sha256`, `peer_executable_sha256`, `peer_route` | Comparator name, build and edition, authorized access and support reference, release artifact and executable digests, and documented stock route |
| `verify_offline_reopen`, `offline_reopen_condition` | Boolean. If true, describe how a fresh process reopens equivalent evidence with the source and snapshot offline. This is required for cold saved and warm saved workflows. |
| `rss_comparable`, `rss_scope_reason` | Boolean. If true, both arms measure peak RSS over the same declared process scope. If false, record why no comparable scope exists. |
| `graph_comparable`, `graph_incomparability_reason` | Optional boolean, default true. Set false only when a route lacks a comparable graph completeness observation, and give the reason before timing. Such a cell is unranked even when the scoped oracle and timing checks pass. |
| `order` | Array of at least 40 strings, each `zword` or `peer`, preallocating the first arm of each pair. Counts differ by at most one. Pair repetitions use the same fixed case. |
| `no_comparable_route_evidence_sha256` | Required for a `baseline` cell. Digest of the evidence that establishes the missing comparable route. Pin the latest reproducible Zword baseline in the comparator identity fields. |
| `model_and_settings`, `permissions`, `provider_cache`, `prompt_sha256`, `zword_catalog_sha256`, `peer_catalog_sha256` | Required for agent cells. Shared model/version, settings and permission boundary, provider cache conditions, exact shared prompt/schema digest, and stock catalog digest for each arm |
| `token_cost_unit`, `token_cost_rates` | Required for agent cells. Declare the common cost unit and positive numeric rates keyed by `uncached_input`, `cached_input` and `output`. Use the same frozen basis for both arms. |

Use these workflow labels.

- `agent-cold-known-entry` and `agent-cold-clue-to-code`
- `agent-prepared-cold-worker` and `agent-prepared-warm-worker`
- `cold-transient-entry` and `cold-saved-entry`
- `whole-analysis-export`
- `warm-live-lookup` and `warm-saved-retrieval`

Bind the exact plan bytes before timing. When a route relies on additional executables, use the route reference to record their identities and retain the evidence with the receipt.

## Receipt fields

| Fields | Value |
| --- | --- |
| `plan_sha256`, `attempt_log_sha256` | Exact plan byte digest and complete attempt log digest, including stops and validation failures |
| `identities` | Independently observed `zword_commit`, `input_sha256`, `zword_lock_sha256`, `zword_archive_sha256`, `zword_executable_sha256`, `peer_archive_sha256`, `peer_executable_sha256` and `oracle_sha256`, with `prompt_sha256`, `zword_catalog_sha256` and `peer_catalog_sha256` in agent cells |
| `pairs` | Array with each recorded pair's 1-based `index`, actual `first` arm, and its `zword` and `peer` arm results. Omit an arm or use null if it did not run. Missing results leave the cell open. |

A recorded arm has a `status` and `evidence_sha256` for its raw timing, output and grade. Use `qualified`, `failed`, `partial`, `unsupported`, `denied`, `timeout`, `crash`, or `unavailable`. A nonqualified arm also needs a nonempty `detail`. Retain observed timing if available even when an arm fails. Keep platform, provider and harness faults in the attempt log and explain their effect. A timed arm failure stays in the original planned pair.

A qualified arm records all of the applicable fields below.

| Fields | Value |
| --- | --- |
| `seconds`, `output_bytes`, `deliverable` | Positive end-to-end wall seconds, emitted byte count and exact shared deliverable ID |
| `oracle_pass`, `quality` | Boolean for the independently specified required assertions and nonnegative integer counts for `semantic_correct`, `complete`, `false_positive`, `partial`, `false_behavior` and `false_bytes` |
| `offline_reopen_pass` | Independently verified boolean when the plan requires reopen. Apply the same condition to both arms. |
| `peak_rss_bytes` | Positive peak RSS in bytes if the plan declares RSS comparable |
| `tool_calls`, `denied_calls`, `tokens` | For agent cells, call counts and all denied or out-of-scope call counts, plus nonnegative integer provider receipts keyed by `uncached_input`, `cached_input` and `output` |

The oracle specifies the scope and unit for each grade. A whole export can qualify with explicitly allowed partial rows, which are still scored. The separate byte and behavior false-claim counts are required even when zero. For a plan with incomparable graph completeness, each qualified arm also records `quality.graph_state` as `complete`, `partial` or `unknown`. Its graph quality totals are null in the summary, the reported states remain visible, and the cell status is `unranked`. A peer speed win needs all arms to pass the frozen deliverable and oracle, no Zword false byte or behavior claims, and no regression in comparable quality metrics. The runner retains every raw grade and duration.

After those checks the scorer takes the median of within-pair ratios in timer seconds, with a two-sided conservative 95% binomial sign interval for the population median of independent pairs. Arm p95 uses the nearest rank. A peer cell needs a median ratio at or below 0.90, an interval strictly below 1.00, and p95, quality and applicable median resource gates. A baseline cell needs no median or p95 latency regression and the same correctness gate. Avoid overlapping load and dependent trials that would invalidate the interval. Decimal statistics are emitted as JSON strings with their computed precision.
