# exllamav3-optimus migration and maintenance plan

Draft: 2026-10-07. This document proposes implementation; no features described here have been ported or validated on Optimus yet. Proposed configuration keys, APIs, release names, and commands are design targets, not existing interfaces.

## 1. Recommendation and scope

Build Optimus as a normal upstream-derived exllamav3 fork with a small, explicit optimization layer, individually selectable implementations, and release-versioned maintainer defaults. Preserve upstream imports, model formats, conversion workflows, public interfaces, and server integration. Keep optimization implementation separate where practical, with small explicit dispatch changes in upstream files. Avoid monkey-patching, a second copy of upstream, a general plugin framework, or wholesale replacement of upstream modules.

Position the project as **an optimized exllamav3 distribution with transparent performance and quality tradeoffs, developed around selected model workloads**. Qwen3.8-27B is the first validated target; RTX 5090 is the first measurement platform. Qwen4Exp and additional architectures are future validation targets. RTX 3090 results are pending. Model coverage, hardware compatibility, and measured acceleration are three separate claims.

Port eligible optimization code and write focused product regression tests. Do not port this repository's `bench/`, SSH/sync/container orchestration, Komodo stack, experiment scripts, raw result tree, research notebook collection, or benchmark container. Keep those here. Preserve files already present in the upstream destination, including its own tests and science utilities; excluding research tooling from this migration does not mean deleting upstream files.

The first deliverable should be a working compatibility/configuration foundation, followed by independently validated feature ports. No optimization inherits release-ready status from its v1.5.4 result.

## 2. What the audit establishes

The [audit](OPTIMUS_AUDIT.md) accurately describes a substantial research delta: 75 library files, 10,516 added lines, and 263 removed lines at source `682d514`, relative to vendor commit `5682512`. The destination is clean at `151539c`, based on the v1.6.0 bump `6dd749b` plus upstream ROCm fix #458. Its configured remote is currently only `origin`, pointing to `erlidev/exllamav3-optimus`.

The important migration findings are:

- The dominant prefill improvements change arithmetic: W8A8 prefill, shared activation quantization, and row-quantized queries require quality gates. Small-M verification and direct cache attention also need numerical characterization.
- Exact fusions are exact relative to their corresponding INT8 producers, not necessarily relative to pristine upstream. A label such as “lossless Optimus” would be misleading without specifying the reference.
- Current controls mix import-time environment settings, cached per-linear decisions, and module-global mutable state. In particular, `PreQuant` and weight-group state must acquire explicit ownership before promising independently configured models.
- Some source improvements have no complete off path. Optimus must restore or preserve an alternative implementation where needed to make its controls meaningful.
- Upstream v1.6.0 changes attention layouts, prefill behavior, backend builds, and generator cleanup. Its `Generator.close()` deliberately preserves the loaded model/cache for a replacement generator. Ports must respect those lifetimes.
- The 512-token stored strict correctness case misses the >=1,024-row INT8 path and its dependent fusions. Passing that case alone cannot validate this migration.
- Historical headline gains compare with v1.5.4 and predate some current defaults. They are useful provenance, not Optimus/v1.6.0 marketing claims.

The local destination is the source of truth for this plan's v1.6.0 baseline; web search indexes still returned older release listings. Record exact commits rather than relying on a moving “latest” label.

## 3. Repository and implementation structure

Keep upstream layout and history. Add a compact first-party namespace:

```text
exllamav3/optimus/
    config.py                 # typed input, validation, precedence, immutable policy
    registry.py               # feature IDs, dependencies, lifecycle, metadata
    capabilities.py           # device/backend/module eligibility
    runtime.py                # per-model and per-execution ownership
    diagnostics.py            # effective configuration and selection reports
    profiles/                 # packaged, versioned maintainer policies
    ...                       # helpers grouped by actual optimization family
exllamav3/exllamav3_ext/optimus/
    ...                       # new standalone native kernels where practical
tests/optimus/                # focused product regression tests
doc/optimus/                  # user guides, feature pages, reports, maintenance
docker/                       # thin TabbyAPI derivative and Compose example
```

This is a boundary, not a requirement to move every modified CUDA function. Shared headers, norm bindings, and existing dispatchers can retain tightly scoped edits where relocating them would increase duplication. Do not copy entire upstream kernels merely to change one reduction; prefer a selectable specialization with shared unchanged code.

Use explicit calls at model construction/load, module dispatch, generator scheduling, and teardown. Resolve configuration and capability checks outside hot loops where possible. Pass native options as arguments or immutable per-instance launch plans; avoid C++ static environment caches for runtime feature selection. No runtime network lookup or configuration download.

Each feature record should name its owner, stable ID, implementation files and upstream touchpoints, dependencies, eligibility, numerical class and reference, configuration fields, tests, evidence, default status, and retirement criteria. A small registry should serve diagnostics and documentation consistency; do not build a dynamic plugin loader.

## 4. User control and maintainer defaults

### Configuration contract

Expose one canonical schema through a Python API and a JSON configuration file. JSON works across upstream's Python range without adding a TOML parser dependency. Provide environment adapters for server users who cannot change Python code:

- `EXL3_OPTIMUS_PROFILE=default|upstream|conservative` selects a packaged profile.
- `EXL3_OPTIMUS_CONFIG=/path/to/optimus.json` supplies explicit settings and optional model rules.
- Documented `EXL3_OPTIMUS_*` overrides cover individual features and typed parameters.
- An additive keyword such as `Model(config, optimus=...)` supplies per-model overrides while preserving existing callers. Verify derived constructors/factories propagate it before finalizing this API.
- A diagnostic entry point such as `python -m exllamav3.optimus doctor` reports installation identity, available kernels, and resolved policy without requiring a server patch. An API report attached to the loaded model adds actual dispatch/fallback statistics.

Resolve the profile selector first: explicit API selector, then environment selector, then file selector, then `default`. Overlay feature fields in increasing priority: selected profile, matching file rules/global settings, legacy environment aliases, canonical environment overrides, explicit per-model API overrides. Define file rule order explicitly: global fields first, matching rules in file order, later explicit fields winning. Unspecified fields inherit; they do not silently reset. Report the source of every non-default choice. Unknown keys, invalid enums, malformed policies, and contradictory explicit settings fail with actionable errors before load.

Ordinary feature switches use `auto`, `on`, and `off`. `auto` follows maintainer evidence and falls back when ineligible. `on` requests use on eligible operations even outside a default recommendation, but never overrides instruction-set, shape, backend, memory, or correctness constraints. Ordinary ineligible operations still fall back with a reason. A separate diagnostic strict mode can require a selected path and fail if it cannot run. `off` wins over automatic dependency enabling. Explicitly requesting an enabled child with an explicitly disabled required parent is a configuration error; an automatic child becomes inactive.

An upstream profile disables all Optimus-owned substitutions by default while preserving upstream's own optimizations and environment controls. It is a diagnostic baseline, not a claim to disable upstream acceleration. Explicit overrides can form a custom profile, but the report must then say `upstream + overrides`. Bitwise equivalence still needs testing against a separate pristine upstream installation; passing an all-off profile is not sufficient proof.

`conservative` permits only changes validated as numerically neutral against the selected upstream execution path. Disable approximate parent paths and their dependent fusions even if those fusions are exact within that parent. `default` is the maintainer's supported performance/quality policy. Ship its contents with each release, identify it by revision and content hash, and publish changes in release notes. Never silently update policy in an installed release. Allow exporting the fully resolved policy so users can pin it independently of future default changes.

### Configuration lifetime and actual runtime control

Snapshot user policy per model before allocating optimization-dependent resources; finalize device-specific plans after placement and before warmup. Keep plans immutable during execution. Two models may use different settings in one process. Draft and target models need separately identifiable policies and a generator-level compatibility check.

Support configuration changes without rebuilding the package. The first release must reliably support new settings on model reload in the same process. Environment changes after resolution do not mutate an existing model. Explicitly document this rather than implying every environment switch is hot-swappable.

Plan an explicit reconfiguration API for a quiescent loaded model: drain requests, synchronize affected work, invalidate graphs/quantization plans/group buffers, re-resolve, warm, and resume. Classify settings as reload-required or quiescent-reconfigurable. Reject mutation during active requests. Initially mark settings reload-required unless lifecycle tests prove safe reuse; arbitrary per-token/per-request switching is outside the first release. Preserve token/cache-state semantics when deciding whether a cache can be reused after a numerical policy change; default to a fresh cache if not proven safe.

Move learned `PreQuant` plans and cached decisions to model/module state. Put transient weight groups, fusion operands, and execution buffers in an explicit execution context with stream-safe lifetimes. Do not use a global “current model” or assume thread-local state alone solves asynchronous CUDA ownership. Support interleaved independently owned generators/models; shared-model concurrent execution follows upstream's concurrency contract and must not introduce races.

### Model targeting

Separate **hard eligibility** from **recommendation policy**. Kernels select by backend, compute capability, resource limits, dimensions, cache format, supported operations, and module capabilities. Policies may target validated architecture/configuration signatures and user-specified model identities. Do not select kernels by a model directory substring or infer Qwen4Exp eligibility from its name.

Qwen3.8-27B gets the first documented default recommendation. Unknown models retain upstream behavior for unvalidated numerical changes; broadly validated exact features may be automatic when their structural conditions hold. User overrides and fp16 module exclusions remain available. Record unmatched exclusions and provide a strict validation option for typo detection.

## 5. Feature migration inventory

These are proposed stable controls. `auto/on/off` is implied for selectable feature switches. Internal implementation revisions should not all become permanent public knobs; each shipped revision that remains selectable needs a documented backend/variant selector.

| Feature/control | What to migrate and how to validate | Initial policy |
| --- | --- | --- |
| `gemv_reduction` | Eight-warp split-K reduction; retain upstream reduction selection. Exact comparison on M=1/2 and tails. | Auto only on validated hardware/shapes. |
| `gemv_pdl`, `gemm_pdl` | PDL plus prefetch and every required producer/consumer trigger. Test each on/off combination and graph execution. | Property-gated; no forced unsupported launch. |
| `verify_small_m` | Square INT8 GEMV for verification; typed supported row range rather than unsafe force. Measure logits and MTP acceptance. | Validated model/device policy; approximate. |
| `hgemm_tma` | FP16 TMA prefill, preserving upstream fallback and accumulation reference. | Validated CUDA devices only. |
| `fp16_swiglu_epilogue`, `gated_norm` | Active FP16 epilogue and gated RMSNorm improvements; do not revive reverted residual epilogue. | Independent eligibility; gated norm is not inherently 5090-only. |
| `recurrent_replay` | Accepted-prefix replay for supported GDN/KDA/Mamba2 state layouts. Verify all acceptance lengths and rollback. | Broader candidate; enable only after backend/architecture validation. |
| `spec_device_draft`, `spec_batch_accept`, `embed_device_ids` | Device draft IDs, mapped embedding lookup, greedy acceptance. Preserve sampling restrictions and streamed/quantized embedding fallbacks. | Independently controllable with explicit dependencies. |
| `forward_graph` | Outer graph, inline BC capture, bounded cache and stable outputs. Integrate current close/unload behavior. | CUDA and supported module/request combinations only initially. |
| `prefill_int8` | W8A8 route, reconstruct-v2, fragment scales, scale promotion, shape thresholds, fp16 exclusions. | Approximate; enabled only by validated policy. |
| `int8_grouped`, `int8_shared_quant` | Grouped sibling launches and shared basis/remap. Exact grouping separated from approximate shared quantization. | Depend on INT8; shared quantization has its own quality gate. |
| `fuse_swiglu_q8`, `fuse_norm_q8`, `fuse_gnorm_q8`, `fuse_residual` | Four exact-relative-to-INT8 fusions and a family master switch. Misses use standalone producers. | Follow validated dependencies, dimensions, LoRA and policy support. |
| `prefill_group_size`, `prefill_group_busy_size`, `prefill_weight_budget_mb` | Layer-major chunk grouping, default candidate 4/1 with bounded temporary weight reuse. A group of 1 is off. | Validate latency/fairness and memory, not just throughput. |
| `qattn_decode`, `qattn_prefill` | Direct 8-bit-cache attention against v1.6.0 Triton; preserve unsupported attention fallback. | Re-measure before choosing defaults. |
| `qattn_prefill_backend`, `qattn_query_mode` | Named backend selection for retained variants; `exact` or `int8_row` queries. Row mode requires the supporting v3 implementation. | Exact query first; approximate row default only after new quality gate. |

For INT8 micro-refinements, the user-facing off path can be the parent INT8 feature's upstream FP16 route. Do not retain slower reconstruction/layout versions solely to reproduce old experiments. If an internal revision has a meaningful independent quality or portability tradeoff, expose it explicitly; otherwise document it as part of its parent implementation. This avoids claiming a nonexistent individual switch while preserving control over every product optimization family.

Migrate legacy switches through a single compatibility adapter and publish a complete mapping. Include PDL, small-M, replay/spec/embedding/graph, TMA/FP16 epilogue/gated norm, INT8 policy/exclusions, grouping/shared quantization, fusion master/children, prefill grouping/budget, qattn decode/prefill/v2/v3/query settings. Preserve the unusual `EXL3_PREFILL_GROUP=1` off meaning. Treat `EXL3_RECON_INT8_V` and `EXL3_IGEMM_FO` as migration-time experimental selectors with explicit retirement notices if dropped. Do not invent support for the comment-only `EXL3_PREFILL_INT8_GEMM`. Leave upstream-owned `EXL3_QC_STAGING` and other upstream settings under upstream ownership.

Retain v1/v2 qattn only where they serve measured shapes or an intentional supported fallback. Remove redundant implementations after coverage/performance review instead of preserving three generations indefinitely. Rejected FP8 activation work, resident weight caching, larger chunk experiments, DFlash2 tuning, truncated vocabulary work, and rejected model-layer policies do not become active Optimus features.

## 6. Port sequence and completion gates

| Phase | Deliverable | Exit gate |
| --- | --- | --- |
| 0 — Baselines | Record source/destination commits, upstream tracking reference, touchpoint inventory and pristine v1.6.0 installation. Adapt the external research harness to run against separate installations. | Reproducible upstream measurements, numerical fixtures and representative API smoke checks; no Optimus claims yet. |
| 1 — Foundation | Registry, schema, profiles, ownership, diagnostics, backend build guards, all-off contract. | No-op Optimus matches pristine upstream; two differently configured model instances isolate state; install identity is unambiguous. |
| 2 — Decode/FP16 | Reduction, PDL, small-M, TMA FP16 and retained norm/epilogue features, in separate logical changes. | Each feature-off path works; exact/approximate gates match the feature; measured gains exceed noise or feature remains experimental. |
| 3 — Generation | Replay, then draft/embedding/acceptance overhead, then outer graph. | Acceptance, cancellation, rewind, failures, generator replacement and model teardown tests; independent and combined benchmarks. |
| 4 — INT8 foundation | W8A8, reconstruction/scales, exclusions, per-model state. | >=1,024-row coverage, tails/thresholds, numerical quality against v1.6.0, reliable upstream fallback. |
| 5 — INT8 composition | Grouped/shared projections, four fusions, then layer-major scheduling. | Each-off/all-off exact tests relative to INT8, interaction tests, peak-memory and mixed-request latency gates. |
| 6 — Attention | Direct-cache decode/prefill, retain useful variants, evaluate row queries last. | Paired comparison with v1.6.0 attention, exact-reference distinctions, long-context quality and acceptance studies. |
| 7 — Product release | Versioned defaults, wheels, TabbyAPI image/installation route, docs and complete release evidence. | Fresh-environment installation, API serving, rollback, package provenance, regression suite and release checklist pass. |

Package/install prototypes belong in phase 1 so dependency problems are found early; production artifacts and final defaults follow phase 6. Every phase may retire a feature if upstream makes it redundant. Do not delay all value until every candidate has migrated: a preview may expose a smaller validated subset with accurate coverage labels.

For each logical port: inspect the current upstream implementation, record hypothesis and reference, adapt narrowly, test, benchmark externally, then commit. Keep preparation/refactoring separate from behavior changes. Preserve original attribution and source commit references in commit bodies. No bulk cherry-pick of the research history. Optimus commit messages should avoid historical percentage claims; use a measured percentage only when backed by the new baseline.

## 7. Correctness, quality, performance and portability

Maintain three distinct comparisons: pristine v1.6.0 versus Optimus upstream profile; feature-on versus its defined feature-off reference; and the proposed full default profile versus pristine v1.6.0. The last catches interactions and accumulated numerical drift. Never regenerate an upstream golden reference merely to make an approximate path pass.

Product tests should include:

- Schema/precedence/dependency tests, legacy mapping, profile snapshots, diagnostics, and no-GPU metadata inspection where feasible.
- Synthetic small-tensor kernel tests for exact features, shapes/tails/alignment, reductions, cache attention constraints, and boundary row counts 1,023/1,024/1,025 plus actual 2,048-token chunks.
- Focused model integration cases exercising long prefill, decode, MTP, non-greedy sampling fallbacks, multiple jobs, cancellation, prefix-cache reuse/eviction, recurrent acceptance lengths from zero through full acceptance, LoRA changes, and load/unload/reload.
- Graph warmup/capture/eviction, repeated `Generator.close()`, replacement generator on the same loaded model/cache, error cleanup, memory ownership, and configuration-plan invalidation.
- Two models with opposing settings in one process, interleaved work on different streams where supported, and checks for stale prequant bases or quantized operands.
- Unsupported cases: cache formats, head dimensions, windows/sinks/softcaps, TP/layer maps, offload, multimodal and unfamiliar modules. Preserve upstream paths unless each optimization explicitly supports the combination.

Keep heavyweight quality studies and benchmark execution in the research repository. Evaluate KL, top-1, PPL, prompt-level MTP acceptance and end-to-end output behavior on long chunks; evaluate retrieval at long contexts when attention numerics change. Freeze datasets, seeds, metrics, and per-feature acceptance criteria before comparing candidates. Historic KL around 3e-3 is context, not a universal quality threshold. Define practical tolerances based on repeated reference runs and the target workload; the maintainer approves default numerical tradeoffs in recorded release decisions.

Measure alternating A/B order over repeats after warmup; report medians, spread, paired deltas, clocks, temperature, power, memory, and cold-start costs separately. Include prefill 2k/8k/32k/128k where memory permits, plain decode at several context lengths, small-M verification, MTP end-to-end, TTFT and inter-token latency during mixed requests. Lower latency and lower memory can justify a feature even when throughput is neutral; document the actual benefit. Do not add component percentages together.

Keep heavyweight runners, fixtures and raw research results external. Optimus carries focused tests and concise benchmark report data. Reports specify the external harness revision and invocation, package SHAs, artifact hashes, model/quantization identity, profile hash, cache/MTP settings, backend versions, hardware and measurement method. If this research repository remains private, publish a standalone reproducibility artifact or public external harness snapshot; a private URL alone is not reproducible documentation. Do not include weights or giant traces in Optimus.

Hardware coverage has separate statuses: builds, functional fallback verified, accelerated path verified, and measured/recommended. Start with measured RTX 5090 CUDA configurations. Add RTX 3090 fallback tests before enabling any Ampere-specific recommendation, then its performance results when available. Preserve upstream Windows/ROCm support through build guards and appropriate compile/import tests; label untested runtime combinations honestly. Build success is not numerical validation.

CUDA-only PTX/TMA/PDL units must be excluded from HIP builds using v1.6.0's shared source-selection mechanism, with guarded bindings and availability flags. Runtime predicates also check compiled availability. Preserve upstream ROCm graph defaults. Test both prebuilt and JIT source selection, and compile architecture guards for non-sm_120 CUDA targets. Include a fork/build fingerprint in extension cache identity so an Optimus process cannot accidentally reuse a different extension binary. Keep pure configuration selection out of the build key when it does not change compiled code.

## 8. Distribution and TabbyAPI compatibility

### Python and release identity

Keep the distribution name `exllamav3` and `import exllamav3`; only one implementation of that distribution should be installed in an environment. A separately named distribution writing the same import paths creates uninstall and resolver ambiguity. Publish fork wheels via Optimus releases or a dedicated index, without assuming control of upstream's PyPI project.

Use an explicit fork version convention compatible with PEP 440, for example `1.6.0+optimus.1.cu128.torch2.9.0`, validated in the existing wheel machinery. Publish upstream base, Optimus revision, source SHA and profile revision separately in diagnostics/release metadata. Do not imply that a local-version suffix overrides TabbyAPI's direct wheel URLs. Preserve upstream extras, conversion commands, source/JIT and editable development workflows.

Ship tested recipes for prebuilt wheel replacement (recommended), source installation with pip/uv, editable development, and reverting to a known upstream wheel. Avoid reinstalling Torch incidentally: replace the inference wheel without dependencies only after verifying the selected environment has compatible dependencies. Test installation metadata, imported Python path, loaded native extension provenance, and representative model inference from outside the source checkout.

### Persistent TabbyAPI dependency selection

The inspected [TabbyAPI pyproject](https://github.com/theroyallab/tabbyAPI/blob/main/pyproject.toml) pins backend-specific upstream wheel URLs; its CUDA 12 selection currently uses Torch 2.9.0 and exllamav3 1.5.4. Thus 1.6.0 server compatibility needs testing rather than assumption. Re-resolving its unchanged extras can replace Optimus.

Provide a versioned integration recipe that substitutes the Optimus artifact in the selected TabbyAPI dependency source and updates the relevant lock/resolution state. Test the exact pip and uv workflows separately. For pip direct-URL dependencies, ordinary version constraints alone are not a reliable replacement mechanism. Keep any required dependency metadata overlay minimal and tied to a TabbyAPI commit; no server inference changes should be necessary. Where upstream supports a backend-source override, use it. Otherwise ship an explicit reproducible overlay/patch recipe and a verifier, not an unexplained “install again after every update” instruction.

Test fresh install, server start, model load/unload, completion/streaming, MTP, dependency update/re-sync, and rollback. The update test must prove the imported distribution remains Optimus or fails clearly before serving. Surface fork identity/profile in normal library startup diagnostics, without changing the OpenAI-compatible API contract.

### Docker

Prefer a thin derivative of a **pinned TabbyAPI image digest**, replacing its inference distribution with a matching prebuilt Optimus wheel. Pin the accompanying TabbyAPI commit and dependency manifest. This maximizes compatibility and avoids maintaining another server image implementation. The inspected [Dockerfile](https://github.com/theroyallab/tabbyAPI/blob/main/docker/Dockerfile) uses CUDA 12.8.1 runtime/Ubuntu 24.04, Python 3.12 in `/opt/venv`, `/app`, port 5000, `ENTRYPOINT ["python3"]`, and the server command `main.py --host 0.0.0.0`. Match the pinned release's actual values rather than hardcoding today's defaults forever.

Retain the entrypoint, command, server files, user behavior and dependencies. Verify the replacement wheel's Python/Torch/CUDA ABI before installation and its identity after installation. Use an external matching builder if a wheel is unavailable; do not add a CUDA development toolkit to the production runtime just to compile Optimus at startup. A source-built reproduction of the pinned upstream Dockerfile is the fallback if no suitable published image exists.

Provide a Compose example where migration normally changes only `image:`; optional profile variables and a read-only Optimus config mount add customization. Preserve existing model, config and API-token mounts. Match upstream's shared-memory, ulimit and healthcheck guidance from its [Compose example](https://github.com/theroyallab/tabbyAPI/blob/main/docker/docker-compose.yml). Preserve any user-provided overrides. Model files require no conversion and server clients require no changes.

Publish immutable tags identifying Optimus and TabbyAPI versions/backend, plus a documented convenience channel. Publish digests, wheel checksums, source provenance and a compatibility table. Test clean start, mounted config/models, streaming, healthcheck, shutdown/restart, and switching back to the original pinned TabbyAPI image. Keep credentials and model data entirely external. Smoke tests use isolated test deployments, never the existing production TabbyAPI stack.

## 9. Documentation as part of the product

Keep a concise root README with project purpose, upstream relationship, currently validated models/hardware, installation choices, configuration quickstart, rollback and links. Preserve attribution and access to upstream usage documentation without rewriting upstream's full manual on every release.

Under `doc/optimus/`, deliver:

1. **Getting started:** wheel, pip/uv source, existing TabbyAPI, Docker/Compose, and first successful model run. Every command is tested for its stated release tuple.
2. **Configuration:** profiles, precedence, all controls and defaults, dependencies, model rules, fp16 exclusions, reload/reconfiguration semantics, and effective-policy inspection.
3. **Optimization catalog:** one page per family explaining the bottleneck, mechanism, eligible workloads, numerical reference/tradeoffs, latency/VRAM impact, fallback, controls, evidence and lifecycle status. Link related features and avoid kernel jargon in introductory explanations.
4. **Compatibility:** model/architecture, backend/GPU, cache formats, LoRA, MTP, TP/offload, OS and package ABI tables; distinguish unsupported, untested, fallback-only and accelerated.
5. **Benchmarks:** current v1.6.0 comparisons by release/profile/model/GPU, complete methodology and external reproducibility links. Historical v1.5.4 results live in a clearly marked provenance page. No 3090/Qwen4Exp performance claims before measurement.
6. **Troubleshooting:** wrong wheel imported, dependency update reverted the fork, unavailable compiled kernel, ineligible path, slow first load/JIT/capture, memory budget, quality tradeoffs, and upstream-profile diagnosis.
7. **Maintainer/contributor guide:** adding a feature, tests, policy promotion, updating upstream, releasing wheels/images, and retirement/deprecation.
8. **Release notes:** upstream base changes, feature additions/removals, defaults and quality-policy changes, compatibility breaks and migration instructions.

Generate/reference control tables from the registry where useful, while writing the explanations by hand. CI should detect undocumented controls, broken internal links, missing packaged profile files and stale examples. Benchmark charts must show absolute throughput/latency and memory as well as relative gains, with numerical-quality results alongside approximate optimizations.

## 10. Upstream integration and feature retirement

Add an `upstream` remote and track its release/tag ancestry. Keep published `main` history stable. Integrate each new upstream version on an integration branch through a merge, resolve against current implementations, validate, and merge to main. Unpublished feature branches can be rebased. Do not repeatedly rewrite released history or maintain a second manually synchronized vendor tree. Keep Optimus-specific files distinct and upstream touchpoints small so the diff from the tracked base stays reviewable.

For every update:

1. Record the proposed upstream SHA and inspect changes touching registered optimization boundaries, lifecycle and builds.
2. Run pristine new-upstream and Optimus upstream-profile checks before enabling fork features.
3. Classify each feature as unaffected, needs adaptation, superseded, or temporarily disabled. Re-run its relevant exact/quality/performance gates.
4. Benchmark new upstream versus candidate defaults with the external harness. Reconsider old recommendations, especially attention kernels and launch/graph work.
5. Update compatibility/policy/report metadata, test the pinned TabbyAPI integration and package artifacts, then release.

Feature lifecycle: experimental → supported opt-in → eligible for maintainer default → deprecated → removed. A feature can skip default promotion. Retirement reasons include upstream equivalence or better performance, regressions, unmeasurable benefit, excessive maintenance cost, and obsolete hardware/workload coverage. Record a replacement and evidence.

When upstream subsumes an optimization, document that the upstream implementation now owns the behavior: an Optimus `off` setting cannot promise to disable functionality already inherent in upstream. Deprecate the redundant selector with a clear diagnostic. Keep ordinary deprecated aliases for at least two Optimus releases, then fail unknown removed keys with a migration message instead of silently ignoring them. Unsafe/broken paths may be disabled immediately with release notes. Delete retired kernels, bindings, dispatches, tests unique to the old implementation, and stale policy rules together; retain historical benchmark reports.

## 11. Release definition of done

The first supported release is complete when:

- Installation replaces upstream without application import changes or model conversion; normal upstream usage and the pinned TabbyAPI version pass smoke tests.
- Every included optimization has explicit configuration, eligibility/fallback reasons, defined ownership and numerical reference, focused regression coverage and a documented removal boundary.
- The upstream profile is validated against pristine v1.6.0; default profile quality and performance are measured on the initial target workload; untested platforms are accurately labeled.
- Approximate defaults have explicit maintainer acceptance, reproducible evidence, and a documented way to disable them.
- Builds preserve other upstream backends, with unavailable optimized paths cleanly excluded; runtime claims match actual test coverage.
- Repeated model/generator lifecycle operations and opposing per-model policies do not leak state or memory.
- Wheels, a TabbyAPI-compatible image, persistent dependency selection, diagnostics, configuration guide, feature catalog, benchmark report and rollback instructions are published together.
- The destination contains none of the source repository's research harness or operational tooling, and its delta from upstream remains inspectable by feature.

The recommended first implementation task is phases 0–1: establish the v1.6.0 external baseline, configuration contract and no-op integration. That foundation makes later performance work selectable, reviewable and removable instead of accumulating another research patch stack.
