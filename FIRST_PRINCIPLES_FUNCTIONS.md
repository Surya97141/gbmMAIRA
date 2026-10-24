# MAIRA First-Principles Function Interrogation Document

This document asks and answers first-principles questions for **every top-level function** in the repository code so nothing is hand-waved.

- Total modules covered: **16**
- Total functions covered: **115**

## How to read this document

For each function, we answer the same irreducible questions:
1. What irreducible job does this function perform?
2. What must be true before we call it?
3. What does it consume and emit?
4. What side effects does it create?
5. What are the likely failure surfaces?
6. Which downstream calls prove its role in the pipeline?

## Module: `maira/__init__.py`

### `scan(path)`
- **Location:** lines 39-68
- **Q1 — Irreducible job:** Scan an ML project folder.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: abspath, scan_project, parse_all, detect_schema, build_dependency_graph, print_dependency_graph, get_ready_gaps.

### `advise(scan_result, provider=None, api_key=None, model=None, ollama_host=None)`
- **Location:** lines 71-100
- **Q1 — Irreducible job:** Get AI-powered research recommendations for a scanned project.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_config, architect_dataset, save_decisions, get_advice, save_advice, get.

### `generate(scan_result, gaps=None, approve=True, provider=None, api_key=None, model=None, ollama_host=None)`
- **Location:** lines 103-139
- **Q1 — Irreducible job:** Generate experiment scripts for detected gaps.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_config, run_hitl_pipeline, get, join, write_approved.

### `configure(provider, api_key=None, model=None, ollama_host=None)`
- **Location:** lines 142-160
- **Q1 — Irreducible job:** Set the LLM provider programmatically.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: save_config, print.

### `status()`
- **Location:** lines 163-173
- **Q1 — Irreducible job:** Print current provider config and memory summary.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_config, print, print_memory_report, get.

### `run(path, provider=None, api_key=None, model=None, approve=True)`
- **Location:** lines 176-232
- **Q1 — Irreducible job:** Run the full MAIRA pipeline on an ML project.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, get_or_setup_config, get, abspath, scan_project, parse_all, detect_schema, measure_outcomes.

## Module: `maira/advisor/llm_advisor.py`

### `_build_prompt(schema, decisions, parsed)`
- **Location:** lines 23-67
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: join, append.

### `_call_groq(prompt, api_key, model='llama3-8b-8192')`
- **Location:** lines 70-79
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls Groq API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Groq, create.

### `_call_ollama(prompt, model='llama3.2', host='http://localhost:11434')`
- **Location:** lines 82-93
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls HTTP APIs.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: post, json, RuntimeError.

### `_call_gemini(prompt, api_key)`
- **Location:** lines 96-103
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls Gemini API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Client, generate_content.

### `_call_anthropic(prompt, api_key)`
- **Location:** lines 106-114
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls Anthropic API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Anthropic, create.

### `get_advice(schema, decisions, parsed, api_key=None, provider='groq', model='llama3-8b-8192', ollama_host='http://localhost:11434')`
- **Location:** lines 117-143
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: _build_prompt, print, ResearchAdvice, _call_groq, _call_ollama, _call_gemini, _call_anthropic, ValueError.

### `print_advice(advice)`
- **Location:** lines 146-151
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print.

### `save_advice(advice, root)`
- **Location:** lines 154-163
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files; prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, Path, open, dump.

## Module: `maira/auto_detect.py`

### `_match_file_to_gap(filepath, gaps)`
- **Location:** lines 47-69
- **Q1 — Irreducible job:** Match a result file path to a gap by keyword matching.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: lower, split, sum, items, Path, replace, any, len.

### `_read_reward_from_csv(filepath)`
- **Location:** lines 76-101
- **Q1 — Irreducible job:** Read mean reward from a CSV result file.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads CSV data.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: read_csv, float.

### `_read_reward_from_npz(filepath)`
- **Location:** lines 104-114
- **Q1 — Irreducible job:** Read mean reward from an NPZ result file.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load, float, mean.

### `_get_baseline_reward(project_root)`
- **Location:** lines 117-126
- **Q1 — Irreducible job:** Get baseline reward from ppo_logs.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: exists, load, float, Path, mean.

### `_load_generated_registry(project_root)`
- **Location:** lines 133-153
- **Q1 — Irreducible job:** Build a registry of generated scripts and when they were written.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: glob, exists, stat, lower, Path, str.

### `auto_detect_completed_runs(project_root, gaps)`
- **Location:** lines 160-265
- **Q1 — Irreducible job:** Scan project for result files that appeared after
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, _load_generated_registry, _get_baseline_reward, min, set, glob, exists, str.

### `update_memory_with_detections(detected, project_root)`
- **Location:** lines 272-324
- **Q1 — Irreducible job:** Write detected results into MAIRA memory.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: get, Path, exists, open, load, dump.

### `print_auto_detect(detected, updated)`
- **Location:** lines 331-366
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, get, len.

### `save_detection_log(detected, project_root)`
- **Location:** lines 373-392
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: mkdir, open, dump, Path.

## Module: `maira/cli.py`

### `print_about()`
- **Location:** lines 38-78
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print.

### `print_status()`
- **Location:** lines 81-97
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_config, print, print_memory_report, get.

### `main(scan, about, status, reset)`
- **Location:** lines 105-276
- **Q1 — Irreducible job:** MAIRA — ML Agentic Intelligence for Research Automation
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; deletes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: command, option, print, abspath, get_or_setup_config, get, scan_project, print_scan.

## Module: `maira/curve_diagnosis.py`

### `diagnose_curve(project_root)`
- **Location:** lines 41-250
- **Q1 — Irreducible job:** Load evaluations.npz and diagnose the reward curve shape.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: mean, len, float, int, arange, polyfit, CurveDiagnosis, exists.

### `_ascii_curve(mean_rewards, width=40, height=6)`
- **Location:** lines 257-281
- **Q1 — Irreducible job:** Draw a tiny ASCII reward curve.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: min, max, astype, range, append, linspace, len.

### `print_curve_diagnosis(diagnosis)`
- **Location:** lines 288-343
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, Path, load, mean, _ascii_curve, str, get.

### `save_curve_diagnosis(diagnosis, project_root)`
- **Location:** lines 350-370
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: mkdir, open, dump, Path.

## Module: `maira/dataset/dataset_architect.py`

### `_split_episodic(data, path)`
- **Location:** lines 35-78
- **Q1 — Irreducible job:** Split episode-based JSON data.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: len, append, int, DatasetDecision, sorted.

### `_split_timeseries(arrays, path)`
- **Location:** lines 81-107
- **Q1 — Irreducible job:** Split timeseries NPZ data (evaluations over training steps).
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: get, len, append, int, DatasetDecision, array.

### `architect_dataset(result_files, root)`
- **Location:** lines 110-138
- **Q1 — Irreducible job:** Process all result files and return split decisions.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads/writes files; loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: lower, Path, open, load, isinstance, _split_episodic, append, _split_timeseries.

### `print_decisions(decisions)`
- **Location:** lines 141-156
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print.

### `save_decisions(decisions, root)`
- **Location:** lines 159-177
- **Q1 — Irreducible job:** Save split metadata to JSON.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files; prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, append, Path, open, dump.

## Module: `maira/dependency_graph.py`

### `_check_baseline_exists(project_root)`
- **Location:** lines 115-124
- **Q1 — Irreducible job:** Does a baseline model or result file exist?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, any, exists.

### `_check_seed_fixed(project_root)`
- **Location:** lines 127-137
- **Q1 — Irreducible job:** Look for seed= in Python files.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, rglob, read_text.

### `_check_eval_protocol_consistent(project_root)`
- **Location:** lines 140-152
- **Q1 — Irreducible job:** Check if n_eval_episodes appears consistently.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, rglob, len, read_text, append.

### `_check_sufficient_training_steps(project_root)`
- **Location:** lines 155-166
- **Q1 — Irreducible job:** Check if reward curve has enough steps to be meaningful.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load, exists, Path, len, int.

### `_check_multiple_baselines_exist(project_root)`
- **Location:** lines 169-174
- **Q1 — Irreducible job:** Do multiple trained models exist?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, exists, list, glob, rglob, len.

### `_check_intermediate_exists(project_root, gap)`
- **Location:** lines 177-187
- **Q1 — Irreducible job:** For upper bound tests — check intermediate values were tested.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, any, exists.

### `build_dependency_graph(gaps, project_root)`
- **Location:** lines 203-241
- **Q1 — Irreducible job:** For each gap, check preconditions against the actual project.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ExperimentNode, lower, append, any, extend, _check_intermediate_exists.

### `print_dependency_graph(nodes)`
- **Location:** lines 248-267
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, len.

### `get_ready_gaps(nodes)`
- **Location:** lines 270-272
- **Q1 — Irreducible job:** Return only gaps that are ready to run.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: none.

### `get_blocked_gaps(nodes)`
- **Location:** lines 275-277
- **Q1 — Irreducible job:** Return gaps that are blocked with their reasons.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: none.

### `save_dependency_graph(nodes, project_root)`
- **Location:** lines 284-296
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: mkdir, append, open, dump, Path.

## Module: `maira/hyperparam_map.py`

### `_extract_hparams_from_name(folder_name)`
- **Location:** lines 59-70
- **Q1 — Irreducible job:** Extract hyperparameter values from folder name patterns.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: lower, items, search, group.

### `_read_reward_from_path(variant_path, project_root)`
- **Location:** lines 73-101
- **Q1 — Irreducible job:** Try to find reward data for this variant.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files; reads CSV data.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, rglob, load, read_csv, float, mean.

### `_get_baseline_reward(project_root)`
- **Location:** lines 104-113
- **Q1 — Irreducible job:** Get the baseline reward from ppo_logs.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: exists, load, float, Path, mean.

### `build_hyperparam_map(project_root, experiment_dirs)`
- **Location:** lines 120-242
- **Q1 — Irreducible job:** Scan all archived experiment variants.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, _get_baseline_reward, items, sort, exists, rglob, sorted, list.

### `print_hyperparam_map(results)`
- **Location:** lines 249-281
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, _sensitivity_bar, len, upper, join, str.

### `_sensitivity_bar(sensitivity)`
- **Location:** lines 284-291
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: get.

### `save_hyperparam_map(results, project_root)`
- **Location:** lines 298-315
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files; prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: mkdir, print, append, open, dump, Path, str.

## Module: `maira/memory.py`

### `_empty_memory()`
- **Location:** lines 22-30
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: none.

### `load_memory()`
- **Location:** lines 33-37
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: exists, _empty_memory, open, load.

### `save_memory(memory)`
- **Location:** lines 40-43
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: isoformat, open, dump, now.

### `record_suggestions(gaps, approved, project_root)`
- **Location:** lines 50-74
- **Q1 — Irreducible job:** Called after approval gate — record what was approved.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_memory, save_memory, isoformat, append, now.

### `_find_result_file(gap, project_root)`
- **Location:** lines 81-100
- **Q1 — Irreducible job:** Look for a CSV result file that matches this gap.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: split, glob, exists, lower, sum, Path, replace, len.

### `_read_mean_reward(csv_path)`
- **Location:** lines 103-120
- **Q1 — Irreducible job:** Read final mean reward from a CSV result file.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads CSV data.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: read_csv, select_dtypes, float.

### `_get_baseline_reward(project_root)`
- **Location:** lines 123-134
- **Q1 — Irreducible job:** Get baseline mean reward from ppo_logs/evaluations.npz
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load, float, exists, mean, Path.

### `measure_outcomes(project_root)`
- **Location:** lines 137-184
- **Q1 — Irreducible job:** Scan for new result files and measure if suggestions worked.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_memory, _get_baseline_reward, save_memory, _find_result_file, _read_mean_reward, isoformat, append, round.

### `record_run(project_root, gaps_found, gaps_approved, provider)`
- **Location:** lines 191-202
- **Q1 — Irreducible job:** Record each MAIRA scan run.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_memory, append, save_memory, isoformat, now.

### `rank_gaps_by_history(gaps)`
- **Location:** lines 209-226
- **Q1 — Irreducible job:** Re-rank gaps using memory:
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_memory, sorted, get.

### `print_memory_report()`
- **Location:** lines 233-273
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_memory, print, get, len, upper.

## Module: `maira/reporter/report_generator.py`

### `load_json(path)`
- **Location:** lines 13-18
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: open, load.

### `generate_report(root)`
- **Location:** lines 21-105
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, strftime, load_json, get, append, join, now.

### `save_report(root)`
- **Location:** lines 108-114
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes files; reads/writes files; prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: generate_report, print, str, Path, open, write.

### `print_report(root)`
- **Location:** lines 117-121
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, generate_report.

## Module: `maira/reproducibility.py`

### `_check_seed_fixed(root)`
- **Location:** lines 43-64
- **Q1 — Irreducible job:** Are random seeds fixed in the code?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: rglob, ReproCheck, read_text, search, append, join.

### `_check_eval_episodes(root)`
- **Location:** lines 67-103
- **Q1 — Irreducible job:** Are enough eval episodes used?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: rglob, ReproCheck, exists, read_text, search, load, int, group.

### `_check_multiple_seeds(root)`
- **Location:** lines 106-128
- **Q1 — Irreducible job:** Evidence of multiple seed runs?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: rglob, ReproCheck, is_dir, len, lower, append, join.

### `_check_baseline_comparison(root)`
- **Location:** lines 131-145
- **Q1 — Irreducible job:** Is there a baseline to compare against?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ReproCheck, exists, any, rglob.

### `_check_eval_deterministic(root)`
- **Location:** lines 148-169
- **Q1 — Irreducible job:** Is deterministic=True used in evaluation?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: rglob, ReproCheck, read_text.

### `_check_requirements_file(root)`
- **Location:** lines 172-188
- **Q1 — Irreducible job:** Is there a requirements.txt or environment file?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ReproCheck, exists.

### `_check_model_checkpoints(root)`
- **Location:** lines 191-206
- **Q1 — Irreducible job:** Are model checkpoints saved?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ReproCheck, list, len, rglob.

### `_check_config_documented(root)`
- **Location:** lines 209-225
- **Q1 — Irreducible job:** Are hyperparameters documented somewhere?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ReproCheck, list, len, rglob.

### `_check_eval_log_exists(root)`
- **Location:** lines 228-242
- **Q1 — Irreducible job:** Is there evaluation log data?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ReproCheck, exists, len, list, rglob.

### `_check_readme_exists(root)`
- **Location:** lines 245-260
- **Q1 — Irreducible job:** Is there a README?
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ReproCheck, exists.

### `compute_reproducibility_score(project_root)`
- **Location:** lines 267-315
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Path, sum, sort, ReproScore, _check_seed_fixed, _check_eval_episodes, _check_multiple_seeds, _check_baseline_comparison.

### `print_reproducibility_score(score)`
- **Location:** lines 322-346
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, int, enumerate.

### `save_reproducibility_score(score, project_root)`
- **Location:** lines 353-375
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: mkdir, open, dump, Path.

## Module: `maira/runner/code_writer.py`

### `_build_preview_prompt(gap, project_type)`
- **Location:** lines 14-26
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: none.

### `_build_code_prompt(gap, project_type)`
- **Location:** lines 29-51
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: none.

### `_call_groq(prompt, api_key, model='llama3-8b-8192')`
- **Location:** lines 54-63
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls Groq API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Groq, create.

### `_call_ollama(prompt, model='llama3.2', host='http://localhost:11434')`
- **Location:** lines 66-77
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls HTTP APIs.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: post, json, RuntimeError.

### `_call_gemini(prompt, api_key)`
- **Location:** lines 80-87
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls Gemini API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Client, generate_content.

### `_call_anthropic(prompt, api_key)`
- **Location:** lines 90-98
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls Anthropic API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Anthropic, create.

### `_llm_call(prompt, provider, api_key=None, model='llama3-8b-8192', ollama_host='http://localhost:11434')`
- **Location:** lines 101-112
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: ValueError, _call_groq, _call_ollama, _call_gemini, _call_anthropic.

### `_clean_code(raw)`
- **Location:** lines 115-125
- **Q1 — Irreducible job:** Strip markdown fences if LLM adds them.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: splitlines, strip, startswith, append, join.

### `_save_script(code, gap, output_dir)`
- **Location:** lines 128-140
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes files; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: lower, join, strftime, makedirs, str, replace, Path, open.

### `show_possibilities(schema, provider, api_key=None, model='llama3-8b-8192', ollama_host='http://localhost:11434')`
- **Location:** lines 143-173
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, enumerate, _llm_call, append, _build_preview_prompt, strip, len, splitlines.

### `approval_gate(possibilities)`
- **Location:** lines 176-214
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; waits for user input.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, lower, len, strip, int, split, append, input.

### `write_approved(approved, schema, project_root, provider, api_key=None, model='llama3-8b-8192', ollama_host='http://localhost:11434')`
- **Location:** lines 217-257
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: join, print, _llm_call, _clean_code, _save_script, append, _build_code_prompt, len.

### `run_hitl_pipeline(schema, project_scan, project_root, provider='groq', api_key=None, model='llama3-8b-8192', ollama_host='http://localhost:11434')`
- **Location:** lines 260-278
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: show_possibilities, approval_gate, write_approved, print.

## Module: `maira/scanner/project_scanner.py`

### `scan_project(root_path)`
- **Location:** lines 39-76
- **Q1 — Irreducible job:** Walk project folder and collect all relevant paths.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: resolve, ProjectScan, walk, relative_to, set, Path, str, append.

### `print_scan(scan)`
- **Location:** lines 79-105
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, len.

## Module: `maira/scanner/result_parser.py`

### `parse_csv(path)`
- **Location:** lines 23-33
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads CSV data.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: read_csv, ParsedResult, len, list, to_dict, str, describe.

### `parse_json(path)`
- **Location:** lines 36-56
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: isinstance, ParsedResult, open, load, len, str, list, keys.

### `parse_npz(path)`
- **Location:** lines 59-68
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** loads NumPy files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load, ParsedResult, list, str.

### `parse_file(file_path, root)`
- **Location:** lines 71-84
- **Q1 — Irreducible job:** Parse a single result file based on its extension.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: lower, Path, parse_csv, parse_json, parse_npz, ParsedResult.

### `parse_all(result_files, root)`
- **Location:** lines 87-93
- **Q1 — Irreducible job:** Parse all result files from a project scan.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: parse_file, append.

### `print_parsed(results)`
- **Location:** lines 96-109
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, items.

## Module: `maira/scanner/schema_detector.py`

### `_collect_tokens(scan, results)`
- **Location:** lines 32-48
- **Q1 — Irreducible job:** Collect all meaningful tokens from folder names and result keys.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: set, split, add, get, replace, lower.

### `_detect_gaps(scan)`
- **Location:** lines 51-87
- **Q1 — Irreducible job:** Find unexplored experiment combinations.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: join, lower, append.

### `detect_schema(scan, results)`
- **Location:** lines 90-129
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: _collect_tokens, max, _detect_gaps, ProjectSchema, len, append, join, sorted.

### `print_schema(schema)`
- **Location:** lines 132-149
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print.

## Module: `maira/setup_wizard.py`

### `load_config()`
- **Location:** lines 15-19
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: exists, open, load.

### `save_config(config)`
- **Location:** lines 22-24
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** writes JSON; reads/writes files.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: open, dump.

### `test_groq(api_key)`
- **Location:** lines 27-39
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; calls Groq API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Groq, create, print.

### `test_ollama(host='http://localhost:11434')`
- **Location:** lines 42-48
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** calls HTTP APIs.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: get.

### `test_gemini(api_key)`
- **Location:** lines 51-62
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; calls Gemini API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Client, generate_content, print.

### `test_anthropic(api_key)`
- **Location:** lines 65-77
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; calls Anthropic API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: Anthropic, create, print.

### `run_wizard()`
- **Location:** lines 80-218
- **Q1 — Irreducible job:** No inline docstring; behavior inferred from implementation.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; waits for user input; calls Anthropic API.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: print, save_config, strip, test_groq, _get_wsl_host, get, input, test_gemini.

### `_get_wsl_host()`
- **Location:** lines 221-234
- **Q1 — Irreducible job:** Get Windows host IP from WSL.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** No external side effects beyond in-memory computation.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: run, splitlines, split.

### `get_or_setup_config()`
- **Location:** lines 237-253
- **Q1 — Irreducible job:** Load config if exists, show it and ask to keep or change.
- **Q2 — Preconditions:** Caller must provide valid inputs matching expected project paths/data/provider setup; function-specific validation is partial unless noted in code.
- **Q3 — Inputs/Outputs:** Inputs come from arguments; output is whatever the function returns in implementation (object/list/dict/string/None).
- **Q4 — Side effects:** prints to console; waits for user input.
- **Q5 — Failure surfaces:** Missing files, malformed data, unavailable provider APIs, or weak pattern matches can change behavior; many modules deliberately catch exceptions and continue.
- **Q6 — Pipeline evidence:** Key internal calls: load_config, run_wizard, print, lower, strip, input.

## End Storyline: How the whole system behaves from first principles

A researcher points MAIRA at a project path. The scanner reduces the problem to observable artifacts (folders, metrics files, model files) instead of source-code instrumentation. The parser then turns heterogeneous result formats into compact summaries. Schema detection converts these summaries into a project-type hypothesis plus experiment gaps (what has not been tested yet).

Next, dependency and quality gates prevent invalid conclusions: dependency checks block experiments missing prerequisites; hyperparameter and curve analysis measure sensitivity and training health; reproducibility scoring asks publication-standard questions and quantifies what is missing. This means MAIRA does not just suggest “more experiments,” it tries to ensure they are scientifically defensible.

After analysis, dataset architect and LLM advisor transform raw diagnostics into actionable recommendations. The code-writer stage remains human-in-the-loop: MAIRA can propose and generate scripts, but approval is explicit before writing files. Once experiments run, auto-detection and memory modules close the loop by matching new result artifacts back to prior gaps, computing deltas vs baseline, and re-ranking future priorities. In narrative terms: **observe → interpret → challenge assumptions → propose → approve → execute → measure → remember → improve**.

That storyline is the core first principle of this codebase: every function exists to move one step along this closed research-improvement loop while minimizing manual bookkeeping.