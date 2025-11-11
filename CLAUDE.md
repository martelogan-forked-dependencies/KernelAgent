# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

KernelAgent is a multi-agent system that synthesizes verified Triton GPU kernels from PyTorch programs. It uses LLM-assisted refactoring, parallel kernel generation, and runtime verification to transform PyTorch code into optimized Triton kernels.

Key workflow:
1. **AutoRouter** decides between direct KernelAgent path or full Fuser pipeline
2. **Fuser Orchestrator** refactors PyTorch into fusable subgraphs
3. **Subgraph Extractor** analyzes and deduplicates subgraphs by shape signatures
4. **Dispatcher** spawns parallel TritonKernelAgent workers for each subgraph
5. **TritonKernelAgent** iteratively generates and verifies kernels with strict PyTorch fallback bans
6. **Composer** stitches verified kernels into a single Triton program with self-tests

All artifacts are written to `.fuse/<run_id>/` including session logs, generated kernels, and composed output.

## Common Commands

### Installation
```bash
pip install -e .              # Standard install
pip install -e ".[dev]"       # Install with dev dependencies
```

### Testing
```bash
# Run all tests
pytest tests/ -v
uv run pytest tests/ -v       # Using uv (matches CI)

# Run with coverage
pytest tests/ -v --cov=triton_kernel_agent --cov-report=term-missing

# Run end-to-end test (requires LLM API key + GPU)
python e2e_test.py
uv run python e2e_test.py
```

### Linting
```bash
ruff check .                  # Check for linting issues
```

### Running Workflows

```bash
# Auto-route a KernelBench problem (decides between direct KernelAgent or Fuser pipeline)
python -m Fuser.auto_agent --problem /path/to/problem.py --verify

# Run full pipeline manually (extract → dispatch → compose)
python -m Fuser.pipeline \
  --problem /path/to/problem.py \
  --extract-model gpt-5 \
  --dispatch-model o4-mini \
  --compose-model o4-mini \
  --workers 4 \
  --max-iters 5 \
  --verify

# Launch interactive UIs
kernel-agent              # Triton KernelAgent UI
fuser-ui                  # Fuser orchestration UI
pipeline-ui               # Full pipeline UI
```

## Architecture

### Core Components

**triton_kernel_agent/** - Core kernel generation system
- `agent.py`: Main TritonKernelAgent orchestrator. Manages parallel workers, handles LLM provider selection, and coordinates kernel generation rounds. Key config: `num_workers`, `max_rounds`, `model_name`, `high_reasoning_effort`
- `manager.py`: WorkerManager that spawns/monitors verification workers in separate processes
- `worker.py`: Individual worker that iteratively generates kernel code, runs verification tests, and refines based on failures. Enforces strict bans on PyTorch fallbacks (torch.nn, torch.nn.functional) via regex patterns
- `prompt_manager.py`: Manages Jinja2 templates in `templates/` for generating LLM prompts
- `providers/`: Adapter layer for OpenAI and Anthropic APIs with relay support

**Fuser/** - Pipeline orchestration and fusion
- `auto_agent.py`: Routes problems to KernelAgent or Fuser based on AST analysis (detects attention patterns, conv_transpose2d, control flow, op chain length). Uses cached decisions in `.fuse/router_cache.json`
- `orchestrator.py`: Rewrites PyTorch modules into fusable subgraphs, validates via execution, creates tarball artifacts. Manages run directories via `paths.py`
- `subgraph_extractor.py`: LLM-powered analysis that extracts JSON array of subgraphs with exact shape signatures. Deduplicates by shape to enable kernel reuse
- `dispatch_kernel_agent.py`: Converts each subgraph JSON entry to Triton spec, spawns parallel TritonKernelAgent processes
- `compose_end_to_end.py`: Stitches verified kernels into single Triton program with `@triton.jit` decorators and self-test harness
- `runner.py`: Sandboxed subprocess executor for kernel verification. Checks for sentinel string "ALL_TESTS_PASSED" or "PASS" regex. Enforces timeouts and resource limits
- `config.py`: Dataclasses for orchestrator/worker configuration and run state management
- `paths.py`: Run directory management and path safety validation

### Key Patterns

**Run Directory Structure**: Every pipeline run creates `.fuse/<run_id>/` containing:
- `orchestrator/code.py.tgz` - Fused PyTorch refactor
- `subgraphs.json` - Shape-specialized subgraph descriptions
- `kernels_out/<subgraph_id>/` - Per-subgraph KernelAgent sessions
- `compose_out/composed_kernel.py` - Final Triton program + self-test

**Verification Model**: Workers execute generated kernels in sandboxed subprocesses via `runner.py`. Success requires:
1. Exit code 0
2. Either "ALL_TESTS_PASSED" sentinel or "PASS" regex match in output
3. No PyTorch fallback imports (torch.nn, torch.nn.functional)

**LLM Provider Selection**: Supports OpenAI, Anthropic, and custom relay endpoints. Model selection hierarchy:
1. Explicit `model_name` parameter
2. `OPENAI_MODEL` environment variable
3. Falls back to `claude-sonnet-4-20250514` (Anthropic)

**Parallel Execution**: Dispatcher uses `dispatch-jobs auto` to match worker count to subgraph count. Each worker runs iterative refinement up to `max_iters` with `llm_timeout_s` and `run_timeout_s` constraints.

## Environment Configuration

Configuration via `.env` file or environment variables (loaded by `python-dotenv`):

```bash
# LLM Providers
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_MODEL=gpt-5                # Default model for extraction/dispatch/compose

# Relay configuration (optional)
LLM_RELAY_URL=http://127.0.0.1:11434
LLM_RELAY_TIMEOUT_S=120

# Agent behavior
NUM_KERNEL_SEEDS=4                # Parallel workers per kernel
MAX_REFINEMENT_ROUNDS=10          # Retry budget per worker
LOG_LEVEL=INFO
```

Additional knobs in `triton_kernel_agent/agent.py` and `Fuser/config.py`.

## Testing Notes

- **Unit tests** (`tests/`) don't require GPU or LLM API keys
- **End-to-end tests** (`e2e_test.py`) require both GPU and API keys
- **Template changes** in `triton_kernel_agent/templates/*.j2` must be validated with e2e runs
- CI runs on Ubuntu and macOS with Python 3.12 (see `.github/workflows/ci.yml`)

## Working with Templates

Jinja2 templates in `triton_kernel_agent/templates/` drive LLM prompt generation. Changes affect generation behavior and require e2e validation. Templates are packaged via `pyproject.toml` configuration.

## KernelBench Integration

By default, UIs search for KernelBench at `../KernelBench`. Install separately:
```bash
git clone https://github.com/ScalingIntelligence/KernelBench.git
```

## Artifact Inspection

Run artifacts are designed for reproducibility:
- Inspect individual kernel sessions in `kernels_out/<subgraph_id>/`
- Review LLM prompts/responses in worker session directories
- Execute composed kernels directly: `python .fuse/<run_id>/compose_out/composed_kernel.py`
- Check `summary.json` files for success/failure metadata
