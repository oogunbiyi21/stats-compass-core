# Architecture Guide

This document explains the architectural decisions in stats-compass-core, particularly the stateful design pattern and workflow-based orchestration that may seem unconventional for a Python library.

## Why Stateful Design?

stats-compass-core is a **tool library** designed to work with AI agent protocols (MCP, OpenAI function calling, etc.) where LLMs orchestrate tool calls. While [stats-compass-mcp](https://github.com/oogunbiyi21/stats-compass-mcp) wraps this library as an MCP server, the core library itself is protocol-agnostic.

This distinction matters because the design patterns here address constraints common to **all** LLM-to-tool communication, not just MCP.

### The LLM-Tool Communication Constraint

In protocols where LLMs call tools, **LLMs cannot pass complex Python objects between calls**. All communication happens via JSON-serializable messages. This means:

- ❌ Cannot pass DataFrames directly between tools
- ❌ Cannot pass trained models between tools  
- ❌ Cannot maintain context across multiple operations
- ✅ Can pass simple identifiers (strings, numbers)
- ✅ Can pass JSON-serializable results

### The Traditional Alternative (and why it doesn't work)

A traditional functional approach might look like:

```python
# This CANNOT work with LLM tool calling - LLM cannot pass df between calls
df = load_csv("data.csv")
df = drop_na(df, columns=["age"])
result = describe(df)
```

The LLM would need to serialize the entire DataFrame in each message, which is:
1. Impractical (DataFrames can be gigabytes)
2. Slow (serialization overhead)
3. Error-prone (type conversion issues)

### Our Solution: Named References

Instead, we use a **named reference pattern**:

```python
# Tool calls via any LLM protocol (MCP, function calling, etc.)
load_csv(path="data.csv")                    # → stores as "data"
drop_na(dataframe_name="data", columns=["age"])  # → updates in place
describe(dataframe_name="data")              # → returns JSON stats
```

The `DataFrameState` class manages:
- **Multi-DataFrame storage**: Multiple named DataFrames in memory
- **Active DataFrame tracking**: Default target when name not specified  
- **Model storage**: Trained ML models referenced by ID
- **Memory limits**: Prevents runaway memory usage (500MB default)

## Four-Tier Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MCP Protocol Layer                      │
│  (JSON messages, tool schemas, LLM interaction)             │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Workflow Tools (Tier 1)                  │
│  run_preprocessing, run_classification, run_eda_report...   │
│  - Orchestrate multiple sub-tools                           │
│  - Return WorkflowResult with step-by-step details          │
│  - Handle complex multi-step operations                     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│               Category Executors (Tier 2 - Optional)        │
│  execute_cleaning, execute_eda, describe_cleaning...        │
│  - Thin dispatchers to sub-tools                            │
│  - Reduce tool count for clients with limits                │
│  - Return sub-tool results unchanged                        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      Sub-Tool Functions (Tier 3)            │
│  load_csv, drop_na, describe, train_linear_regression...    │
│  - Receive (state, params) tuple                            │
│  - Return Pydantic result models (JSON-serializable)        │
│  - Atomic operations on DataFrames/models                   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     DataFrameState (Tier 4)                 │
│  - Named DataFrame storage                                  │
│  - Model storage                                            │
│  - Memory management                                        │
└─────────────────────────────────────────────────────────────┘
```

### Tier Breakdown

**Tier 1: Workflow Tools** - High-level orchestration for common tasks
- Single-call solutions for multi-step operations
- Example: `run_preprocessing` → analyze missing → impute → handle outliers → dedupe
- Returns `WorkflowResult` with step-by-step transparency

**Tier 2: Category Executors (Optional)** - Dynamic tool dispatchers
- `describe_cleaning` returns schemas for all cleaning sub-tools
- `execute_cleaning("drop_na", params)` dispatches to the actual sub-tool
- Used by MCP clients that struggle with 50+ tools (Gemini, GPT)
- Claude Desktop and VS Code work fine without this layer

**Tier 3: Sub-Tool Functions** - Atomic data operations
- Each does one thing well (drop rows, train model, create chart)
- All follow `(state, params) → result` signature
- Unchanged from original design - backward compatible

**Tier 4: DataFrameState** - Shared memory and resource management
- Multiple named DataFrames
- Trained model storage by ID
- Memory limits and cleanup

## Design Decisions

### 1. All Tools Accept `state` Parameter

Every tool function follows this signature:

```python
def tool_name(state: DataFrameState, params: InputModel) -> ResultModel
```

This is intentional - it allows the hosting server (e.g., stats-compass-mcp) to inject the shared state instance into each tool call.

### 2. Workflow Tools Return Step-by-Step Results

Workflow tools orchestrate multiple sub-tools and return detailed execution results:

```python
@registry.register(category="workflows", tier="workflow")
def run_preprocessing(state: DataFrameState, params: RunPreprocessingInput) -> WorkflowResult:
    """Execute multiple cleaning steps in sequence."""
    steps = []
    
    # Step 1: Analyze missing data
    result1 = analyze_missing_data(state, AnalyzeMissingInput(...))
    steps.append(WorkflowStepResult(...))
    
    # Step 2: Clean dates (if configured)
    if params.config.date_cleaning:
        result2 = clean_dates(state, CleanDatesInput(...))
        steps.append(WorkflowStepResult(...))
    
    # Step 3: Apply imputation
    result3 = apply_imputation(state, ImputationInput(...))
    steps.append(WorkflowStepResult(...))
    
    # ... more steps ...
    
    return WorkflowResult(
        workflow_name="run_preprocessing",
        status="success",
        steps=steps,
        artifacts=WorkflowArtifacts(dataframes_created=[...], ...)
    )
```

The `WorkflowResult` provides:
- Transparency: What happened at each step
- Error handling: Which step failed and why
- Recovery hints: Suggestions for the LLM to retry
- Artifacts: Summary of created DataFrames, models, charts

### 3. Sub-Tools Remain Unchanged

The workflow layer is **purely additive**. Sub-tools retain their original signatures:

```python
def drop_na(state: DataFrameState, params: DropNAInput) -> DataFrameMutationResult
```

No changes to:
- Sub-tool function signatures
- Sub-tool input schemas (Pydantic models)
- Sub-tool result types
- Existing tests
- Existing notebooks

Workflows simply call sub-tools and aggregate their results.

### 4. Results are Always JSON-Serializable

We use Pydantic models for all results to guarantee JSON serializability:

- `DescribeResult` - summary statistics as dicts
- `ChartResult` - base64-encoded PNG images
- `ModelTrainingResult` - metrics and model ID (not the model itself)
- `WorkflowResult` - step-by-step execution details with nested results

### 5. Models Stored by ID, Not Returned

When you train a model:

```python
train_linear_regression(state, params)
# Returns: ModelTrainingResult(model_id="lr_abc123", metrics={...})
```

The actual sklearn model is stored in `state._models["lr_abc123"]`. The LLM receives only the ID, which it can use in subsequent calls:

```python
evaluate_classification_model(state, EvaluateInput(model_id="lr_abc123", ...))
```

### 6. Transforms Create New DataFrames (Copy-on-Write)

Transform operations like `pivot`, `groupby_aggregate`, and `filter_dataframe` create new DataFrames rather than mutating the source:

```python
# Source "sales" is not modified
pivot(state, PivotInput(dataframe_name="sales", result_name="sales_pivot", ...))
# Now have both "sales" (original) and "sales_pivot" (transformed)
```

This prevents unexpected side effects and allows the LLM to "undo" by simply using the original DataFrame name.

### 7. Optional Dependencies

Heavy dependencies (scikit-learn, matplotlib) are optional to keep the core lightweight:

```bash
pip install stats-compass-core        # Core only (pandas, numpy)
pip install stats-compass-core[ml]    # + scikit-learn
pip install stats-compass-core[plots] # + matplotlib, seaborn
pip install stats-compass-core[all]   # Everything
```

Tools gracefully fail with helpful messages when optional deps are missing.

## Workflow Architecture

### Workflow Data Structures

#### WorkflowStepResult
Each step in a workflow produces this:

```python
WorkflowStepResult
├── step_name: str                    # "load_csv", "describe", "impute"
├── step_index: int                   # 1, 2, 3...
├── status: StepStatus                # "success" | "failed" | "skipped"
├── duration_ms: int | None           # How long this step took
├── summary: str                      # Human-readable: "Loaded 1,234 rows"
├── result: dict | None               # The actual tool output (serialized)
├── image_base64: str | None          # If step produced a chart
├── error: str | None                 # If failed, what went wrong
├── skip_reason: str | None           # If skipped, why
└── dataframe_produced: str | None    # Name of any new DataFrame created
```

#### WorkflowResult
Returned by any workflow tool:

```python
WorkflowResult
├── workflow_name: str                # "run_eda_report"
├── status: WorkflowStatus            # "success" | "partial_failure" | "failed"
├── started_at: datetime
├── completed_at: datetime
├── total_duration_ms: int
├── input_dataframe: str              # What we started with
├── steps: list[WorkflowStepResult]   # All step results in order
├── artifacts: WorkflowArtifacts      # Summary of what was produced
├── error_summary: str | None         # If failed/partial, top-level explanation
├── suggestion: str | None            # Recovery hint for agent
└── recoverable: bool                 # Can agent retry with different params?
```

#### WorkflowArtifacts
Summary of everything produced:

```python
WorkflowArtifacts
├── dataframes_created: list[str]           # ["cleaned_data", "predictions"]
├── models_created: list[str]               # ["rf_classifier_churn_20241222"]
├── charts: list[ChartArtifact]             # Chart metadata and base64 images
└── final_dataframe: str | None             # The "main" output DataFrame
```

### Configuration Objects

Workflows accept optional config objects for customization:

```python
# Preprocessing with date cleaning
config = PreprocessingConfig(
    date_cleaning=DateCleaningConfig(
        date_column='Date',
        fill_method='ffill',
        infer_frequency=True
    ),
    imputation=ImputationConfig(strategy='median'),
    outliers=OutlierConfig(method='iqr', action='cap')
)
result = run_preprocessing(state, RunPreprocessingInput(config=config))
```

Available configs:
- `PreprocessingConfig` - imputation, outliers, date cleaning, dedupe
- `ClassificationConfig` - model type, hyperparameters, plots to generate
- `RegressionConfig` - model type, hyperparameters, plots to generate
- `EDAConfig` - which analyses/plots to include
- `TimeSeriesConfig` - ARIMA parameters, forecast periods, validation

### The supervised skeleton

`run_classification` and `run_regression` are the same sequence — drop columns,
feature-engineer, train, evaluate, plot, assemble — and were originally two
near-identical files. Keeping them in step by hand did not work: three defects
shipped where a fix was applied to one and missed the other.

The sequence now lives once in `workflows/supervised.py`. Each workflow declares
only what differs, as a `SupervisedSpec`: which trainers to dispatch to, which
evaluator to call, and a `build_plot_params` callable returning either
parameters or a reason for skipping. `tests/test_workflow_parity.py` runs both
through identical scenarios and asserts identical step numbering, artifact
ordering and result shape.

### Warnings: results nobody checks

These tools often run with no one reading the output, so a number that is
confidently wrong is worse than an error. Where a tool can tell, it returns a
`ToolWarning` (`code`, `message`, `columns`) in the result's `warnings` and
records it in the op-log (`state.get_history()`, operation `"warning"`).
Workflows lift every step's warnings into `WorkflowResult.warnings`, translated
back to the input's column names.

`docs/audit/unattended.md` lists every cleaning, transform, EDA and
time-series subtool with what it does when nobody checks its output and which
warnings it raises; a test keeps that list in step with the registry.

The supervised path raises these:

- `FEATURES_INFERRED`: no `feature_columns` were declared, so the trainer used
  every numeric column except the target. The fallback is kept for library
  callers; the warning names what it took. When features *are* declared,
  feature engineering bins and encodes only categoricals among them.
- `LEAKAGE_SUSPECTED`: one feature on its own predicts the target perfectly on
  the training split, through its null pattern or its value (`ml/leakage.py`).
  That is almost always a column recorded after the outcome.
- `HIGH_CARDINALITY`: a "categorical" column with more than 200 unique values,
  or more unique values than half its non-null rows, is an identifier.
  `bin_rare_categories` and `mean_target_encoding` skip it with this warning;
  feature engineering screens it out before either runs (a
  `screen_categoricals` step) and drops it from declared features, so it never
  reaches the model whether or not binning is enabled.

### Available Workflows

#### EDA Report (`run_eda_report`)
Comprehensive data analysis in one call:
```
load_csv → get_schema → describe → analyze_missing_data 
→ correlations → data_quality_report
→ (auto-generate) histograms for numeric cols
→ (auto-generate) bar_charts for categorical cols
```
*Output: Complete summary + charts*

#### Preprocessing Pipeline (`run_preprocessing`)
Data cleaning and preparation:
```
analyze_missing_data → clean_dates (optional)
→ apply_imputation → handle_outliers 
→ dedupe
```
*Output: Cleaned DataFrame ready for ML*

#### Classification Pipeline (`run_classification`)
Train and evaluate classification model:
```
train_random_forest_classifier (or user choice)
→ evaluate_classification_model
→ confusion_matrix_plot
→ roc_curve_plot
→ precision_recall_curve_plot
→ feature_importance
```
*Output: Trained model + all evaluation artifacts*

#### Regression Pipeline (`run_regression`)
Train and evaluate regression model:
```
train_random_forest_regressor (or user choice)
→ evaluate_regression_model
→ feature_importance
```
*Output: Trained model + evaluation metrics*

`RegressionConfig.plots` also defaults to `residuals` and `predicted_vs_actual`,
but neither has a plot tool yet. Both are reported as skipped steps rather than
dropped silently, so the gap is visible in the result.

#### Time Series Forecast (`run_timeseries_forecast`)
Complete ARIMA forecasting workflow:
```
validate_dates → check_stationarity
→ find_optimal_arima (if auto mode)
→ fit_arima
→ forecast_arima
→ arima_forecast_plot
```
*Output: Trained ARIMA model + forecast + visualization*

### Why Workflows?

Without workflows, agents need 8-10 tool calls for common tasks:
```
Agent: Load data
Agent: Check missing values  
Agent: Impute with mean
Agent: Check for outliers
Agent: Cap outliers
Agent: Remove duplicates
...
```

With workflows, one call does it all:
```
Agent: Run preprocessing on my data
→ [Workflow executes all steps]
→ Returns step-by-step results + final DataFrame
```

Benefits:
- **Reduced latency**: One round-trip instead of 10
- **Better UX**: Transparent multi-step execution
- **Error recovery**: Clear failure points with suggestions
- **Consistency**: Best practices baked in

## Series statistics (`stats_compass_core.series`)

Plain functions over daily series, separate from the tool registry: series in,
statistics out. They are built to run with nobody checking the output, so:

- A shortage of data is a returned `Insufficient(needs, has, unit, reason)`,
  never an exception. Exceptions mean a caller error.
- Calibration values and sufficiency floors are arguments with defaults.
- Nothing draws at random: the same input always gives the same output.
- Results are structured facts; wording them is the caller's job.

| Function | Answers |
|---|---|
| `decompose` | trend + seasonal components + remainder; methods `mstl`, `stl` (weekly sums), `fourier` |
| `month_effects` | each calendar month's effect in percent of trend, with an interval |
| `verdict` | is a period expected, noise, or a real change (bands first, then a test fitting the kind) |
| `forecast` | daily points and monthly totals ahead, with intervals that never narrow |
| `its_lift` | a window's lift over its counterfactual (interrupted time series); optionally each day around it, observed against expected, for a chart |
| `detect_run` | a run of same-direction weekly moves, judged against the series' own history |
| `repeat_rate`, `median_gap` | a cohort's repeat share with an exact interval; the typical gap between orders |
| `compare_means` | one group's mean against another's (for example spend after a first order): skew-corrected interval per group, Welch's test for the verdict |

**How uncertainty is measured.** Intervals and tests come from the
expectation's own past errors (`Decomposition.expectation_errors`): the same
estimator applied at every earlier position, with the seasonal pattern read as
a forecast would have read it. With two years of history a past position's
seasonal was partly fitted from its own values, which flatters the error. For
`fourier` that is removed exactly, by deleting each window's rows from the
least-squares fit; for `mstl` and `stl` the errors stay in sample and run about
1.2x small. Prefer `fourier` where calibration matters.

**Why the annual component is smoothed.** With two years of data, a daily
annual component follows the noise: on patternless data MSTL's remainder had a
tenth of the true spread. `annual_smoothing_days` (default 31) smooths it and
returns the difference to the remainder, so one-day spikes such as Black Friday
land in the remainder.

Each module's docstring records what was measured on patternless data and why
the design is what it is.

## Caller input on a shared server

Every tool's arguments come from whoever calls it. On a laptop that is the user;
on the MCP server it is anyone who signs up, or a model steered by text in a
dataset. Two rules follow, both from the 8 October 2026 security scan
([docs/audit/security-2026-10.md](docs/audit/security-2026-10.md)):

- **Expressions are read, not executed.** `filter_dataframe`, `add_column` and
  `inspect_data` go through `utils/safe_expr.py`, a small allow-listed
  evaluator: columns, constants, arithmetic, comparisons, a fixed table of
  functions and column methods. Never `df.query` or `pd.eval`.
- **Files go where the session's `FilePolicy` allows.** Every write goes through
  `safe_save`/`safe_write_path` (one place calls `joblib.dump`, and a test holds
  it there). Every read goes through `check_read_path`. Unconfined by default;
  a server sets `write_root` and `read_roots` per session, or the
  `STATS_COMPASS_WRITE_ROOT` / `STATS_COMPASS_READ_ROOTS` environment variables.

## Memory Management

`DataFrameState` enforces a configurable memory limit (default 500MB):

```python
state = DataFrameState(max_memory_mb=1000)  # 1GB limit
```

When the limit is exceeded:
1. New DataFrame additions fail with `MemoryError`
2. Existing DataFrames remain accessible
3. LLM can delete DataFrames to free space

## Why Not Use a Traditional Design?

| Concern | Our Approach | Traditional Approach | Why We Chose Ours |
|---------|--------------|---------------------|-------------------|
| State persistence | Host-side `DataFrameState` | Return values | LLM protocols can't pass DataFrames |
| Model storage | ID-based lookup | Return model object | Models aren't JSON-serializable |
| Charts | Base64 PNG strings | matplotlib Figure | Figures aren't JSON-serializable |
| Memory | Explicit limits | Unbounded | Prevent runaway host memory |

## Testing Considerations

When testing tools:

```python
# Always create fresh state for isolation
def test_my_tool():
    state = DataFrameState()
    state.set_dataframe("test", sample_df)
    
    result = my_tool(state, MyToolInput(...))
    
    assert result.success
    # State modifications are isolated to this test
```

## Further Reading

- [MCP Protocol Specification](https://modelcontextprotocol.io)
- [README.md](./README.md) - Quick start and installation
- [API.md](./docs/API.md) - Complete tool reference
- [EXAMPLES.md](./docs/EXAMPLES.md) - Usage patterns
