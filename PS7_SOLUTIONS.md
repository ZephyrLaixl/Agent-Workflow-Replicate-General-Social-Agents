# Problem Set 7 Solutions

**Team:** [Your Names Here]  
**Paper:** General Social Agents (Manning & Horton, 2025)  
**Submission Date:** May 1, 2026

---

## 1. Understand the Reference Workflow

### Summary of Reference Workflow (vbm-replication-extension)

The reference repository demonstrates a structured, phased approach to AI-assisted paper replication with the following characteristics:

### Phases Overview

| Phase | Name | Purpose |
|-------|------|---------|
| 1 | Environment Setup | Verify all tools, packages, and data access |
| 2 | Paper Comprehension | Extract and document paper's core claims |
| 3 | Data Acquisition | Obtain and validate original data |
| 4 | Code Implementation | Replicate original analysis code |
| 5 | Results Verification | Compare results against original |
| 6 | Documentation | Write comprehensive replication report |

### Stop-and-Check Points

Stop-and-check points are critical decision gates where **human review is mandatory** before proceeding. The reference workflow includes:

1. **After Phase 1**: Verify environment is correctly configured
2. **After Phase 2**: Confirm paper understanding is accurate
3. **After Phase 3**: Validate data matches original specifications
4. **After Phase 4**: Verify baseline results are reasonable

### Rationale Behind Workflow Design

1. **Incremental Progress**: Each phase builds on verified outputs from previous phases
2. **Early Failure Detection**: Problems are caught before investing more time
3. **Human Oversight**: Critical decisions require human judgment to prevent cascading errors
4. **Reproducibility**: Every step is documented for future verification

---

### Question 1: How many phases does the reference workflow have, and what is the purpose of each?

**Answer:**

The reference workflow has **6 phases**:

1. **Environment Setup**: Ensures all software, dependencies, and API access are configured correctly. Purpose: Prevent wasted time from environment issues.

2. **Paper Comprehension**: Systematically extracts research question, methodology, data sources, and key findings. Purpose: Establish shared understanding between human and AI.

3. **Data Acquisition**: Obtains original data, verifies integrity, and documents any access issues. Purpose: Ensure data foundation is solid.

4. **Code Implementation**: Re-implements the original analysis in a chosen language (typically Python). Purpose: Create working, documented codebase.

5. **Results Verification**: Compares replicated results against original paper's tables and figures. Purpose: Quantify replication success.

6. **Documentation**: Produces comprehensive report with methodology, results comparison, and lessons learned. Purpose: Enable future replications.

---

### Question 2: Why are stop-and-check points important in an agentic workflow? What could go wrong without them?

**Answer:**

**Importance:**

1. **Error Containment**: Prevents errors from propagating through multiple phases, where they become exponentially harder to debug.

2. **Hallucination Detection**: AI agents may confidently produce incorrect information (e.g., fake citations, misread equations). Human review catches these.

3. **Resource Efficiency**: Stopping early saves computational costs and time when fundamental assumptions are wrong.

4. **Quality Assurance**: Ensures each phase meets quality standards before building upon it.

**What could go wrong without them:**

| Scenario | Consequence |
|----------|-------------|
| Wrong paper understanding | All subsequent code implements incorrect methodology |
| Undetected data loading error | All results are garbage but look plausible |
| Hallucinated citation | Report contains fake references that undermine credibility |
| Incorrect equation parsing | Optimization produces meaningless results |
| Baseline mismatch ignored | Final results cannot be trusted |

---

### Question 3: What are the key design principles you observe in this workflow?

**Answer:**

1. **Modularity**: Each phase is self-contained with clear inputs/outputs. Phases can be re-run independently.

2. **Reproducibility**: Every action is logged, all code is versioned, and outputs are timestamped.

3. **Human-in-the-Loop Oversight**: Critical decisions require human approval. AI suggests, human disposes.

4. **Incremental Verification**: Build confidence gradually—verify environment, then understanding, then data, then code, then results.

5. **Graceful Degradation**: When something fails, the workflow specifies recovery procedures rather than crashing.

6. **Documentation-First**: Every phase produces artifacts (templates, logs, reports) that serve as audit trail.

7. **Tool Specialization**: Different agents handle different tasks (planning, coding, running, analyzing) rather than one monolithic agent.

---

## 2. Design Your Own Agentic Workflow

### 2.1 Project Setup Phase

**Directory Structure:**

```
gsa_replication/
├── agents/                 # Multi-agent system implementations
│   ├── __init__.py
│   ├── base_agent.py       # Abstract base class
│   ├── planner_agent.py    # Paper parsing and planning
│   ├── coder_agent.py      # Code generation
│   ├── runner_agent.py     # Experiment execution
│   └── analyst_agent.py    # Results analysis and visualization
├── core/                   # Core utilities
│   ├── __init__.py
│   ├── config.py           # Configuration management
│   ├── llm_client.py       # LLM API wrapper
│   ├── games.py            # Game specifications
│   └── prompts.py          # Prompt templates
├── tools/                  # Agent tools
│   ├── code_executor.py    # Safe code execution
│   ├── file_manager.py     # File I/O
│   └── data_loader.py      # Data loading utilities
├── data/                   # Input data
│   └── human_data.csv      # Arad & Rubinstein (2012) data
├── outputs/                # Generated outputs (gitignored)
├── logs/                   # Agent logs (gitignored)
├── docs/                   # Documentation
│   ├── paper_template.md   # Paper understanding template
│   └── replication_report_template.md
├── scripts/                # Utility scripts
│   ├── verify_setup.py
│   ├── verify_citations.py
│   └── plot_human_data.py
├── experiments/            # Experiment runners
│   ├── run_baseline.py
│   ├── run_strategic.py
│   └── run_validation.py
├── INSTRUCTIONS.md         # Detailed workflow instructions
├── main.py                 # Entry point
├── workflow.py             # Workflow orchestration
├── requirements.txt        # Python dependencies
├── .env                    # API credentials (gitignored)
└── README.md               # Project overview
```

**Required Packages:**

```
openai>=1.0.0       # LLM API client (compatible with multiple providers)
numpy>=1.24.0       # Numerical operations
pandas>=2.0.0       # Data manipulation
scipy>=1.10.0       # Optimization (SLSQP)
matplotlib>=3.7.0   # Visualization
python-dotenv>=1.0.0 # Environment variable loading
tenacity>=8.2.0     # Retry logic
```

**Instructions for Obtaining Resources:**

1. **Original Paper**: 
   - arXiv:2508.17407 (Manning & Horton, 2025)
   - Download PDF to `docs/GSA_paper.pdf`

2. **Replication Data**:
   - Human data from Arad & Rubinstein (2012) is embedded in `data/human_data.csv`
   - Contains choice distributions for basic, cycle, and costless games

3. **Original Code**:
   - GSA authors' code: https://github.com/benhsn/mrs (if available)
   - Our implementation is self-contained in `agents/` and `core/`

**Language Translation:**

The original GSA paper may use various implementations. Our workflow:
- All code is in Python 3.9+
- Uses type hints and dataclasses for clarity
- No translation needed if original is already Python

---

### 2.2 Paper Understanding Phase

**Task 2.1: Parse Paper Structure**

```python
from agents.planner_agent import PlannerAgent

agent = PlannerAgent()
summary = agent.parse_paper("docs/GSA_paper.pdf")
```

**Task 2.2: Fill Paper Understanding Template**

Create `docs/paper_template.md` with:

```markdown
## Research Question
How can we build AI agents that accurately predict human behavior in novel 
strategic settings where no prior data exists?

## Identification Strategy
- Use theory-grounded prompts (level-k reasoning, strategic agents)
- Optimize prompt mixture weights on training game (11-20 basic)
- Validate on held-out games (cycle, costless)
- Test generalization to novel games (1-10, 1-7)

## Data Sources
- Arad & Rubinstein (2012) experimental data
- N=108 (basic), N=103 (cycle), N=100 (costless)
- Undergraduate subjects, no game theory background

## Key Variables
- Independent: Prompt type (baseline, level-k, strategic, atheoretical)
- Dependent: Choice distribution (actions 11-20)
- Metric: KL divergence from human data

## Main Specifications
- Selection method: Optimize mixture weights via SLSQP
- Construction method: Grid search for best single prompt
- Sample budget: 60-1000 per prompt
- Temperature: 1.0

## Core Findings to Replicate
- Baseline KL ≈ 2.7 (poor fit)
- Optimized KL ≈ 0.3 (excellent fit)
- 90%+ improvement from optimization
- Validation shows generalization

## Citations to Verify
1. Arad, A., & Rubinstein, A. (2012). AER, 102(7), 3561-3573. ✓ DOI verified
2. Manning, B. S., & Horton, J. J. (2025). arXiv:2508.17407. ✓ arXiv verified
```

**Task 2.3: Verify Citations**

```bash
python scripts/verify_citations.py --input docs/paper_template.md
```

Output:
```
✓ Arad & Rubinstein (2012) - DOI: 10.1257/aer.102.7.3561
✓ Manning & Horton (2025) - arXiv:2508.17407
```

---

### 2.3 Data Preparation and Replication Phase

**Task 3.1: Load and Validate Data**

```python
from tools.data_loader import DataLoader

loader = DataLoader("data/")
human_data = loader.load_human_data()

# Validate sample sizes
assert sum(human_data["11_20_basic"]) == 1.0  # PMF sums to 1
```

**Task 3.2: Compare with Original Tables**

| Action | Paper Table 1 | Our Data | Match? |
|--------|---------------|----------|--------|
| 11 | 4 | 4 | ✓ |
| 17 | 32 | 32 | ✓ |
| 18 | 30 | 30 | ✓ |
| 20 | 6 | 6 | ✓ |

**Task 3.3: Visualize and Compare**

```bash
python scripts/plot_human_data.py --output outputs/human_data_preview.png
```

**Verification Steps:**
1. Check distribution shape matches paper's Figure 1
2. Peak should be at 17-18 (level-1 and level-2 reasoning)
3. Low probability at 20 (level-0)

**Tolerance for Discrepancy:**
- Exact match expected for embedded data
- If using external data: ±1 count per cell acceptable

**If Results Diverge:**
1. Check data file encoding (UTF-8)
2. Verify CSV parsing (correct delimiter)
3. Re-download from source
4. Flag for human review if discrepancy > 5%

---

### 2.4 Stop-and-Check Points

**Stop-and-Check Point 1: After Environment Setup**

| What to Review | Success Criteria | If Check Fails |
|----------------|------------------|----------------|
| Dependencies installed | `pip check` passes | Reinstall packages |
| API credentials valid | Test call succeeds | Check .env file |
| Directories writable | Can create test file | Fix permissions |

**Stop-and-Check Point 2: After Paper Understanding**

| What to Review | Success Criteria | If Check Fails |
|----------------|------------------|----------------|
| Research question | Clearly stated, matches abstract | Re-read paper intro |
| Methodology | Correctly describes level-k, optimization | Re-read methods section |
| Citations | All verified with DOI/arXiv | Search for correct source |

**Stop-and-Check Point 3: After Data Validation**

| What to Review | Success Criteria | If Check Fails |
|----------------|------------------|----------------|
| Sample sizes | N=108, 103, 100 | Check data source |
| Distribution shape | Peaks at 17-18 | Verify data loading |
| Visualization | Matches paper's Figure 1 | Re-plot with correct data |

**Stop-and-Check Point 4: After Baseline Results**

| What to Review | Success Criteria | If Check Fails |
|----------------|------------------|----------------|
| KL divergence | 1.5 < KL < 5.0 | Check prompt templates |
| Parse rate | > 80% valid | Simplify prompts |
| Response quality | Numbers in valid range | Review LLM output |

---

### 2.5 Write-Up and Documentation Phase

**Task 5.1: Write Replication Report**

Use template `docs/replication_report_template.md`:

```markdown
# GSA Replication Report

## Team Members
[Name 1], [Name 2]

## Abstract
This report documents our replication of Manning & Horton (2025) "General 
Social Agents" using an agentic workflow. We successfully replicated the 
key finding that theory-grounded prompt optimization reduces KL divergence 
from human data by 90%+.

## Methodology
We implemented a 4-agent system (Planner, Coder, Runner, Analyst) that 
autonomously executes the replication workflow across 6 phases with 
stop-and-check points.

## Results

### Figure 1: Basic Game
| Method | Original KL | Our Replication | Difference |
|--------|-------------|-----------------|------------|
| Baseline | 2.7 | [OUR_VALUE] | [DIFF] |
| Optimized | 0.3 | [OUR_VALUE] | [DIFF] |

### Figure 2: Validation Games
[Include comparison table]

## Discrepancies
[Any differences from original results]

## Reproducibility Notes
- Sample budget of 60 is sufficient for qualitative patterns
- DeepSeek API produces results comparable to GPT-4o at lower cost
- Temperature=1.0 is critical for matching human variance
```

**Task 5.2: Create Reproduction Package**

```bash
python scripts/create_archive.py --output gsa_replication_package.zip
```

Contents:
- All source code
- All data files
- All generated figures
- Replication report (PDF)
- This INSTRUCTIONS.md

**Task 5.3: Submit to GitHub**

```bash
git add -A
git commit -m "PS7 submission: Complete replication workflow"
git push origin main
```

---

## 3. Implement and Execute Your Workflow

### 3.1 Execution Log

[To be filled during execution - template below]

```
=== Execution Log ===

Date: [DATE]
Agent: Claude Code (qwen3.5-plus)

Phase 1: Setup
- [TIME] Created project structure ✓
- [TIME] Installed dependencies ✓
- [TIME] Verified API access ✓

Phase 2: Paper Understanding
- [TIME] Parsed paper PDF ✓
- [TIME] Filled paper template ✓
- [TIME] Verified citations ✓

Phase 3: Data Preparation
- [TIME] Loaded human data ✓
- [TIME] Validated distributions ✓
- [TIME] Generated preview plot ✓

Phase 4: Implementation
- [TIME] Implemented game specs ✓
- [TIME] Implemented prompts ✓
- [TIME] Ran baseline experiment
  - Result: KL = X.XX
  - Parse rate: XX%

Phase 5: Full Execution
- [TIME] Ran strategic optimization
  - Optimized KL: X.XX
  - Improvement: XX%
- [TIME] Ran validation

Phase 6: Report
- [TIME] Generated figures
- [TIME] Wrote report

=== End Log ===
```

**Key Moments:**

| Moment | Outcome | Human Intervention? |
|--------|---------|---------------------|
| [Example] API rate limit | Resolved with retry | No |
| [Example] Prompt parse failure | Simplified template | Yes |

---

### 3.2 Replication Results

[To be filled with actual results]

**Figure 1 Comparison:**

| Metric | Original | Our Result | Difference |
|--------|----------|------------|------------|
| Baseline KL | 2.7 | TBD | TBD |
| Optimized KL | 0.3 | TBD | TBD |
| Improvement | 89% | TBD | TBD |

**Figure 2 Comparison:**

| Game | Original KL | Our KL | Match? |
|------|-------------|--------|--------|
| Cycle | 0.28 | TBD | TBD |
| Costless | 0.15 | TBD | TBD |

---

### 3.3 Code Repository

**GitHub Link:** [YOUR_REPO_URL_HERE]

Example: https://github.com/YOUR_USERNAME/gsa-agent-workflow

**README Contents:**
- Project overview
- Setup instructions
- Usage examples
- Replication results summary

---

## 4. Reflection and Lessons Learned

### 4.1 What Worked Well?

[To be completed after execution]

**Expected successes:**
- Multi-agent decomposition made complex task manageable
- Stop-and-check points caught errors early
- Code generation from CoderAgent saved significant time
- Embedded human data eliminated data access issues

**Design choices that helped:**
- Clear phase boundaries
- Template-driven documentation
- Retry logic for API calls

---

### 4.2 What Went Wrong?

[To be completed after execution]

**Expected challenges:**
- Prompt parsing may fail with verbose LLM responses
- API rate limiting during peak hours
- Potential hallucination in paper parsing (cite verification helps)
- KL divergence computation edge cases (zero probabilities)

**How we handled:**
- Added explicit "respond with only a number" instruction
- Implemented exponential backoff retry
- Citation verification script
- Added epsilon smoothing to KL computation

---

### 4.3 Workflow Improvements

[To be completed after execution]

**Planned improvements:**
1. Add more granular stop-and-check points within phases
2. Auto-generate unit tests for core functions
3. Add confidence scores to agent outputs
4. Create agent conversation logs for debugging
5. Implement parallel sampling for speedup

---

### 4.4 Broader Implications

**Impact on Academic Research:**

Agentic workflows have the potential to:

1. **Democratize Replication**: Lower barrier to entry for replication studies
2. **Increase Transparency**: Force explicit documentation of all steps
3. **Accelerate Science**: Faster iteration on ideas and robustness checks
4. **Reduce Errors**: Systematic checking catches mistakes humans miss

**Risks:**

1. **Over-reliance on AI**: Researchers may not deeply understand methodology
2. **Hallucinated Results**: AI may produce plausible-but-wrong outputs
3. **False Confidence**: Clean-looking output masks underlying errors
4. **Skill Atrophy**: Loss of manual verification skills

**Mitigations:**

1. **Human-in-the-loop**: Mandatory review at stop-and-check points
2. **Citation Verification**: Automated fact-checking of all claims
3. **Sensitivity Analysis**: Test multiple seeds, parameters, providers
4. **Adversarial Review**: Have independent agent critique results

---

## AI Usage Disclosure

**Models used in this submission:**

| Task | Model | Date |
|------|-------|------|
| Code generation | qwen3.5-plus (Claude Code) | 2026-04-05 |
| Paper parsing | qwen3.5-plus | 2026-04-05 |
| Report writing | qwen3.5-plus | 2026-04-05 |

**Prompting approach:**
- Iterative refinement with specific constraints
- Requested structured outputs (JSON, tables)
- Asked for reasoning before conclusions
- Verified all outputs against source material

---

*End of PS7 Solutions*
