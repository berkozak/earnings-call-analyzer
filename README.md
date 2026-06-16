# Earnings Call Analyzer

An agentic AI tool that answers competitive intelligence questions across 32 enterprise software earnings calls using structured extraction, section-level retrieval, and a hybrid Haiku/Sonnet pipeline.

## What it does

Ask a natural language question — the system retrieves the relevant evidence from pre-structured summaries and synthesizes a grounded answer with verbatim quotes, speaker attribution, and company/quarter citations.

```
You: Is the enterprise software market in expansion or contraction right now?

Analyzing...

The market is in selective expansion, not broad contraction. Revenue growth
rates are accelerating at AI-native workloads while legacy seat-based models
face headwinds...

  "Our AI business surpassed $37 billion ARR, up 123%." — Satya Nadella, MSFT Q3 FY2026
  "Customers are moving past experimentation into full-scale enterprise-wide AI
   investment." — Gina Mastantuono, NOW Q1 FY2026
  ...

[Cost: $0.18]
```

## Companies and coverage

CRM, DDOG, HUBS, MSFT, NOW, SNOW, TEAM, WDAY — Q2/Q3/Q4 FY2025 through Q1 FY2027 depending on company (32 transcripts total).

## Architecture

The system uses a two-stage pipeline designed to maximize evidence quality while staying within context limits.

### Stage 1: Structured extraction (one-time, offline)

Each raw transcript (~10K tokens) is processed by `extract.py` into a structured intelligence summary (~6K tokens) with two sections:

**OBSERVED** — facts that require a verbatim quote as evidence:
- Financials (revenue, margins, guidance)
- CEO prepared remarks themes
- AI signals (product names, metrics, customer quotes)
- Pricing and GTM changes
- Competitor mentions (prepared remarks and Q&A separately)
- Capital allocation signals
- Q&A data points not in prepared remarks

**INTERPRETED** — analytical assessments requiring 2+ supporting signals with explicit reasoning:
- CEO tone and narrative framing
- Demand and customer sentiment
- Budget environment
- Deal cycle direction
- Competitive positioning
- Management confidence under Q&A pressure
- Notable absences (what was not discussed)
- Narrative shift from prior quarter
- Overall market signal

The distinction matters: every OBSERVED field contains the speaker's exact words. Every INTERPRETED field contains the supporting evidence chain, not just the conclusion.

### Stage 2: Agentic retrieval and synthesis (per query)

An agentic loop (Claude with tool use) selects the retrieval strategy based on the question:

| Question type | Tool used | Tokens loaded |
|---|---|---|
| Broad trend ("what are AI revenue impacts?") | `read_section_across_all("ai_signals")` | ~44K (all 32 companies, one section) |
| Macro synthesis ("expansion or contraction?") | `read_section_across_all` x2 (financials + demand) | ~18K |
| Single-company detail | `read_summary(company)` | ~6K |
| Topic discovery | `search_summaries(query)` | minimal |
| Raw quote verification | `read_transcript(file)` | ~10K (fallback only) |

This avoids two failure modes:
- Reading full transcripts for every query (expensive, slow)
- Reading synthesized conclusions without supporting evidence (the "summary of summary" problem)

### Hybrid model routing

Research steps (tool calls, retrieval decisions) use Claude Haiku. The final synthesis step uses Claude Sonnet. This cuts per-query cost by ~74% vs. Sonnet-only while keeping synthesis quality high.

| Step | Model | Why |
|---|---|---|
| Tool selection and retrieval | Haiku | Structured decision, low error rate |
| Final answer synthesis | Sonnet | Nuanced cross-company synthesis |

## Eval results

7 test cases scored by an LLM judge on a 1-5 rubric, with three rubric tiers:

| TC | Question type | Score | Cost |
|---|---|---|---|
| TC1 | CEO theme synthesis (32 companies) | 5/5 | $0.19 |
| TC2 | Customer spending pressure signals | 5/5 | $0.13 |
| TC3 | AI business impact | 5/5 | $0.20 |
| TC4 | Guidance direction | 5/5 | $0.19 |
| TC5 | Pricing and GTM shifts | 5/5 | $0.22 |
| TC6 | Single-company depth (Datadog Q1 2026) | 5/5 | $0.05 |
| TC7 | Multi-signal macro read (expansion vs. contraction) | 5/5 | $0.20 |

The judge rubric specifically penalizes paraphrase in place of verbatim quotes and rewards cross-company patterns over per-company lists.

## Usage

```bash
# Interactive chatbox
python cli.py

# Run evals
python evals.py --hybrid --quiet

# Re-extract summaries (one-time setup, ~$4 for all 32)
python extract.py
```

## Cost reference

| Operation | Cost |
|---|---|
| Extract all 32 summaries (one-time) | ~$4.10 |
| Broad trend query (hybrid) | $0.10-0.20 |
| Targeted single-company query (hybrid) | $0.04-0.08 |
| Full eval suite (7 TCs, hybrid) | ~$1.50 |

## Setup

```bash
pip install anthropic python-dotenv mcp
```

Create `.env`:
```
ANTHROPIC_API_KEY=your_key_here
```

Add transcript `.txt` files to `transcripts/`, then run `python extract.py` to generate summaries.
