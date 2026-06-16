"""
Agentic workflow: Claude autonomously decides which transcripts to read
and what to search for in order to answer a competitive intelligence question.
"""

import os
import json
import anthropic
from dotenv import load_dotenv
from mcp_server import (
    list_transcripts, read_transcript, search_transcript, search_all_transcripts,
    list_summaries, read_summary, read_market_signals, read_section_across_all,
    search_summaries,
)

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

PRICING = {
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 0.25, "output": 1.25},
}

TOOLS = [
    {
        "name": "list_summaries",
        "description": "List all available structured intelligence summaries. Call this first to see what companies and quarters are available.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_market_signals",
        "description": "Read the Overall Market Signal from all 32 summaries (~6K tokens). Each signal is a 2-3 sentence interpreted conclusion per transcript. Use this for a fast cross-company overview. For actual evidence (verbatim quotes, metrics), use read_section_across_all instead.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "read_section_across_all",
        "description": (
            "Read one named section from all 32 summaries at once, with full supporting evidence "
            "(verbatim quotes, metrics, signals). Use this for broad trend questions where you "
            "need real evidence, not a synthesized conclusion.\n\n"
            "Valid sections (approximate total tokens across 32 files):\n"
            "  financials (~9K), ceo_themes (~32K), ai_signals (~44K), pricing (~11K),\n"
            "  competitors_prepared (~3K), competitors_qa (~5K), capital_allocation (~11K),\n"
            "  qa_data (~31K), ceo_tone (~10K), demand (~9K), budget (~9K),\n"
            "  deal_cycle (~10K), competitive_positioning (~9K), management_confidence (~13K),\n"
            "  absences (~13K), narrative_shift (~11K), market_signal (~16K), verbatim_quotes (~10K)\n\n"
            "Examples: 'ai_signals' for AI revenue/product questions, 'demand' + 'budget' for "
            "macro questions, 'competitive_positioning' for competitive dynamics."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "section": {
                    "type": "string",
                    "description": "Section name (e.g. 'ai_signals', 'financials', 'demand')",
                }
            },
            "required": ["section"],
        },
    },
    {
        "name": "read_summary",
        "description": "Read the structured intelligence summary for one company/quarter. Pass the transcript filename (e.g. msft_q3_2026.txt). Use this for targeted single-company questions before deciding if you need the full transcript.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Transcript filename (e.g. msft_q3_2026.txt) or summary filename (e.g. msft_q3_2026_summary.md)"}
            },
            "required": ["filename"],
        },
    },
    {
        "name": "search_summaries",
        "description": "Search for a term across all structured summaries. More reliable than raw transcript search because summaries use consistent field labels. Use to find which companies mentioned a specific topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Term or phrase to search for across all summaries"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_transcript",
        "description": "Read the full raw transcript (~10K tokens). Use ONLY when the summary lacks sufficient detail — e.g. you need a specific verbatim quote not in the summary, or granular data not captured in the structured extraction. This is 10x more expensive than read_summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "The transcript filename (e.g. msft_q3_2026.txt)"}
            },
            "required": ["filename"],
        },
    },
]


MAX_STEPS = 10


def calculate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    pricing = PRICING.get(model, PRICING["claude-sonnet-4-6"])
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000


def execute_tool(name: str, inputs: dict) -> str:
    if name == "list_summaries":
        return list_summaries()
    elif name == "read_market_signals":
        return read_market_signals()
    elif name == "read_section_across_all":
        return read_section_across_all(inputs["section"])
    elif name == "read_summary":
        return read_summary(inputs["filename"])
    elif name == "search_summaries":
        return search_summaries(inputs["query"])
    elif name == "read_transcript":
        return read_transcript(inputs["filename"])
    elif name == "list_transcripts":
        return list_transcripts()
    elif name == "search_all_transcripts":
        return search_all_transcripts(inputs["query"])
    elif name == "search_transcript":
        return search_transcript(inputs["filename"], inputs["query"])
    return f"Unknown tool: {name}"


SYSTEM_PROMPT = (
    "You are a financial analyst assistant with access to earnings call data in two layers.\n\n"
    "LAYER 1 — Structured summaries (always start here):\n"
    "Each transcript has a pre-extracted summary with OBSERVED facts (verbatim quotes, "
    "financials, AI signals, competitor mentions) and INTERPRETED signals (CEO tone, "
    "demand sentiment, competitive positioning, overall market signal).\n\n"
    "For BROAD questions (trends, comparisons across companies):\n"
    "  - Use read_section_across_all(section) to pull one evidence-rich section from all 32\n"
    "    companies at once. Pick the section(s) most relevant to the question — e.g.\n"
    "    'ai_signals' for AI questions, 'demand' + 'budget' for macro questions,\n"
    "    'financials' for revenue questions. You can call it 2-3 times with different\n"
    "    sections if the question spans multiple topics.\n"
    "  - Use read_market_signals only when you want a fast synthesized overview (no raw\n"
    "    evidence) — e.g. to decide which companies to investigate further.\n\n"
    "For TARGETED questions (single company or specific detail):\n"
    "  - Use search_summaries to find which companies mentioned a topic.\n"
    "  - Use read_summary(filename) to read the full structured summary for that company.\n\n"
    "LAYER 2 — Raw transcripts (fallback only):\n"
    "Use read_transcript ONLY when the summary lacks a specific verbatim quote or granular "
    "data you need. Raw transcripts are 10x more expensive than summaries.\n\n"
    "Attribute every claim to a named company and quarter. When citing from the INTERPRETED "
    "section, note it is analytical assessment, not a direct quote. When citing from OBSERVED, "
    "the evidence field contains the speaker's exact words."
)


SYNTHESIS_MODEL = "claude-sonnet-4-6"

SYNTHESIS_PROMPT = (
    "Based on all the transcripts you have reviewed above, provide your final comprehensive answer "
    "to the original question. Only include specific figures, quotes, and metrics that appear "
    "verbatim or near-verbatim in the transcripts. Do not infer or extrapolate numbers not explicitly stated."
)


def run_analysis(
    question: str,
    verbose: bool = True,
    model: str = "claude-sonnet-4-6",
    hybrid: bool = False,
    stream_callback=None,
) -> dict:
    """
    Run an agentic analysis loop.

    hybrid=True: use model (default Haiku) for all tool-calling research steps,
    then hand off to SYNTHESIS_MODEL (Sonnet) for the final answer. Cuts cost
    by ~60-70% while preserving synthesis quality.

    stream_callback: optional callable that receives text chunks during synthesis.
    Only applies to the final Sonnet synthesis step in hybrid mode.

    Returns dict with answer, token counts, and cost_usd.
    """
    research_model = "claude-haiku-4-5-20251001" if hybrid else model
    messages = [{"role": "user", "content": question}]
    step = 0
    total_input = 0
    total_output = 0
    synthesis_input = 0
    synthesis_output = 0
    answer = None

    while True:
        step += 1

        if step > MAX_STEPS:
            if verbose:
                print(f"\n--- Step limit ({MAX_STEPS}) reached. Requesting final answer. ---")
            messages.append({"role": "user", "content": SYNTHESIS_PROMPT})
            synthesis_model = SYNTHESIS_MODEL if hybrid else model
            response = client.messages.create(
                model=synthesis_model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=messages,
            )
            total_input += response.usage.input_tokens
            total_output += response.usage.output_tokens
            if hybrid:
                synthesis_input += response.usage.input_tokens
                synthesis_output += response.usage.output_tokens
            for block in response.content:
                if hasattr(block, "text"):
                    answer = block.text
                    break
            if answer is None:
                answer = "Step limit reached with no text response."
            break

        response = client.messages.create(
            model=research_model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        total_input += response.usage.input_tokens
        total_output += response.usage.output_tokens

        if verbose:
            print(f"\n--- Step {step} | stop_reason: {response.stop_reason} | tokens so far: {total_input:,} in / {total_output:,} out ---")

        if response.stop_reason == "end_turn":
            if hybrid:
                # Haiku finished research — upgrade to Sonnet for final synthesis
                if verbose:
                    print(f"\n--- Haiku research complete. Handing off to {SYNTHESIS_MODEL} for synthesis. ---")
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": SYNTHESIS_PROMPT})
                if stream_callback:
                    with client.messages.stream(
                        model=SYNTHESIS_MODEL,
                        max_tokens=4096,
                        system=SYSTEM_PROMPT,
                        messages=messages,
                    ) as stream:
                        for chunk in stream.text_stream:
                            stream_callback(chunk)
                        final = stream.get_final_message()
                else:
                    final = client.messages.create(
                        model=SYNTHESIS_MODEL,
                        max_tokens=4096,
                        system=SYSTEM_PROMPT,
                        messages=messages,
                    )
                total_input += final.usage.input_tokens
                total_output += final.usage.output_tokens
                synthesis_input += final.usage.input_tokens
                synthesis_output += final.usage.output_tokens
                answer = final.content[0].text if final.content else "No text response from synthesis model."
            else:
                for block in response.content:
                    if hasattr(block, "text"):
                        answer = block.text
                        break
                if answer is None:
                    answer = "No text response produced."
            break

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                if verbose:
                    print(f"  Tool call: {block.name}({json.dumps(block.input)})")
                result = execute_tool(block.name, block.input)
                if verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"  Result preview: {preview}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

        if not tool_results:
            # stop_reason was tool_use but no tool blocks found — treat as end_turn
            for block in response.content:
                if hasattr(block, "text"):
                    answer = block.text
                    break
            if answer is None:
                answer = "No text response produced."
            break

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    effective_model = f"{research_model}+{SYNTHESIS_MODEL}" if hybrid else model
    if hybrid:
        research_in = total_input - synthesis_input
        research_out = total_output - synthesis_output
        cost = (
            calculate_cost(research_in, research_out, research_model)
            + calculate_cost(synthesis_input, synthesis_output, SYNTHESIS_MODEL)
        )
    else:
        cost = calculate_cost(total_input, total_output, model)
    if verbose:
        print(f"\n[Workflow ({effective_model}): ${cost:.4f} | {total_input:,} in / {total_output:,} out]")

    return {
        "answer": answer,
        "input_tokens": total_input,
        "output_tokens": total_output,
        "cost_usd": cost,
    }


if __name__ == "__main__":
    question = (
        "I'm a product manager evaluating the enterprise AI software market. "
        "Analyze the available earnings call transcripts and give me a synthesis of: "
        "(1) what revenue impact companies are attributing to AI, "
        "(2) how they're pricing AI features, and "
        "(3) what risks or concerns executives mention about AI adoption. "
        "Be specific with numbers and quotes where available."
    )

    print("Question:", question)
    print("\nRunning agentic analysis...\n")
    result = run_analysis(question)
    print("\n=== FINAL ANSWER ===\n")
    print(result["answer"])
