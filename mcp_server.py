import os
from mcp.server.fastmcp import FastMCP

TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "transcripts")
SUMMARIES_DIR = os.path.join(os.path.dirname(__file__), "summaries")

mcp = FastMCP("earnings-call-analyzer")


def set_transcripts_dir(path: str) -> None:
    """Override the transcript directory. Call this before any tool functions are called."""
    global TRANSCRIPTS_DIR
    TRANSCRIPTS_DIR = os.path.join(os.path.dirname(__file__), path)


@mcp.tool()
def list_transcripts() -> str:
    """List all available earnings call transcripts."""
    files = sorted(f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt"))
    if not files:
        return "No transcripts found in the transcripts/ directory."
    return "\n".join(files)


@mcp.tool()
def read_transcript(filename: str) -> str:
    """Read the full content of an earnings call transcript."""
    filepath = os.path.join(TRANSCRIPTS_DIR, filename)
    if not os.path.exists(filepath):
        return f"File not found: {filename}"
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


@mcp.tool()
def search_transcript(filename: str, query: str) -> str:
    """Search for specific content within a transcript. Returns up to 20 matching lines with context."""
    filepath = os.path.join(TRANSCRIPTS_DIR, filename)
    if not os.path.exists(filepath):
        return f"File not found: {filename}"
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    query_lower = query.lower()
    matches = []
    for i, line in enumerate(lines):
        if query_lower in line.lower():
            start = max(0, i - 1)
            end = min(len(lines), i + 2)
            context = "".join(lines[start:end]).strip()
            matches.append(f"[Line {i + 1}] {context}")
    if not matches:
        return f"No matches found for '{query}' in {filename}."
    return f"Found {len(matches)} match(es) for '{query}':\n\n" + "\n\n---\n\n".join(matches[:20])


@mcp.tool()
def search_all_transcripts(query: str) -> str:
    """Search for a term across ALL transcripts at once. Returns matches grouped by file with up to 5 matches per file. Use this before read_transcript to discover which files are relevant."""
    files = sorted(f for f in os.listdir(TRANSCRIPTS_DIR) if f.endswith(".txt"))
    if not files:
        return "No transcripts found."
    query_lower = query.lower()
    results = []
    total = 0
    for filename in files:
        filepath = os.path.join(TRANSCRIPTS_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
        matches = []
        for i, line in enumerate(lines):
            if query_lower in line.lower():
                start = max(0, i - 1)
                end = min(len(lines), i + 2)
                context = "".join(lines[start:end]).strip()
                matches.append(f"  [Line {i + 1}] {context[:200]}")
                if len(matches) >= 5:
                    break
        if matches:
            results.append(f"{filename}:\n" + "\n".join(matches))
            total += len(matches)
    if not results:
        return f"No matches found for '{query}' across any transcript."
    return f"Found matches in {len(results)} file(s) for '{query}':\n\n" + "\n\n".join(results)


@mcp.tool()
def list_summaries() -> str:
    """List all available structured intelligence summaries (pre-extracted from transcripts)."""
    if not os.path.exists(SUMMARIES_DIR):
        return "No summaries directory found. Run extract.py first."
    files = sorted(f for f in os.listdir(SUMMARIES_DIR) if f.endswith("_summary.md"))
    if not files:
        return "No summaries found. Run extract.py first."
    return "\n".join(files)


@mcp.tool()
def read_summary(filename: str) -> str:
    """Read the structured intelligence summary for one transcript.
    Pass the transcript filename (e.g. msft_q3_2026.txt) or summary filename
    (e.g. msft_q3_2026_summary.md). Summaries are ~700 tokens vs ~10K for raw transcripts.
    Use this before read_transcript."""
    base = filename.replace("_summary.md", "").replace(".txt", "")
    filepath = os.path.join(SUMMARIES_DIR, f"{base}_summary.md")
    if not os.path.exists(filepath):
        return f"Summary not found for {filename}. Run extract.py to generate it."
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def _extract_section(content: str, header: str) -> str:
    """Extract content between a markdown section header and the next ### header or end."""
    start = content.find(header)
    if start == -1:
        return "(section not found)"
    start = content.find("\n", start) + 1
    next_header = content.find("\n### ", start)
    end = next_header if next_header != -1 else len(content)
    return content[start:end].strip()


def _extract_section_by_keywords(content: str, keyword: str, second_keyword: str = None) -> str:
    """Extract a ### section whose header contains keyword (and optionally second_keyword)."""
    kw = keyword.lower()
    kw2 = second_keyword.lower() if second_keyword else None
    lines = content.split("\n")
    start_line = -1
    for i, line in enumerate(lines):
        if line.startswith("### ") and kw in line.lower():
            if kw2 is None or kw2 in line.lower():
                start_line = i
                break
    if start_line == -1:
        return "(section not found)"
    end_line = len(lines)
    for i in range(start_line + 1, len(lines)):
        if lines[i].startswith("### "):
            end_line = i
            break
    return "\n".join(lines[start_line:end_line]).strip()


SECTION_ALIASES = {
    "financials":             ("Financials Cited",          None),
    "ceo_themes":             ("CEO Prepared Remarks",       None),
    "ai_signals":             ("AI Signals",                 None),
    "pricing":                ("Pricing and GTM",            None),
    "competitors_prepared":   ("Competitor Mentions",        "Prepared Remarks"),
    "competitors_qa":         ("Competitor Mentions",        "Q&A"),
    "capital_allocation":     ("Capital Allocation",         None),
    "qa_data":                ("Data Points Not in",         None),
    "ceo_tone":               ("CEO Tone",                   None),
    "demand":                 ("Demand and Customer",        None),
    "budget":                 ("Budget Environment",         None),
    "deal_cycle":             ("Deal Cycle",                 None),
    "competitive_positioning":("Competitive Positioning",    None),
    "management_confidence":  ("Management Confidence",      None),
    "absences":               ("Notable Absences",           None),
    "narrative_shift":        ("Narrative Shift",            None),
    "market_signal":          ("Overall Market Signal",      None),
    "verbatim_quotes":        ("Verbatim Quotes",            None),
}


@mcp.tool()
def read_market_signals() -> str:
    """Read the Overall Market Signal from all 32 summaries at once (~6K tokens total).
    Each signal is a 2-3 sentence analyst interpretation of what that transcript reveals
    about broader market conditions. Use this as the entry point for market trend questions,
    then call read_summary for companies that need deeper investigation."""
    if not os.path.exists(SUMMARIES_DIR):
        return "No summaries directory found. Run extract.py first."
    files = sorted(f for f in os.listdir(SUMMARIES_DIR) if f.endswith("_summary.md"))
    if not files:
        return "No summaries found. Run extract.py first."
    parts = []
    for filename in files:
        filepath = os.path.join(SUMMARIES_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        signal = _extract_section(content, "### Overall Market Signal")
        label = filename.replace("_summary.md", "").upper()
        parts.append(f"**{label}**\n{signal.strip()}")
    return "\n\n---\n\n".join(parts)


@mcp.tool()
def read_section_across_all(section: str) -> str:
    """Read one named section from all 32 summaries at once, with full supporting evidence.

    Use this instead of read_market_signals when you need actual evidence (verbatim quotes,
    metrics, signals) rather than a synthesized conclusion. Each section stays well under
    the context limit even across all 32 companies.

    Valid section names and approximate total tokens across all 32 files:
      financials             ~9K   — revenue, margins, guidance with verbatim evidence
      ceo_themes             ~32K  — all meaningful CEO prepared-remarks themes
      ai_signals             ~44K  — AI mentions with verbatim quotes (OBSERVED)
      pricing                ~11K  — pricing and GTM changes
      competitors_prepared   ~3K   — competitor mentions in prepared remarks
      competitors_qa         ~5K   — competitor mentions in Q&A
      capital_allocation     ~11K  — buybacks, dividends, capex signals
      qa_data                ~31K  — key Q&A data points not in prepared remarks
      ceo_tone               ~10K  — CEO tone interpretation with supporting signals
      demand                 ~9K   — demand and customer sentiment (INTERPRETED)
      budget                 ~9K   — budget environment signals
      deal_cycle             ~10K  — deal cycle direction
      competitive_positioning ~9K  — competitive positioning interpretation
      management_confidence  ~13K  — management confidence under Q&A pressure
      absences               ~13K  — notable topics NOT discussed
      narrative_shift        ~11K  — shift in narrative vs prior quarter
      market_signal          ~16K  — overall market signal (same as read_market_signals)
      verbatim_quotes        ~10K  — curated top quotes per company
    """
    if not os.path.exists(SUMMARIES_DIR):
        return "No summaries directory found. Run extract.py first."
    files = sorted(f for f in os.listdir(SUMMARIES_DIR) if f.endswith("_summary.md"))
    if not files:
        return "No summaries found. Run extract.py first."

    alias = section.strip().lower()
    if alias not in SECTION_ALIASES:
        valid = ", ".join(sorted(SECTION_ALIASES.keys()))
        return f"Unknown section '{section}'. Valid names: {valid}"

    kw, kw2 = SECTION_ALIASES[alias]
    parts = []
    missing = []
    for filename in files:
        filepath = os.path.join(SUMMARIES_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        extracted = _extract_section_by_keywords(content, kw, kw2)
        label = filename.replace("_summary.md", "").upper()
        if extracted == "(section not found)":
            missing.append(label)
        else:
            parts.append(f"**{label}**\n{extracted}")

    result = "\n\n---\n\n".join(parts)
    if missing:
        result += f"\n\n(Section not found in: {', '.join(missing)})"
    return result


@mcp.tool()
def search_summaries(query: str) -> str:
    """Search for a term across all structured summaries. More reliable than searching
    raw transcripts because summaries use consistent field labels (e.g. 'Budget Environment',
    'Competitive Positioning'). Returns matches grouped by file."""
    if not os.path.exists(SUMMARIES_DIR):
        return "No summaries directory found."
    files = sorted(f for f in os.listdir(SUMMARIES_DIR) if f.endswith("_summary.md"))
    query_lower = query.lower()
    results = []
    for filename in files:
        filepath = os.path.join(SUMMARIES_DIR, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()
        matches = []
        for i, line in enumerate(lines):
            if query_lower in line.lower():
                start = max(0, i - 1)
                end = min(len(lines), i + 2)
                context = "".join(lines[start:end]).strip()
                matches.append(f"  [Line {i + 1}] {context[:200]}")
                if len(matches) >= 5:
                    break
        if matches:
            results.append(f"{filename}:\n" + "\n".join(matches))
    if not results:
        return f"No matches found for '{query}' across any summary."
    return f"Found matches in {len(results)} summary file(s) for '{query}':\n\n" + "\n\n".join(results)


if __name__ == "__main__":
    mcp.run()
