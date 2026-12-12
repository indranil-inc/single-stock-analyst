import argparse
import logging
import os
import re
import sys
from typing import Any, Optional, Tuple

from pydantic import BaseModel
from crewai import Agent, Crew, LLM, Process, Task, TaskOutput
from crewai.flow.flow import Flow, listen, router, start

from tools import SimpleNewsTool, SimplePriceTool, search_tickers

# Silence the harmless yfinance DNS cookie/crumb warning without editing tools.py
logging.getLogger("yfinance").setLevel(logging.ERROR)

# 1. Environment & Local LM Studio LLM Setup
os.environ["OPENAI_API_KEY"] = "lm-studio"

local_llm = LLM(
    model="openai/qwen/qwen3.5-9b",
    base_url="http://127.0.0.1:1234/v1",
    api_key="lm-studio",
    temperature=0.2,
)


# 2. Typed Flow State (shared across every Flow step)
class StockState(BaseModel):
    initial_query: str = ""
    cli_target: Optional[float] = None
    interactive: bool = True

    ticker: str = ""
    company_name: str = ""
    target_price: Optional[float] = None

    currency: str = "INR"
    ltp: Optional[float] = None
    target_gap_pct: Optional[float] = None
    resistance_gap_pct: Optional[float] = None
    sma20_gap_pct: Optional[float] = None
    sma50_gap_pct: Optional[float] = None

    price_report: str = ""
    computed_metrics: str = ""
    news_report: str = ""
    has_news: bool = False
    route_taken: str = ""
    final_verdict: str = ""


# 3. Interactive Prompt Helpers
def _select_company(initial_query: str) -> tuple[str, str]:
    query = initial_query.strip()

    while True:
        while not query:
            query = input("Enter company name or ticker: ").strip()

        matches = search_tickers(query)

        if not matches:
            print(f"\nNo matches found for '{query}'.")
            retry = input(
                "Enter a different name/ticker (or press Enter to use as-is): "
            ).strip()
            if not retry:
                sym = query.upper()
                return sym, sym
            query = retry
            continue

        if len(matches) == 1:
            pick = matches[0]
            return pick["symbol"], pick["name"]

        print(f"\nMultiple matches found for '{query}':")
        for idx, item in enumerate(matches, start=1):
            print(
                f"  {idx}. {item['symbol']:<16} | {item['name']} ({item['exchange']})"
            )

        while True:
            choice = (
                input(
                    f"\nSelect [1-{len(matches)}] (Enter = 1, 'r' = search again): "
                )
                .strip()
                .lower()
            )

            if choice == "":
                pick = matches[0]
                return pick["symbol"], pick["name"]
            if choice == "r":
                query = ""
                break
            if choice.isdigit() and 1 <= int(choice) <= len(matches):
                pick = matches[int(choice) - 1]
                return pick["symbol"], pick["name"]

            print(
                f"Invalid choice. Enter a number from 1 to {len(matches)}, or 'r'."
            )


def _prompt_target(cli_target: Optional[float], interactive: bool) -> Optional[float]:
    if cli_target is not None or not interactive:
        return cli_target

    while True:
        raw = input(
            "Enter target price (optional — press Enter to skip): "
        ).strip()
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            print("Please enter a valid number or press Enter to skip.")


# 4. Deterministic Helpers (Exact Math + Output Guardrail)
def _parse_and_compute_metrics(
    price_report: str, target_price: Optional[float]
) -> dict[str, Any]:
    """Parse SimplePriceTool output and compute exact % distances in Python."""
    metrics: dict[str, Any] = {
        "currency": "INR",
        "ltp": None,
        "target_gap_pct": None,
        "resistance_gap_pct": None,
        "sma20_gap_pct": None,
        "sma50_gap_pct": None,
        "summary_lines": [],
    }

    ltp_match = re.search(
        r"Current Price \(LTP\):\s*(\S+)\s+([\d.]+)", price_report
    )
    if not ltp_match:
        return metrics

    currency = ltp_match.group(1)
    ltp = float(ltp_match.group(2))
    metrics["currency"] = currency
    metrics["ltp"] = ltp

    lines: list[str] = []

    if target_price is not None and ltp > 0:
        gap = ((target_price - ltp) / ltp) * 100.0
        metrics["target_gap_pct"] = round(gap, 2)
        lines.append(
            f"Target Price: {currency} {target_price:.2f} "
            f"(Exact Move Needed: {gap:+.2f}%)"
        )

    range_match = re.search(
        r"Low\s+\S+\s+([\d.]+)\s*\|\s*High \(Resistance\)\s+\S+\s+([\d.]+)",
        price_report,
    )
    if range_match and ltp > 0:
        low_3m = float(range_match.group(1))
        high_3m = float(range_match.group(2))
        res_gap = ((high_3m - ltp) / ltp) * 100.0
        sup_gap = ((low_3m - ltp) / ltp) * 100.0
        metrics["resistance_gap_pct"] = round(res_gap, 2)
        lines.append(
            f"Distance to 3-Month High (Resistance): {res_gap:+.2f}% | "
            f"Distance to 3-Month Low (Support): {sup_gap:+.2f}%"
        )

    sma20_match = re.search(r"20-Day SMA:\s*\S+\s+([\d.]+)", price_report)
    if sma20_match:
        sma20 = float(sma20_match.group(1))
        if sma20 > 0:
            sma20_gap = ((ltp - sma20) / sma20) * 100.0
            metrics["sma20_gap_pct"] = round(sma20_gap, 2)
            lines.append(f"LTP vs 20-Day SMA: {sma20_gap:+.2f}%")

    sma50_match = re.search(r"50-Day SMA:\s*\S+\s+([\d.]+)", price_report)
    if sma50_match:
        sma50 = float(sma50_match.group(1))
        if sma50 > 0:
            sma50_gap = ((ltp - sma50) / sma50) * 100.0
            metrics["sma50_gap_pct"] = round(sma50_gap, 2)
            lines.append(f"LTP vs 50-Day SMA: {sma50_gap:+.2f}%")

    metrics["summary_lines"] = lines
    return metrics


def make_verdict_guardrail(
    ltp: Optional[float],
    expected_gap: Optional[float],
):
    """Validate final verdict format and verified Python numbers before accepting."""

    def validate_verdict(result: TaskOutput) -> Tuple[bool, Any]:
        raw = result.raw.strip()
        bullets = [
            line.strip()
            for line in raw.splitlines()
            if line.strip().startswith("- ")
        ]

        if len(bullets) != 5:
            return (
                False,
                f"Return ONLY 5 bullet points, each starting with '- '. "
                f"Found {len(bullets)} bullets. Remove any intro or outro lines.",
            )

        cleaned = "\n".join(bullets)

        if ltp is not None and f"{ltp:.2f}" not in cleaned:
            return (
                False,
                f"Include the exact current price '{ltp:.2f}' in bullet 1 without rounding.",
            )

        if expected_gap is not None:
            gap_str = f"{expected_gap:+.2f}%"
            if gap_str not in cleaned:
                return (
                    False,
                    f"Include the exact pre-calculated target gap '{gap_str}' verbatim "
                    "in bullet 1. Do NOT recalculate percentages yourself.",
                )

        return (True, cleaned)

    return validate_verdict


# 5. CrewAI Flow (Step 1: Company Prompt -> Step 2: Fetch -> Step 3: Route -> Step 4: Crew)
class StockAnalysisFlow(Flow[StockState]):

    @start()
    def select_company_and_target(self):
        """Step 1: Prompt for company name/ticker and optional target price."""
        ticker, company_name = _select_company(self.state.initial_query)
        self.state.ticker = ticker
        self.state.company_name = company_name
        print(f"\n✅ Selected: {company_name} ({ticker})")

        self.state.target_price = _prompt_target(
            self.state.cli_target, self.state.interactive
        )
        target_label = (
            f" (Target: {self.state.target_price})"
            if self.state.target_price is not None
            else ""
        )
        print(
            f"\n📈 ANALYSING: {company_name} ({ticker}){target_label} "
            "via CrewAI Flow + Qwen 3.5 9B..."
        )

    @listen(select_company_and_target)
    def fetch_market_data(self):
        """Step 2: Deterministically fetch price + news and compute exact % gaps."""
        price_tool = SimplePriceTool()
        news_tool = SimpleNewsTool()

        self.state.price_report = price_tool._run(self.state.ticker)
        self.state.news_report = news_tool._run(self.state.ticker)
        self.state.has_news = not (
            self.state.news_report.startswith("No recent news found")
            or self.state.news_report.startswith("News feed unavailable")
        )

        parsed = _parse_and_compute_metrics(
            self.state.price_report, self.state.target_price
        )
        self.state.currency = parsed["currency"]
        self.state.ltp = parsed["ltp"]
        self.state.target_gap_pct = parsed["target_gap_pct"]
        self.state.resistance_gap_pct = parsed["resistance_gap_pct"]
        self.state.sma20_gap_pct = parsed["sma20_gap_pct"]
        self.state.sma50_gap_pct = parsed["sma50_gap_pct"]
        self.state.computed_metrics = "\n".join(parsed["summary_lines"])

        print("\n--- Verified Market Snapshot (Python) ---")
        print(self.state.price_report)
        if self.state.computed_metrics:
            print(self.state.computed_metrics)
        print("Recent Headlines:")
        print(self.state.news_report)
        print("-" * 41)

    @router(fetch_market_data)
    def route_by_setup(self):
        """Step 3: Branch cleanly based on data availability and target distance."""
        if self.state.ltp is None:
            self.state.route_taken = "data_unavailable"
            return "data_unavailable"

        if (
            self.state.target_gap_pct is not None
            and abs(self.state.target_gap_pct) > 25.0
        ):
            self.state.route_taken = "stretch_target"
            return "stretch_target"

        self.state.route_taken = "standard_analysis"
        return "standard_analysis"

    @listen("data_unavailable")
    def handle_missing_data(self):
        """Fallback branch: avoid wasting LLM calls if Yahoo returned no price."""
        self.state.final_verdict = (
            f"Unable to run analysis for {self.state.company_name} "
            f"({self.state.ticker}): {self.state.price_report}"
        )
        return self.state.final_verdict

    @listen("stretch_target")
    def run_stretch_target_review(self):
        """Lightweight 1-agent branch when target is >25% away from LTP."""
        risk_officer = Agent(
            role="Swing Risk Officer",
            goal=(
                "Flag unrealistic short-term stretch targets (>25% move) "
                "using verified price levels and headlines."
            ),
            backstory=(
                "You are a blunt risk manager on an Indian equities desk. "
                "You never recalculate provided percentages and never invent news."
            ),
            llm=local_llm,
            verbose=True,
            allow_delegation=False,
            max_iter=2,
        )

        gap_str = f"{self.state.target_gap_pct:+.2f}%"
        review_task = Task(
            description=(
                f"Evaluate the stretch target of {self.state.currency} "
                f"{self.state.target_price:.2f} for {self.state.company_name} "
                f"({self.state.ticker}).\n\n"
                f"VERIFIED PRICE DATA:\n{self.state.price_report}\n"
                f"{self.state.computed_metrics}\n\n"
                f"VERIFIED NEWS HEADLINES:\n{self.state.news_report}\n\n"
                "Rules:\n"
                f"- Quote LTP '{self.state.ltp:.2f}' and exact gap '{gap_str}' verbatim.\n"
                "- Do NOT recalculate any percentages.\n"
                "- Only cite headlines shown above; if none, explicitly state no recent headlines."
            ),
            expected_output=(
                "Return ONLY 5 short bullet points starting with '- ':\n"
                f"- Price & Target Gap: <LTP {self.state.ltp:.2f} and exact {gap_str} stretch move>\n"
                "- Moving Averages: <position vs 20-day and 50-day SMA>\n"
                "- Momentum & Volume: <14-day RSI and volume vs 20-day avg>\n"
                "- Key Levels & News: <3-month support/resistance and verified headline takeaway>\n"
                f"- Verdict for {self.state.target_price}: <Stretch Target Risk — probability & 1-line reason>"
            ),
            agent=risk_officer,
            guardrail=make_verdict_guardrail(
                self.state.ltp, self.state.target_gap_pct
            ),
            guardrail_max_retries=2,
        )

        crew = Crew(
            agents=[risk_officer],
            tasks=[review_task],
            process=Process.sequential,
            verbose=True,
        )
        self.state.final_verdict = crew.kickoff().raw
        return self.state.final_verdict

    @listen("standard_analysis")
    def run_analyst_desk(self):
        """Main branch: 3-agent sequential desk with context handoffs & guardrail."""
        tech_agent = Agent(
            role="Technical Analyst",
            goal=(
                "Interpret trend, moving averages, RSI, volume, and 3-month "
                "support/resistance strictly from provided numbers."
            ),
            backstory=(
                "You are a disciplined NSE/BSE swing trader. You rely strictly on "
                "verified metrics and never invent or recalculate percentages."
            ),
            llm=local_llm,
            verbose=True,
            allow_delegation=False,
            max_iter=2,
        )

        news_agent = Agent(
            role="News & Catalyst Analyst",
            goal=(
                "Extract concrete short-term catalysts strictly from provided "
                "headlines, or explicitly report when none exist."
            ),
            backstory=(
                "You are an equity news researcher who never fabricates catalysts. "
                "If the feed is empty or unavailable, you state that plainly."
            ),
            llm=local_llm,
            verbose=True,
            allow_delegation=False,
            max_iter=2,
        )

        critic_agent = Agent(
            role="Risk Critic & Desk Lead",
            goal=(
                "Challenge optimistic assumptions from the technical and news briefs "
                "and deliver a grounded 5-bullet swing-trading verdict."
            ),
            backstory=(
                "You are a skeptical portfolio manager. Before signing off on any "
                "target, you check overhead resistance, weak volume, and missing catalysts."
            ),
            llm=local_llm,
            verbose=True,
            allow_delegation=False,
            max_iter=2,
        )

        tech_task = Task(
            description=(
                f"Analyze the verified technical snapshot for {self.state.company_name} "
                f"({self.state.ticker}):\n\n"
                f"{self.state.price_report}\n"
                f"{self.state.computed_metrics}\n\n"
                "Do not recalculate any numbers. Highlight trend strength, momentum/volume "
                "confirmation, and overhead resistance or nearby support."
            ),
            expected_output=(
                "3 concise bullet points covering: (1) Trend vs 20/50 SMA, "
                "(2) RSI & Volume confirmation, (3) 3-month resistance/support risk."
            ),
            agent=tech_agent,
        )

        news_task = Task(
            description=(
                f"Review ONLY these verified headlines for {self.state.company_name} "
                f"({self.state.ticker}):\n\n"
                f"{self.state.news_report}\n\n"
                "If no headlines are listed or the feed was unavailable, state "
                "'No actionable recent headlines available' and do NOT speculate about fundamentals."
            ),
            expected_output=(
                "2 concise bullet points summarizing the verified headlines and "
                "whether they act as a bullish, bearish, or neutral short-term catalyst."
            ),
            agent=news_agent,
        )

        if self.state.target_price is not None and self.state.target_gap_pct is not None:
            gap_str = f"{self.state.target_gap_pct:+.2f}%"
            target_instruction = (
                f"Evaluate whether {self.state.company_name} ({self.state.ticker}) can "
                f"realistically reach {self.state.currency} {self.state.target_price:.2f} "
                f"in a short-term swing.\n"
                f"MANDATORY VERBATIM VALUES: LTP = {self.state.ltp:.2f}, "
                f"Target Gap = {gap_str}. Do NOT recalculate them."
            )
            verdict_format = (
                "Return ONLY 5 short bullet points using this exact structure "
                "(no intro, no outro, no extra text):\n"
                f"- Price & Target Gap: <state LTP {self.state.ltp:.2f}, exact {gap_str} move to {self.state.target_price}, and nearest resistance>\n"
                "- Moving Averages: <position vs 20-day and 50-day SMA>\n"
                "- Momentum & Volume: <14-day RSI and volume vs 20-day avg>\n"
                "- Key Levels & News: <3-month support/resistance and verified headline takeaway>\n"
                f"- Verdict for {self.state.target_price}: <Low / Moderate / High + % probability and 1-line risk-aware reason>"
            )
        else:
            target_instruction = (
                f"Synthesize the short-term swing-trading setup for "
                f"{self.state.company_name} ({self.state.ticker}).\n"
                f"MANDATORY VERBATIM VALUE: LTP = {self.state.ltp:.2f}."
            )
            verdict_format = (
                "Return ONLY 5 short bullet points using this exact structure "
                "(no intro, no outro, no extra text):\n"
                f"- Current Price: <LTP {self.state.ltp:.2f} and distance to 3-month high/low>\n"
                "- Moving Averages: <position vs 20-day and 50-day SMA>\n"
                "- Momentum & Volume: <14-day RSI and volume vs 20-day avg>\n"
                "- Key Levels & News: <3-month support/resistance and verified headline takeaway>\n"
                "- Swing Bias: <Bullish / Neutral / Bearish + nearest level to watch>"
            )

        verdict_task = Task(
            description=(
                f"{target_instruction}\n\n"
                "Critically weigh the Technical Analyst and News Analyst briefs from context. "
                "Call out weak volume (<1.0x), overhead resistance, or lack of news catalysts "
                "before assigning your final verdict."
            ),
            expected_output=verdict_format,
            agent=critic_agent,
            context=[tech_task, news_task],
            guardrail=make_verdict_guardrail(
                self.state.ltp, self.state.target_gap_pct
            ),
            guardrail_max_retries=2,
        )

        crew = Crew(
            agents=[tech_agent, news_agent, critic_agent],
            tasks=[tech_task, news_task, verdict_task],
            process=Process.sequential,
            verbose=True,
        )
        self.state.final_verdict = crew.kickoff().raw
        return self.state.final_verdict


def main():
    parser = argparse.ArgumentParser(
        description="Single Stock AI Analyst (CrewAI Flow + 3-Agent Desk)"
    )
    parser.add_argument(
        "company",
        nargs="*",
        help="Optional company name or ticker (prompted in Step 1 if omitted)",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=None,
        help="Optional target price to evaluate",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate single_stock_analyst_flow.html graph before running",
    )
    args = parser.parse_args()

    if args.plot:
        StockAnalysisFlow().plot("single_stock_analyst_flow")
        print("🗺️  Saved flow diagram to single_stock_analyst_flow.html")

    initial_query = " ".join(args.company).strip() if args.company else ""
    interactive = not bool(initial_query)

    flow = StockAnalysisFlow()
    try:
        result = flow.kickoff(
            inputs={
                "initial_query": initial_query,
                "cli_target": args.target,
                "interactive": interactive,
            }
        )
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(0)

    print("\n" + "=" * 45)
    print(f"FINAL VERDICT FOR {flow.state.company_name} ({flow.state.ticker})")
    print(f"Flow Route: {flow.state.route_taken} | State ID: {flow.state.id}")
    print("=" * 45)
    print(result)


if __name__ == "__main__":
    main()