from __future__ import annotations

import os
import sys
import argparse
from crewai import Agent, Task, Crew, LLM
from tools import search_tickers, SimplePriceTool, SimpleNewsTool

# 1. Environment Setup for Local Run
os.environ["OPENAI_API_KEY"] = "lm-studio"

# 2. Pointing to Qwen 3.5 9B in LM Studio
# Keep the leading "openai/" prefix and verify the exact model ID in LM Studio's Developer tab.
local_llm = LLM(
    model="openai/qwen/qwen3.5-9b",
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    temperature=0.2,
)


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


def _prompt_target(cli_target: float | None, interactive: bool) -> float | None:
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


def main():
    # 3. Setup Command Line Arguments
    parser = argparse.ArgumentParser(description="Single Stock AI Analyst")
    parser.add_argument(
        "company",
        nargs="*",
        help="Company name or stock ticker symbol (prompted interactively if omitted)",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=None,
        help="Optional target price to evaluate",
    )
    args = parser.parse_args()

    initial_query = " ".join(args.company).strip() if args.company else ""
    interactive = not bool(initial_query)

    try:
        ticker, company_name = _select_company(initial_query)
        print(f"\n✅ Selected: {company_name} ({ticker})")
        target = _prompt_target(args.target, interactive)
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        sys.exit(0)

    # 4. Define the Analyst Agent
    analyst = Agent(
        role="Stock Market Analyst",
        goal=(
            "Provide a concise, bullet-point swing-trading verdict for "
            "{company_name} ({ticker}) grounded in live price data, technical levels, and news."
        ),
        backstory=(
            "You are a disciplined technical swing trader. You focus on current "
            "price vs. moving averages, 3-month support/resistance levels, RSI, "
            "volume confirmation, and short-term news catalysts."
        ),
        tools=[SimplePriceTool(), SimpleNewsTool()],
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
        max_iter=4,
    )

    # 5. Build Task (with or without a target price)
    if target is not None:
        step_4 = (
            f"STEP 4: Evaluate whether {{company_name}} ({{ticker}}) can realistically "
            f"reach {target} based on the distance from LTP, 3-month resistance, "
            "20/50 SMA, RSI, volume, and news."
        )
        expected_output = (
            "Return ONLY 5 short bullet points using this exact structure (no intro or outro text):\n"
            "- Price & Target Gap: <LTP and % move needed to hit target>\n"
            "- Moving Averages: <position vs 20-day and 50-day SMA>\n"
            "- Momentum & Volume: <14-day RSI and volume vs 20-day avg>\n"
            "- Key Levels & News: <3-month support/resistance and brief news takeaway>\n"
            f"- Verdict for {target}: <Low / Moderate / High + % range and 1-line reason>"
        )
        target_label = f" (Target: {target})"
    else:
        step_4 = (
            "STEP 4: Assess the short-term swing-trading setup for {company_name} ({ticker}) "
            "based on LTP vs. 3-month support/resistance, 20/50 SMA, RSI, volume, and news."
        )
        expected_output = (
            "Return ONLY 5 short bullet points using this exact structure (no intro or outro text):\n"
            "- Current Price: <LTP>\n"
            "- Moving Averages: <position vs 20-day and 50-day SMA>\n"
            "- Momentum & Volume: <14-day RSI and volume vs 20-day avg>\n"
            "- Key Levels & News: <3-month support/resistance and brief news takeaway>\n"
            "- Swing Bias: <Bullish / Neutral / Bearish + nearest level to watch>"
        )
        target_label = ""

    analysis_task = Task(
        description=(
            "STEP 1: Call the get_price tool once for {ticker} to get LTP and technical levels.\n"
            "STEP 2: Call the get_news tool once for {ticker} to get recent headlines.\n"
            "STEP 3: If either tool fails or returns an error, do NOT retry it; "
            "proceed with the data you already have.\n"
            f"{step_4}"
        ),
        expected_output=expected_output,
        agent=analyst,
    )

    # 6. Assemble and Kickoff
    crew = Crew(
        agents=[analyst],
        tasks=[analysis_task],
        verbose=True,
    )

    print(
        f"\n📈 ANALYSING: {company_name} ({ticker}){target_label} ... "
        "waiting for Qwen 3.5 9B."
    )
    result = crew.kickoff(
        inputs={"ticker": ticker, "company_name": company_name}
    )

    print("\n" + "=" * 35)
    print(f"FINAL VERDICT FOR {company_name} ({ticker})")
    print("=" * 35)
    print(result)

### if __name__ == "__main__":
###    main()
