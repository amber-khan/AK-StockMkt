import os
import sys

# Force UTF-8 output on Windows terminals
os.environ.setdefault("PYTHONUTF8", "1")

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console(force_terminal=True, legacy_windows=False)

STOCKS = {
    "AMZN": ("Amazon", "NASDAQ"),
    "MSFT": ("Microsoft", "NASDAQ"),
    "SNOW": ("Snowflake", "NYSE"),
}

TRADING_DAYS = 10  # ~2 calendar weeks of trading days


def fetch_stock_data(ticker: str) -> pd.DataFrame:
    end = datetime.now()
    # Fetch extra buffer to account for weekends/holidays
    start = end - timedelta(days=30)
    stock = yf.Ticker(ticker)
    df = stock.history(start=start, end=end)
    df.index = df.index.tz_localize(None)
    return df.tail(TRADING_DAYS)


def predict_next_days(df: pd.DataFrame, days: int = 2) -> list[dict]:
    closes = df["Close"].values
    x = np.arange(len(closes))
    coeffs = np.polyfit(x, closes, 1)

    last_date = df.index[-1].date()
    predictions = []
    pred_idx = len(closes)
    candidate = last_date + timedelta(days=1)

    while len(predictions) < days:
        if candidate.weekday() < 5:  # skip weekends
            pred_price = coeffs[0] * pred_idx + coeffs[1]
            trend = "up" if coeffs[0] >= 0 else "down"
            predictions.append({"date": candidate, "price": pred_price, "trend": trend})
            pred_idx += 1
        candidate += timedelta(days=1)

    return predictions


def build_history_table(ticker: str, name: str, exchange: str, df: pd.DataFrame) -> Table:
    table = Table(
        title=f"[bold cyan]{name}[/bold cyan]  [white]({ticker})[/white]  [dim]{exchange}[/dim]",
        box=box.ROUNDED,
        header_style="bold white on navy_blue",
        show_lines=False,
        expand=False,
    )
    table.add_column("Date", style="dim", width=12)
    table.add_column("Open", justify="right", width=10)
    table.add_column("High", justify="right", width=10)
    table.add_column("Low", justify="right", width=10)
    table.add_column("Close", justify="right", width=10)
    table.add_column("Change", justify="right", width=10)
    table.add_column("Volume", justify="right", width=14)

    period_high = df["High"].max()
    period_low = df["Low"].min()
    prev_close = None

    for date, row in df.iterrows():
        date_str = date.strftime("%b %d")

        # High: bright green for period high, green otherwise
        if row["High"] == period_high:
            high_text = Text(f"${row['High']:.2f}", style="bold bright_green")
        else:
            high_text = Text(f"${row['High']:.2f}", style="green")

        # Low: bright red for period low, red otherwise
        if row["Low"] == period_low:
            low_text = Text(f"${row['Low']:.2f}", style="bold bright_red")
        else:
            low_text = Text(f"${row['Low']:.2f}", style="red")

        # Daily change vs previous close
        if prev_close is not None:
            change = row["Close"] - prev_close
            change_pct = (change / prev_close) * 100
            change_str = f"{change_pct:+.2f}%"
            change_text = Text(change_str, style="green" if change >= 0 else "red")
        else:
            change_text = Text("-", style="dim")

        table.add_row(
            date_str,
            f"${row['Open']:.2f}",
            high_text,
            low_text,
            f"${row['Close']:.2f}",
            change_text,
            f"{int(row['Volume']):,}",
        )
        prev_close = row["Close"]

    return table


def build_prediction_table(predictions: list[dict], current_price: float) -> Table:
    table = Table(
        box=box.SIMPLE,
        header_style="bold yellow",
        show_header=True,
        expand=False,
    )
    table.add_column("Date", width=14)
    table.add_column("Predicted Close", justify="right", width=16)
    table.add_column("vs Today", justify="right", width=12)
    table.add_column("Outlook", justify="center", width=10)

    prev = current_price
    for pred in predictions:
        change = pred["price"] - prev
        change_pct = (change / prev) * 100
        is_up = change >= 0
        outlook = Text("(+) Up" if is_up else "(-) Dn", style="green" if is_up else "red")
        table.add_row(
            pred["date"].strftime("%b %d, %Y"),
            f"${pred['price']:.2f}",
            Text(f"{change_pct:+.2f}%", style="green" if is_up else "red"),
            outlook,
        )
        prev = pred["price"]

    return table


def build_summary(ticker: str, df: pd.DataFrame) -> str:
    period_high = df["High"].max()
    period_low = df["Low"].min()
    first_close = df["Close"].iloc[0]
    last_close = df["Close"].iloc[-1]
    total_change = last_close - first_close
    total_pct = (total_change / first_close) * 100
    avg_vol = df["Volume"].mean()
    style = "green" if total_change >= 0 else "red"
    return (
        f"  2-wk range: [green]H ${period_high:.2f}[/green] / [red]L ${period_low:.2f}[/red]"
        f"   Period return: [{style}]{total_pct:+.2f}%[/{style}]"
        f"   Avg volume: {avg_vol:,.0f}"
    )


def main():
    console.print()
    console.print(
        Panel.fit(
            "[bold cyan]Stock Market Tracker[/bold cyan]\n"
            f"[dim]Last 2 Weeks + 2-Day Prediction  |  {datetime.now().strftime('%B %d, %Y')}[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )

    for ticker, (name, exchange) in STOCKS.items():
        console.print(f"\n[dim]Fetching {ticker}...[/dim]", end="")
        try:
            df = fetch_stock_data(ticker)
            if df.empty:
                console.print(f" [red]no data available[/red]")
                continue
            console.print(" [green]done[/green]")

            history_table = build_history_table(ticker, name, exchange, df)
            console.print(history_table)
            console.print(build_summary(ticker, df))

            current_price = df["Close"].iloc[-1]
            predictions = predict_next_days(df)
            pred_table = build_prediction_table(predictions, current_price)

            console.print(
                Panel(
                    pred_table,
                    title=f"[bold yellow]2-Day Forecast — {name}[/bold yellow]",
                    subtitle="[dim]Linear regression on 10-day close prices[/dim]",
                    border_style="yellow",
                    padding=(0, 1),
                )
            )

        except Exception as exc:
            console.print(f" [bold red]error: {exc}[/bold red]")
            raise

    console.print(
        "\n[dim italic]Predictions use linear regression on recent closing prices. "
        "Not financial advice.[/dim italic]\n"
    )


if __name__ == "__main__":
    main()
