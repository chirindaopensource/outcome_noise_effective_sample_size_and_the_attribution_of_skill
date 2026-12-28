## **Usage Example**

This guide runs the end-to-end pipeline for **"Lucky or Good? Outcome Noise, Effective Sample Size, and the Attribution of Skill"** through its interface function, `run_lucky_or_good_replication`. It generates the 13 input tables synthetically, reads the study parameters from `config.yaml`, runs the study and inspects the results.

**Assumptions.**

- All the callables are defined in one Jupyter notebook, `outcome_noise_effective_sample_size_and_the_attribution_of_skill_draft.ipynb`. There is no folder of `.py` files, so nothing is imported from the project. Run every cell of the notebook first, then run the code below in new cells at its end.
- `config.yaml` is in the working directory.
- The packages in `requirements.txt` are installed. This example also uses `Faker` and `PyYAML`.

**All the data here are synthetic.** The numbers show that the pipeline works. They are not evidence about real players, funds, forecasters or executives.

### **The Interface Function**

```python
def run_lucky_or_good_replication(
    config: Dict[str, Any] = STUDY_CONFIG_REVISED,
    dataframes: Optional[Dict[str, pd.DataFrame]] = None,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    ...
```

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `config` | `Dict[str, Any]` | `STUDY_CONFIG_REVISED` | The study parameters. `config.yaml` holds the same values. |
| `dataframes` | `Dict[str, pd.DataFrame]` | `None` | The 13 input tables by name. They are required: `None` raises a `ValueError`. |
| `output_dir` | `Path` | `None` | The folder for the results. `None` means `assessments/replication` under the working directory. A string is not accepted. |

These are some of the original default values in `config`:

| Block | Values | Role |
|---|---|---|
| `detection_statistics` | `C0` = 2.5, `ALPHA` = 0.05, `POWER` = 0.80 | The constant in the detectability inequality |
| `classification_thresholds` | `D_MEDIUM` = 0.5, `D_LARGE` = 0.8 | Effect sizes that give budgets of 5.0 and 3.125 |
| `equicorrelation_model` | `RHO_VALUES_TABLE_1` = 0.0, 0.05, 0.10, 0.20 | The correlations of Table 1 |
| `domain_calibrations` | Ten records, for example `active_equity` with `snr` = 0.40 | The positions on the knowability map |

The pipeline implements the paper's detectability inequality,

$$
\mathrm{SNR}\sqrt{N_{\mathrm{eff}}}\gt\frac{2.5}{d},\qquad \mathrm{SNR}=\frac{\sigma_{\mathrm{skill}}}{\sigma},
$$

where $\sigma$ is the noise in one outcome, $\sigma_{\mathrm{skill}}$ is the spread of true skill across actors, $N_{\mathrm{eff}}$ is the effective number of independent outcomes and $d$ is the size of the skill difference to detect.

### **Step 1: Synthetic Data Generation (`dataframes`)**

The function needs 13 tables, each with the columns and types of the study's schema. Every generator below draws a true skill for each actor and then adds outcome noise, using the paper's values of $\sigma_{\mathrm{skill}}$ and $\sigma$ where it gives them.

**Methodology:**

1.  **Identifiers:** Faker supplies unique identifiers and the cities of the arenas.
2.  **Numbers:** a seeded NumPy generator supplies skill, noise and outcomes, so that a rerun gives the same tables.
3.  **Types:** each generator casts its columns to the types that Task 1 validates.

The first block holds the imports and three shared helpers.

```python
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml
from faker import Faker

# Fix one seed, so that every run of this example gives the same tables
SEED: int = 20260730
# Seed Faker, which supplies identifiers and place names
Faker.seed(SEED)
# Create the Faker generator
fake: Faker = Faker()
# Create the NumPy generator, which supplies every numeric draw
rng: np.random.Generator = np.random.default_rng(SEED)


def check_count(name: str, value: int) -> None:
    """
    Check that a sample size is a positive integer.

    Purpose:
        To stop a generator early, with a clear message, when a caller
        passes an unusable size.

    Inputs:
        name (str): The parameter name, used in the error message.
        value (int): The value to check.

    Processes:
        1.  Tests the type, rejecting booleans.
        2.  Tests that the value is at least 1.

    Outputs:
        None.

    Raises:
        TypeError: If value is not an integer.
        ValueError: If value is below 1.
    """
    # Reject anything that is not an integer; a bool is not a sample size
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    # Reject zero and negative sizes
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def make_ids(prefix: str, count: int) -> np.ndarray:
    """
    Create unique identifiers with Faker.

    Purpose:
        To give every synthetic actor a distinct, readable key.

    Inputs:
        prefix (str): The text before the number, for example "PLR".
        count (int): The number of identifiers.

    Processes:
        1.  Validates the inputs.
        2.  Draws unique six-digit suffixes.

    Outputs:
        np.ndarray: The identifiers, as an object array of strings.

    Raises:
        TypeError: If count is not an integer.
        ValueError: If prefix is empty or count is below 1.
    """
    # Require a visible prefix
    if not prefix:
        raise ValueError("prefix must not be empty")
    # Require a usable count
    check_count("count", count)
    # Draw identifiers that Faker guarantees to be unique
    values: List[str] = [
        fake.unique.numerify(f"{prefix}-%#####") for _ in range(count)]
    # Return them as an array, so that they can be repeated and indexed
    return np.array(values, dtype=object)


def apply_types(frame: pd.DataFrame, types: Dict[str, str]) -> pd.DataFrame:
    """
    Cast the named columns to the types that the study's schema requires.

    Purpose:
        To make each table match the schema that Task 1 validates.

    Inputs:
        frame (pd.DataFrame): The table to cast.
        types (Dict[str, str]): The required type of each numeric or date
            column. Text columns need no cast.

    Processes:
        1.  Checks that every named column exists.
        2.  Casts the columns on a copy.

    Outputs:
        pd.DataFrame: The table with the required types.

    Raises:
        KeyError: If a named column is missing.
        ValueError: If a column cannot be cast.
    """
    # Find columns that were named but not generated
    missing: List[str] = sorted(set(types) - set(frame.columns))
    # Stop when any is missing
    if missing:
        raise KeyError(f"columns not found: {missing}")
    # Try the cast
    try:
        # Cast all columns in one step, which returns a new table
        return frame.astype(types)
    except (TypeError, ValueError) as error:
        # Explain which types were requested
        raise ValueError(f"cannot cast to {types}: {error}") from error
```

The second block generates the three sports and games tables.

```python
def make_free_throws(players: int = 60, attempts: int = 2000) -> pd.DataFrame:
    """
    Generate free-throw attempts (df_nba_free_throws).

    Purpose:
        To supply a domain with many nearly independent outcomes.

    Inputs:
        players (int): The number of shooters.
        attempts (int): The career attempts of each shooter. The pipeline
            drops shooters with fewer than 100.

    Processes:
        1.  Draws each shooter's true success rate: mean 0.75, SD 0.10.
        2.  Draws each attempt as made (1) or missed (0).
        3.  Places five attempts in a game and 40 games in a season.

    Outputs:
        pd.DataFrame: One row per attempt.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of shooters
    check_count("players", players)
    # Validate the number of attempts
    check_count("attempts", attempts)
    # Create one identifier per shooter
    ids: np.ndarray = make_ids("PLR", players)
    # Draw true skill: p_i ~ N(0.75, 0.10^2), kept inside (0, 1)
    skill: np.ndarray = np.clip(rng.normal(0.75, 0.10, players), 0.40, 0.95)
    # Index the shooter of each row
    actor: np.ndarray = np.repeat(np.arange(players), attempts)
    # Number each shooter's attempts from zero
    order: np.ndarray = np.tile(np.arange(attempts), players)
    # Put five consecutive attempts in one game
    game: np.ndarray = order // 5
    # Put 40 consecutive games in one season, starting in 2010
    season: np.ndarray = 2010 + game // 40
    # Give each shooter a home arena in a Faker city
    arenas: np.ndarray = np.array(
        [f"{fake.city()} Arena" for _ in range(players)], dtype=object)
    # Start each season on 1 November
    opening: pd.Series = pd.to_datetime(
        pd.Series(season).astype(str) + "-11-01")
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "player_id": ids[actor],
        "season": season,
        "game_id": [f"{ids[a]}-G{g}" for a, g in zip(actor, game)],
        "attempt_date": opening + pd.to_timedelta((game % 40) * 4, "D"),
        "attempt_number": order % 5 + 1,
        "outcome": rng.random(len(actor)) < skill[actor],
        "location": arenas[actor],
        "home_away": np.where(game % 2 == 0, "home", "away"),
    })
    # Return the table with the schema's types
    return apply_types(frame, {
        "season": "int64", "attempt_date": "datetime64[ns]",
        "attempt_number": "int64", "outcome": "int64"})


def make_coach_games(coaches: int = 30, seasons: int = 5) -> pd.DataFrame:
    """
    Generate regular-season results by coach (df_nba_coach_games).

    Purpose:
        To supply a domain in which one season says little about skill.

    Inputs:
        coaches (int): The number of coaches, one per team.
        seasons (int): The seasons of each coach, with 82 games each.

    Processes:
        1.  Draws each coach's true win rate: mean 0.50, SD 0.03.
        2.  Draws each game as won (1) or lost (0).

    Outputs:
        pd.DataFrame: One row per coach and game.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of coaches
    check_count("coaches", coaches)
    # Validate the number of seasons
    check_count("seasons", seasons)
    # Compute the games of each coach: 82 per season
    games: int = seasons * 82
    # Create one identifier per coach
    ids: np.ndarray = make_ids("COA", coaches)
    # Create one identifier per team
    teams: np.ndarray = make_ids("TEA", coaches)
    # Draw true skill: p_i ~ N(0.50, 0.03^2)
    skill: np.ndarray = rng.normal(0.50, 0.03, coaches)
    # Index the coach of each row
    actor: np.ndarray = np.repeat(np.arange(coaches), games)
    # Number each coach's games from zero
    order: np.ndarray = np.tile(np.arange(games), coaches)
    # Find the season of each game, starting in 2015
    season: np.ndarray = 2015 + order // 82
    # Start each season on 20 October
    opening: pd.Series = pd.to_datetime(
        pd.Series(season).astype(str) + "-10-20")
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "coach_id": ids[actor],
        "team_id": teams[actor],
        "game_id": [f"{ids[a]}-G{g}" for a, g in zip(actor, order)],
        "season": season,
        "game_date": opening + pd.to_timedelta((order % 82) * 2, "D"),
        "outcome": rng.random(len(actor)) < skill[actor],
        "home_away": np.where(order % 2 == 0, "home", "away"),
    })
    # Return the table with the schema's types
    return apply_types(frame, {
        "season": "int64", "game_date": "datetime64[ns]",
        "outcome": "int64"})


def make_chess_games(players: int = 80, games: int = 300) -> pd.DataFrame:
    """
    Generate rated tournament games (df_chess_games).

    Purpose:
        To supply a domain with a wide spread of skill.

    Inputs:
        players (int): The number of players, at least 2.
        games (int): The games of each player.

    Processes:
        1.  Draws ratings with a mean of 1,800 and an SD of 250.
        2.  Computes the expected score with the Elo formula.
        3.  Splits the expected score into wins, draws and losses.

    Outputs:
        pd.DataFrame: One row per player and game.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is too small.
    """
    # Validate the number of players
    check_count("players", players)
    # Validate the number of games
    check_count("games", games)
    # Require at least one possible opponent
    if players < 2:
        raise ValueError("players must be at least 2")
    # Create one identifier per player
    ids: np.ndarray = make_ids("CHS", players)
    # Draw the ratings: Elo_i ~ N(1800, 250^2)
    elo: np.ndarray = rng.normal(1800.0, 250.0, players)
    # Index the player of each row
    actor: np.ndarray = np.repeat(np.arange(players), games)
    # Number each player's games from zero
    order: np.ndarray = np.tile(np.arange(games), players)
    # Shift each player by 1 to players - 1 places, so nobody meets themself
    rival: np.ndarray = (
        actor + rng.integers(1, players, len(actor))) % players
    # Elo expected score: E = 1 / (1 + 10^((R_opponent - R_player) / 400))
    expected: np.ndarray = 1.0 / (
        1.0 + 10.0 ** ((elo[rival] - elo[actor]) / 400.0))
    # Make draws likelier between even players
    draw: np.ndarray = 0.6 * np.minimum(expected, 1.0 - expected)
    # Keep the expected score unchanged: P(win) = E - P(draw) / 2
    win: np.ndarray = expected - draw / 2.0
    # Draw one uniform number per game
    chance: np.ndarray = rng.random(len(actor))
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "player_id": ids[actor],
        "game_id": [f"{ids[a]}-G{g}" for a, g in zip(actor, order)],
        "opponent_id": ids[rival],
        "game_date": pd.Timestamp("2015-01-03")
        + pd.to_timedelta(order * 10, "D"),
        "result": np.select(
            [chance < win, chance < win + draw], [1.0, 0.5], 0.0),
        "player_elo": elo[actor],
        "opponent_elo": elo[rival],
        "time_control": rng.choice(
            ["classical", "rapid", "blitz"], len(actor), p=[0.7, 0.2, 0.1]),
        "tournament_id": [f"TRN-{number // 9:04d}" for number in order],
    })
    # Return the table with the schema's types
    return apply_types(frame, {
        "game_date": "datetime64[ns]", "result": "float64",
        "player_elo": "float64", "opponent_elo": "float64"})
```

The third block generates the investment, trading and executive tables. The effects of the executive traits are assumptions of this example, because the paper gives no coefficients.

```python
def make_mutual_funds(funds: int = 200, years: int = 20) -> pd.DataFrame:
    """
    Generate annual fund returns (df_mutual_fund_returns).

    Purpose:
        To supply a noisy domain with one outcome a year.

    Inputs:
        funds (int): The number of funds, about 80 percent of them active.
        years (int): The annual returns of each fund, from 2004.

    Processes:
        1.  Draws true alpha for active funds: mean 0, SD 0.02.
        2.  Adds yearly noise: SD 0.05 for active, 0.005 for index funds.
        3.  Draws active share independently of alpha.

    Outputs:
        pd.DataFrame: One row per fund and year.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of funds
    check_count("funds", funds)
    # Validate the number of years
    check_count("years", years)
    # Create one identifier per fund
    ids: np.ndarray = make_ids("FND", funds)
    # Decide which funds are active
    active: np.ndarray = rng.random(funds) < 0.80
    # Draw true alpha: alpha_i ~ N(0, 0.02^2), and zero for index funds
    alpha: np.ndarray = np.where(active, rng.normal(0.0, 0.02, funds), 0.0)
    # Draw active share: 0.40 to 1.00 for active funds, near 0 for index funds
    share: np.ndarray = np.where(
        active, rng.uniform(0.40, 1.00, funds), rng.uniform(0.0, 0.05, funds))
    # Draw expense ratios, lower for index funds
    expense: np.ndarray = np.where(
        active, rng.uniform(0.005, 0.015, funds), 0.001)
    # Draw fund sizes in millions of USD
    assets: np.ndarray = rng.lognormal(6.0, 1.2, funds)
    # Draw one benchmark return per year
    market: np.ndarray = rng.normal(0.08, 0.16, years)
    # Index the fund of each row
    actor: np.ndarray = np.repeat(np.arange(funds), years)
    # Index the year of each row
    period: np.ndarray = np.tile(np.arange(years), funds)
    # Draw the yearly noise: e_it ~ N(0, sigma_i^2)
    noise: np.ndarray = rng.normal(0.0, np.where(active, 0.05, 0.005)[actor])
    # Assemble the table: return = benchmark + alpha + noise
    frame: pd.DataFrame = pd.DataFrame({
        "fund_id": ids[actor],
        "fiscal_year": 2004 + period,
        "annual_return": market[period] + alpha[actor] + noise,
        "benchmark_return": market[period],
        "active_share": share[actor],
        "fund_aum_usd_millions": assets[actor],
        "expense_ratio": expense[actor],
        "fund_category": np.where(active, "US Equity", "Index")[actor],
    })
    # Return the table with the schema's types
    return apply_types(frame, {"fiscal_year": "int64"})


def make_vc_investments(funds: int = 40, deals: int = 25) -> pd.DataFrame:
    """
    Generate venture investments (df_vc_investments).

    Purpose:
        To supply a heavy-tailed domain with few outcomes per partner.

    Inputs:
        funds (int): The number of funds, each with two partners.
        deals (int): The investments of each fund.

    Processes:
        1.  Draws partner skill in log-return units: mean 0, SD 0.7.
        2.  Adds Student t noise (3 degrees of freedom) with SD 1.3.

    Outputs:
        pd.DataFrame: One row per investment.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of funds
    check_count("funds", funds)
    # Validate the number of deals
    check_count("deals", deals)
    # Compute the number of rows
    rows: int = funds * deals
    # Create one identifier per fund
    ids: np.ndarray = make_ids("VCF", funds)
    # Create two partners per fund
    partners: np.ndarray = make_ids("PTR", funds * 2)
    # Draw true skill: s_i ~ N(0, 0.7^2)
    skill: np.ndarray = rng.normal(0.0, 0.7, funds * 2)
    # Index the fund of each row
    actor: np.ndarray = np.repeat(np.arange(funds), deals)
    # Assign each deal to one of the fund's two partners
    lead: np.ndarray = actor * 2 + rng.integers(0, 2, rows)
    # Scale t(3), whose variance is 3, to a standard deviation of 1.3
    noise: np.ndarray = rng.standard_t(3, rows) * 1.3 / np.sqrt(3.0)
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "fund_id": ids[actor],
        "investment_id": make_ids("INV", rows),
        "vintage_year": 2000 + actor % 18,
        "sector": rng.choice(
            ["software", "biotech", "fintech", "energy"], rows),
        "investment_stage": rng.choice(
            ["seed", "series_a", "series_b"], rows),
        "log_return": skill[lead] + noise,
        "partner_id": partners[lead],
        "investment_amount_usd_millions": rng.lognormal(1.6, 0.7, rows),
    })
    # Return the table with the schema's types
    return apply_types(frame, {"vintage_year": "int64"})


def make_ceo_tables(
    executives: int = 300,
    panel: int = 100,
    years: int = 8,
) -> Dict[str, pd.DataFrame]:
    """
    Generate the two chief-executive tables, which share their identifiers.

    Purpose:
        To supply yearly firm returns (df_ceo_firm_year) and trait
        assessments (df_ceo_trait_assessments) for the same people.

    Inputs:
        executives (int): The number of assessed executives.
        panel (int): How many of them also have a yearly return history.
        years (int): The years of that history, from 2012.

    Processes:
        1.  Draws true skill (SD 0.04) and yearly noise (SD 0.18).
        2.  Draws three standardized traits.
        3.  Makes later firm performance depend on the traits.

    Outputs:
        Dict[str, pd.DataFrame]: The two tables, by name.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1, or panel exceeds executives.
    """
    # Validate the number of executives
    check_count("executives", executives)
    # Validate the size of the panel
    check_count("panel", panel)
    # Validate the number of years
    check_count("years", years)
    # The panel is a subset of the assessed executives
    if panel > executives:
        raise ValueError("panel must not exceed executives")
    # Create one identifier per executive
    ids: np.ndarray = make_ids("CEO", executives)
    # Create one identifier per firm in the panel
    firms: np.ndarray = make_ids("FRM", panel)
    # Draw true skill: s_i ~ N(0, 0.04^2)
    skill: np.ndarray = rng.normal(0.0, 0.04, panel)
    # Index the executive of each row
    actor: np.ndarray = np.repeat(np.arange(panel), years)
    # Index the year of each row
    period: np.ndarray = np.tile(np.arange(years), panel)
    # Draw one industry return per row
    industry: np.ndarray = rng.normal(0.08, 0.12, len(actor))
    # Add skill and noise: r_it = industry_it + s_i + e_it, e ~ N(0, 0.18^2)
    returns: np.ndarray = (
        industry + skill[actor] + rng.normal(0.0, 0.18, len(actor)))
    # Assemble the yearly panel
    firm_years: pd.DataFrame = pd.DataFrame({
        "ceo_id": ids[actor],
        "firm_id": firms[actor],
        "fiscal_year": 2012 + period,
        "firm_annual_return": np.maximum(returns, -0.95),
        "industry_annual_return": industry,
        "tenure_year": period + 1,
        "ceo_start_date": pd.Timestamp("2011-07-01"),
        "strategic_decision_count": rng.integers(1, 4, len(actor)),
    })
    # Draw the three standardized traits
    traits: np.ndarray = rng.normal(0.0, 1.0, (executives, 3))
    # Assumed effects of the traits; the paper gives no coefficients
    effects: np.ndarray = np.array([0.06, 0.04, 0.05])
    # Assemble the trait table: performance = traits x effects + noise
    trait_table: pd.DataFrame = pd.DataFrame({
        "ceo_id": ids,
        "trait_execution": traits[:, 0],
        "trait_persistence": traits[:, 1],
        "trait_analytical": traits[:, 2],
        "firm_future_performance": traits @ effects
        + rng.normal(0.0, 0.10, executives),
    })
    # Return both tables, the panel with the schema's types
    return {
        "df_ceo_firm_year": apply_types(firm_years, {
            "fiscal_year": "int64", "tenure_year": "int64",
            "ceo_start_date": "datetime64[ns]",
            "strategic_decision_count": "int64"}),
        "df_ceo_trait_assessments": trait_table,
    }


def make_hft_trades(firms: int = 10, trades: int = 5000) -> pd.DataFrame:
    """
    Generate high-frequency trades (df_hft_trades).

    Purpose:
        To supply a domain with a very large number of outcomes.

    Inputs:
        firms (int): The number of trading firms.
        trades (int): The trades of each firm.

    Processes:
        1.  Draws firm skill (SD 50 basis points) and noise (SD 200).
        2.  Sets the price so that the side-signed difference from the
            benchmark equals the trade's return.

    Outputs:
        pd.DataFrame: One row per trade.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of firms
    check_count("firms", firms)
    # Validate the number of trades
    check_count("trades", trades)
    # Create one identifier per firm
    ids: np.ndarray = make_ids("HFT", firms)
    # Draw true skill in basis points: s_i ~ N(0, 50^2)
    skill: np.ndarray = rng.normal(0.0, 50.0, firms)
    # Index the firm of each row
    actor: np.ndarray = np.repeat(np.arange(firms), trades)
    # Number each firm's trades from zero
    order: np.ndarray = np.tile(np.arange(trades), firms)
    # Draw the return of each trade in basis points
    gain: np.ndarray = skill[actor] + rng.normal(0.0, 200.0, len(actor))
    # Draw the side: +1 for a purchase, -1 for a sale
    sign: np.ndarray = rng.choice([1.0, -1.0], len(actor))
    # Draw the mid-market benchmark around 10,000 basis points
    mid: np.ndarray = rng.normal(10000.0, 20.0, len(actor))
    # Assemble the table; a purchase below the benchmark is a gain
    frame: pd.DataFrame = pd.DataFrame({
        "firm_id": ids[actor],
        "trade_id": [f"{ids[a]}-T{t}" for a, t in zip(actor, order)],
        "trade_timestamp": pd.Timestamp("2024-01-02 14:30")
        + pd.to_timedelta(order * 250, "ms"),
        "side": np.where(sign > 0, "buy", "sell"),
        "price_bps": mid - sign * gain,
        "benchmark_bps": mid,
        "holding_period_ms": rng.exponential(40.0, len(actor)),
        "per_trade_return_bps": gain,
    })
    # Return the table with the schema's types
    return apply_types(frame, {"trade_timestamp": "datetime64[ns]"})
```

The fourth block generates the forecasting, film, founder and drug-development tables, and then collects all 13 tables in one dictionary. The link between decision quality and program success is also an assumption of this example.

```python
def make_geopolitical_forecasts(
    forecasters: int = 200,
    questions: int = 100,
) -> pd.DataFrame:
    """
    Generate tournament forecasts (df_geopolitical_forecast).

    Purpose:
        To supply scored forecasts by people of differing accuracy.

    Inputs:
        forecasters (int): The number of forecasters.
        questions (int): The number of questions, opened every two weeks.

    Processes:
        1.  Draws a true probability and an outcome for each question.
        2.  Draws each forecaster's error size, which stays constant.
        3.  Adds that error to the true probability on the logit scale.

    Outputs:
        pd.DataFrame: One row per forecaster and question.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of forecasters
    check_count("forecasters", forecasters)
    # Validate the number of questions
    check_count("questions", questions)
    # Create one identifier per forecaster
    ids: np.ndarray = make_ids("FOR", forecasters)
    # Create one identifier per question
    question_ids: np.ndarray = make_ids("QUE", questions)
    # Draw the true probability of each event
    truth: np.ndarray = np.clip(rng.beta(2.0, 2.0, questions), 0.02, 0.98)
    # Draw what happened: o_q ~ Bernoulli(p_q)
    happened: np.ndarray = rng.random(questions) < truth
    # Draw the days from opening to resolution
    duration: np.ndarray = rng.integers(40, 120, questions)
    # Draw the topic of each question
    topic: np.ndarray = rng.choice(
        ["economics", "politics", "security"], questions)
    # Draw each forecaster's error size; a small value means more skill
    error: np.ndarray = rng.lognormal(-0.3, 0.6, forecasters)
    # Index the forecaster of each row
    actor: np.ndarray = np.repeat(np.arange(forecasters), questions)
    # Index the question of each row
    item: np.ndarray = np.tile(np.arange(questions), forecasters)
    # Open a question every 14 days from 1 September 2011
    opened: pd.Series = pd.Series(
        pd.Timestamp("2011-09-01") + pd.to_timedelta(item * 14, "D"))
    # Compute the noisy judgement: logit(f) = logit(p) + e, e ~ N(0, error^2)
    logit: np.ndarray = (
        np.log(truth[item] / (1.0 - truth[item]))
        + rng.normal(0.0, error[actor]))
    # Draw the forecast's delay after the question opens
    delay: np.ndarray = rng.integers(0, 21, len(actor))
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "forecaster_id": ids[actor],
        "question_id": question_ids[item],
        "forecast_date": opened + pd.to_timedelta(delay, "D"),
        "resolve_date": opened + pd.to_timedelta(duration[item], "D"),
        "forecast_probability": 1.0 / (1.0 + np.exp(-logit)),
        "outcome": happened[item],
        "question_category": topic[item],
    })
    # Return the table with the schema's types
    return apply_types(frame, {
        "forecast_date": "datetime64[ns]",
        "resolve_date": "datetime64[ns]", "outcome": "int64"})


def make_fed_forecasts(
    forecasters: int = 25,
    quarters: int = 80,
) -> pd.DataFrame:
    """
    Generate growth forecasts one year ahead (df_fed_forecasts).

    Purpose:
        To supply a domain with few independent outcomes per career.

    Inputs:
        forecasters (int): The number of forecasters.
        quarters (int): The quarterly forecasts of each, from 2000.

    Processes:
        1.  Draws actual growth for each target year.
        2.  Adds a forecaster effect (SD 0.005) and noise (SD 0.04).

    Outputs:
        pd.DataFrame: One row per forecaster and quarter.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of forecasters
    check_count("forecasters", forecasters)
    # Validate the number of quarters
    check_count("quarters", quarters)
    # Create one identifier per forecaster
    ids: np.ndarray = make_ids("FED", forecasters)
    # List the quarterly forecast dates
    dates: pd.DatetimeIndex = pd.date_range(
        "2000-01-01", periods=quarters, freq="QS")
    # Draw actual growth for every year up to one year after the last date
    growth: np.ndarray = rng.normal(0.022, 0.018, quarters // 4 + 2)
    # Draw the forecaster effect: s_i ~ N(0, 0.005^2)
    skill: np.ndarray = rng.normal(0.0, 0.005, forecasters)
    # Index the forecaster of each row
    actor: np.ndarray = np.repeat(np.arange(forecasters), quarters)
    # Index the quarter of each row
    period: np.ndarray = np.tile(np.arange(quarters), forecasters)
    # Set the target to the following calendar year
    target: np.ndarray = dates.year.to_numpy()[period] + 1
    # Look up the actual growth of the target year
    actual: np.ndarray = growth[target - 2000]
    # Assemble the table: forecast = actual + effect + noise
    frame: pd.DataFrame = pd.DataFrame({
        "forecaster_id": ids[actor],
        "forecast_date": dates[period],
        "target_year": target,
        "forecast_gdp_growth": actual + skill[actor]
        + rng.normal(0.0, 0.04, len(actor)),
        "actual_gdp_growth": actual,
        "forecast_horizon_months": 12,
    })
    # Return the table with the schema's types
    return apply_types(frame, {
        "forecast_date": "datetime64[ns]", "target_year": "int64",
        "forecast_horizon_months": "int64"})


def make_film_revenues(directors: int = 100, films: int = 8) -> pd.DataFrame:
    """
    Generate commercial results of films (df_film_revenues).

    Purpose:
        To supply a heavy-tailed domain with a short career record.

    Inputs:
        directors (int): The number of directors.
        films (int): The films of each director, one every two years.

    Processes:
        1.  Draws director skill in log-revenue units: SD 1.0.
        2.  Adds Student t noise (3 degrees of freedom) with SD 2.5.

    Outputs:
        pd.DataFrame: One row per film.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of directors
    check_count("directors", directors)
    # Validate the number of films
    check_count("films", films)
    # Create one identifier per director
    ids: np.ndarray = make_ids("DIR", directors)
    # Draw true skill: s_i ~ N(0, 1.0^2)
    skill: np.ndarray = rng.normal(0.0, 1.0, directors)
    # Index the director of each row
    actor: np.ndarray = np.repeat(np.arange(directors), films)
    # Number each director's films from zero
    order: np.ndarray = np.tile(np.arange(films), directors)
    # Release one film every two years from 2002
    year: np.ndarray = 2002 + order * 2
    # Scale t(3) to a standard deviation of 2.5
    noise: np.ndarray = (
        rng.standard_t(3, len(actor)) * 2.5 / np.sqrt(3.0))
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "director_id": ids[actor],
        "film_id": [f"{ids[a]}-F{f}" for a, f in zip(actor, order)],
        "release_year": year,
        "genre": rng.choice(["drama", "comedy", "thriller"], len(actor)),
        "log_revenue": 17.0 + skill[actor] + noise,
        "log_budget": rng.normal(16.5, 1.0, len(actor)),
        "period_covariate": [f"{value // 10 * 10}s" for value in year],
    })
    # Return the table with the schema's types
    return apply_types(frame, {"release_year": "int64"})


def make_founder_ventures(founders: int = 400) -> pd.DataFrame:
    """
    Generate founder outcomes (df_founder_ventures).

    Purpose:
        To supply a domain with one or two outcomes per career.

    Inputs:
        founders (int): The number of founders. About 15 percent of them
            start a second venture.

    Processes:
        1.  Draws first ventures with a success rate of 18 percent.
        2.  Draws second ventures with a rate of 30 percent after a
            success, and 18 percent otherwise.
        3.  Draws exponential log returns, positive after a success.

    Outputs:
        pd.DataFrame: One row per venture.

    Raises:
        TypeError: If founders is not an integer.
        ValueError: If founders is below 1.
    """
    # Validate the number of founders
    check_count("founders", founders)
    # Create one identifier per founder
    ids: np.ndarray = make_ids("FOU", founders)
    # Draw the first outcomes: P(success) = 0.18
    first: np.ndarray = rng.random(founders) < 0.18
    # Choose the founders who start again
    repeat: np.ndarray = np.flatnonzero(rng.random(founders) < 0.15)
    # Draw the second outcomes: P(success) = 0.30 after a success
    second: np.ndarray = rng.random(len(repeat)) < np.where(
        first[repeat], 0.30, 0.18)
    # Join the first and second ventures
    actor: np.ndarray = np.concatenate([np.arange(founders), repeat])
    # Join their outcomes
    success: np.ndarray = np.concatenate([first, second])
    # Draw the size of each log return
    size: np.ndarray = rng.exponential(2.0, len(actor))
    # Draw vintages, with second ventures ten years later
    vintage: np.ndarray = rng.integers(2000, 2010, founders)[actor]
    # Shift the second ventures
    vintage[founders:] += 10
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "founder_id": ids[actor],
        "venture_id": make_ids("VEN", len(actor)),
        "success_flag": success,
        "log_return": np.where(success, size, -size),
        "years_to_exit": rng.uniform(2.0, 9.5, len(actor)),
        "venture_vintage": vintage,
    })
    # Return the table with the schema's types
    return apply_types(frame, {
        "success_flag": "int64", "venture_vintage": "int64"})


def make_stage_gates(programs: int = 1500, sponsors: int = 60) -> pd.DataFrame:
    """
    Generate drug-development programs (df_pharma_stage_gate).

    Purpose:
        To supply a process metric that predicts a binary outcome.

    Inputs:
        programs (int): The number of programs.
        sponsors (int): The number of sponsoring companies.

    Processes:
        1.  Draws a standardized decision-quality score.
        2.  Makes success depend on the score through a logistic curve.

    Outputs:
        pd.DataFrame: One row per program.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is below 1.
    """
    # Validate the number of programs
    check_count("programs", programs)
    # Validate the number of sponsors
    check_count("sponsors", sponsors)
    # Draw the standardized quality score
    quality: np.ndarray = rng.normal(0.0, 1.0, programs)
    # Assumed link: P(success) = 1 / (1 + exp(1.2 - 0.8 * quality))
    chance: np.ndarray = 1.0 / (1.0 + np.exp(1.2 - 0.8 * quality))
    # Assemble the table
    frame: pd.DataFrame = pd.DataFrame({
        "program_id": make_ids("PRG", programs),
        "sponsor_id": rng.choice(make_ids("SPO", sponsors), programs),
        "phase": rng.choice(["phase_1", "phase_2", "phase_3"], programs),
        "decision_quality_score": quality,
        "ultimate_success": rng.random(programs) < chance,
    })
    # Return the table with the schema's types
    return apply_types(frame, {"ultimate_success": "int64"})


# Generate the 13 tables under the names that the pipeline expects
dataframes: Dict[str, pd.DataFrame] = {
    "df_nba_free_throws": make_free_throws(),
    "df_nba_coach_games": make_coach_games(),
    "df_mutual_fund_returns": make_mutual_funds(),
    "df_vc_investments": make_vc_investments(),
    **make_ceo_tables(),
    "df_geopolitical_forecast": make_geopolitical_forecasts(),
    "df_chess_games": make_chess_games(),
    "df_hft_trades": make_hft_trades(),
    "df_fed_forecasts": make_fed_forecasts(),
    "df_film_revenues": make_film_revenues(),
    "df_founder_ventures": make_founder_ventures(),
    "df_pharma_stage_gate": make_stage_gates(),
}

# Show the size of every table
for table_name, table in dataframes.items():
    # Print the name, the rows and the columns
    print(f"{table_name:<26} {len(table):>7,} rows  {table.shape[1]} columns")
```

### **Step 2: Loading the Configuration (`config.yaml`)**

The file `config.yaml` holds every study parameter: constants, thresholds, correlations, domain calibrations and methodological notes. The next block reads it into a Python dictionary called `config`.

**Methodology:**

1.  **Reading:** the file is read as UTF-8 text.
2.  **Parsing:** `yaml.safe_load` converts it to a nested dictionary without running any code.
3.  **Checking:** a missing, invalid or empty file raises an error, so the study never starts without its parameters.

```python
def load_study_configuration(filepath: str = "config.yaml") -> Dict[str, Any]:
    """
    Read the study configuration from a YAML file.

    Purpose:
        To load every study parameter, unchanged, into the dictionary that
        the pipeline takes as its config argument.

    Inputs:
        filepath (str): The path of the YAML file.

    Processes:
        1.  Reads the file as UTF-8 text.
        2.  Parses it with yaml.safe_load, which runs no code.
        3.  Checks that the result is a non-empty dictionary.

    Outputs:
        Dict[str, Any]: The study configuration.

    Raises:
        TypeError: If filepath is not a string.
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not valid YAML or holds no dictionary.
    """
    # Validate the type of the path
    if not isinstance(filepath, str):
        raise TypeError(f"filepath must be a str, got {type(filepath)}")
    # Read the file; a missing file raises FileNotFoundError
    text: str = Path(filepath).read_text(encoding="utf-8")
    # Try to parse the text
    try:
        # Parse plain data only
        loaded: Any = yaml.safe_load(text)
    except yaml.YAMLError as error:
        # Name the file that failed
        raise ValueError(f"{filepath} is not valid YAML: {error}") from error
    # Refuse an empty file or one that holds a list or a single value
    if not isinstance(loaded, dict) or not loaded:
        raise ValueError(f"{filepath} does not hold a configuration")
    # Return the dictionary
    return loaded


# Load the configuration from the working directory
config: Dict[str, Any] = load_study_configuration("config.yaml")

# Show the top-level blocks
print(f"{len(config)} configuration blocks: {', '.join(config)}")
# Show two of the original default values
print("Detection constant:", config["detection_statistics"]["C0"])
# Show the calibration of one domain
print("Active equity SNR:", config["domain_calibrations"]["active_equity"]
      ["snr"])
```

The notebook also reads some constants, such as `C0` and `LEAGUE_MEAN`, from its own dictionary when its cells run. To change one of those, edit the notebook as well as the file.

### **Step 3: Executing the Pipeline (`run_lucky_or_good_replication`)**

One call runs the whole study: validation, cleansing, detection statistics, the basketball examples, Table 1, Figure 1, the five algorithms, the population validation, the Bayesian integration and the verification.

**Methodology:**

1.  **Function call:** pass the configuration, the tables and an output folder.
2.  **Error handling:** the function raises an error when an input breaks the schema or a result contradicts the paper's published values. It never returns a run that failed its own verification.

```python
# Run the study end to end; output_dir must be a Path, not a string
results: Dict[str, Any] = run_lucky_or_good_replication(
    config=config,
    dataframes=dataframes,
    output_dir=Path("outputs") / "replication",
)

# Show the names of the returned results
print(", ".join(results))
```

### **Step 4: Inspecting the Outputs**

The function returns a dictionary of 11 entries. The block below shows the ones most readers need.

```python
# 1. Show each domain's position on the map and its class
print(results["domain_table"][
    ["snr", "n_eff", "budget", "classification"]].round(3))

# 2. Show Table 1: budgets by domain and correlation
print(results["table1"]["wide"].round(2))

# 3. Show whether each process metric predicted outcomes out of sample
for metric_name, outcome in results["recommendations"]["examples"].items():
    # Print the verdict with the score and its lower confidence bound
    print(f"{metric_name:<13}"
          f"validated={outcome['validated_metric_flag']!s:<6}"
          f"score={outcome['validation_metric']:.4f}  "
          f"lower bound={outcome['ci_lower']:.4f}")

# 4. Show the strategy recommended for each domain
print(results["recommendations"]["recommendations"][
    ["strategy", "validated_process_metric"]].to_string())

# 5. Show the overall verdict of the verification
print("Overall pass:", results["verification_report"]["overall_pass"])
# Show the claims that wait for the robustness analyses
print("Pending claims:", results["verification_report"]["pending_claims"])

# 6. Show how the first executive's record and traits were combined
ceo: Dict[str, Any] = results["individual_evaluations"][
    "posterior_evaluations"]["ceo"]
# Print the prior, the record and the posterior on yearly skill
print(f"CEO skill: prior={ceo['prior_mean']:.4f}  "
      f"record={ceo['record_mean']:.4f}  "
      f"posterior={ceo['posterior_mean']:.4f}  "
      f"record share={ceo['record_share']:.0%}")

# 7. Show where the figure and the run manifest were saved
print("Figure 1:", results["figure1"]["figure_path"])
# Print the path of the manifest
print("Manifest:", results["manifest"])
```

With the seed above, the output includes these lines:

```text
active_share validated=False score=0.0015  lower bound=-0.0044
brier_scores validated=False score=0.5096  lower bound=0.4999
ceo_traits   validated=True  score=0.4374  lower bound=0.2901
stage_gate   validated=True  score=0.6938  lower bound=0.6379
Overall pass: True
Pending claims: ['claim4_top_tail_principle']
CEO skill: prior=-0.0217  record=0.1390  posterior=0.0045  record share=16%
```

Read these results as follows.

- **The domain table and Table 1** come from the paper's calibrations in `config`, not from the synthetic tables. They stay the same whatever data are supplied.
- **The validation scores** come from the synthetic tables. The score is $R^{2}$ for `active_share` and `ceo_traits`, where chance is 0, and the area under the ROC curve for `brier_scores` and `stage_gate`, where chance is 0.5. A metric is validated only when its lower confidence bound is above chance.
- **`active_share` fails** because the generator draws it independently of alpha. **`brier_scores` fails** although forecasters differ in skill, because one standardized score says little about later accuracy.
- **`Overall pass`** means that the code agrees with the values published in the paper. It says nothing about real data, and it does not cover a pending claim: the top-tail claim is tested only by the robustness analyses.
- **The executive** beat the industry by 14 percent a year, but eight noisy years are weak evidence. The record therefore carries only 16 percent of the estimate, and the traits, which predict below-average performance, pull it down to 0.45 percent a year.

### **Step 5: Running the Robustness Analyses (Optional)**

The robustness analyses are a separate call, and the main run marks them as pending. They repeat the conclusions under other correlations, at both ends of each published range, in simulations and year by year.

```python
# Clean the tables again, because the robustness tests need clean input
cleaned: Dict[str, pd.DataFrame] = cleanse_and_normalize(
    dataframes)["cleaned_dataframes"]

# Run the sensitivity sweep, the simulations and the year-by-year tests
robustness: Dict[str, Any] = run_robustness_analyses(config, cleaned)

# Show each domain's class and budget at both ends of its published ranges
print(robustness["extreme_classifications"].to_string())
# Show how often the best observed actor lies outside the true top decile
print(robustness["top_tail"]["vc_probability_not_in_top_decile"])
# Show how often skill is found in populations that have none
print(robustness["multiplicity"]["null_discovery_rate"])
# Show the metrics that failed the year-by-year test
print(robustness["summary"]["removed_from_recommendation_layer"])
```

In this example the best observed actor lies outside the true top decile in 94 percent of the heavy-tailed draws. This is the paper's caveat about top performers: in heavy-tailed domains an extreme record is weak evidence of skill. The false-discovery procedure finds someone significant in 10 percent of the populations without skill, which is its nominal rate.

The table of extremes also shows that the most favorable corners of active equity (4.22) and venture capital (3.83) exceed the large-effect threshold of 3.125. The paper says that they approach it.

### **Summary of the Execution Flow**

1.  **Data generation:** 13 synthetic tables are created with the columns and types of the schema.
2.  **Configuration:** `config.yaml` is read into the `config` dictionary.
3.  **Validation and cleansing:** the pipeline checks the constants, columns and types, then removes duplicates and unusable rows.
4.  **Detection statistics:** it computes the signal-to-noise ratio, the effective sample size, the detection budget and the class of each domain.
5.  **Published results:** it reproduces the basketball examples, Table 1 and Figure 1.
6.  **Process metrics:** it tests four metrics out of sample and recommends an evaluation strategy for each domain.
7.  **Bayesian integration:** it combines a process prior with an individual's record, removes structural advantage and corrects for testing many actors.
8.  **Verification:** it compares the results with the paper's published values and raises an error if any check fails.
9.  **Saving:** it writes the tables, the reports, the figure and `run_manifest.json` to the output folder.
