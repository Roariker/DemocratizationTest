# The AI map that flipped

**Since 2024, the countries where Claude is most often used for work people couldn't do alone have switched from richer to poorer. Who uses Claude most has not.**

![Animated world map of the ranking changing from 2024 to 2026](figures/flip.gif)

An independent analysis of the [Anthropic Economic Index](https://huggingface.co/datasets/Anthropic/EconomicIndex), combined with World Bank, Eurostat and Natural Earth data, in Python.

| Correlation with a country's GDP per person | May–Oct 2024 | May–Oct 2026 |
|---|---|---|
| **Beyond-human share:** chats with work judged out of a person's reach without AI | +0.41 | **−0.67** |
| **Claude use per person** | +0.66 | **+0.91** |

"Beyond-human" is my label for chats that Claude, acting as Anthropic's classifier, did *not* judge a person could complete without AI. It is a model's judgment, not a measured fact.

## Findings

**1. The kind of use flipped.** The beyond-human share of a typical country's chats rose from 1.8% to 13.7%. It rose in every country with data for both periods, and more in poorer ones. The income link faded to about zero in September 2025 and was clearly negative by October.

**2. Access didn't.** People in richer countries still use Claude far more. That link has been strong since mid-2024, so this is not simply AI becoming more equal. Don't read too much into its rise: few chats could be located in April and May 2024, which may understate the early figure.

![Monthly correlation of income with use per person and with beyond-human share](figures/2_flip_timeline.png)

**3. App-building came first, then the work changed.** Lower-income countries use Claude chat more for building apps and websites, and accounting for that leaves no clear income link in 2026 (−0.13). But the gap opened about a year *before* the flip, so it can't be the whole trigger. Countries already building more in April–June 2025 saw larger rises afterwards (+0.68, or +0.37 at equal income).

![App-building and beyond-human share by income third](figures/3_apps_came_first.png)

**4. Geography matters beyond income.** Neighboring countries resemble each other. Moran's I, where 0 means no clustering, is 0.60 in 2026 (0.34 in 2024), 0.50 after removing what income predicts, and 0.32 after also removing app-building. At equal income, six Gulf states form a high cluster and six Nordic and Baltic countries a low one. I don't know why.

![Spatial clusters before and after removing income](figures/5_spatial_clusters.png)

**5. Job satisfaction isn't a clear explanation.** Across 33 countries in Eurostat's 2023 survey the correlation is −0.46, but it shrinks to −0.21 at equal income, with a 95% interval that includes zero ([chart](figures/6_job_satisfaction.png)).

More maps: [2024 and 2026 side by side](figures/1_flip_maps.png) · [income against beyond-human share](figures/4_income_and_use.png)

## Trying to break it

| Check | 2026 income correlation |
|---|---|
| Main result | −0.67 |
| Remove all software development chats | −0.63 |
| High-income countries only | −0.46 |
| All other countries only | −0.37 |
| Drop any one world region | −0.42 to −0.80 |

Both windows cover the same calendar months, so school terms can't drive the contrast. The timeline follows the same 85 countries throughout. Alternate months rank countries almost identically (0.87 in 2024, 0.97 in 2026), and Anthropic classified every month with the same model, Claude Sonnet 4.6.

Topic mix isn't the main story either: across 95 countries, 65% of the average gap with the US comes from different work *within* the same topics.

## What this can't tell you

- **The main rival explanation is still open.** The index has no country data for Claude Code. If developers in richer countries moved their hardest work there, chat alone could show a flip. Between June–August 2025 and the same months of 2026, the app-building share fell by 31% in higher-income countries and 25% in lower-income ones. It wasn't only a rich-country shift, but the slightly larger drop there fits this explanation too.
- **The judge may not be neutral.** Claude could rate the same request differently by language or writing style, which varies by country.
- **These are correlations between countries.** They don't show why any person uses Claude, and Claude users aren't typical of their country.
- **Sampling changed** in April and October 2026. The flip came earlier, but 2026 levels may be affected.
- **Some countries are missing**, because they have little usage or Claude isn't offered there.
- **Clustering tests on residuals are approximate**, because they ignore that the income line was itself estimated.

**What I'd do next:** ask for country-level Claude Code data to test the rival explanation, and rate a set of identical requests across languages to test the judge.

## Run it

Needs Python 3.11 or later. The processed data is included, so a full rebuild takes about a minute.

```
pip install -e ".[dev]"
beyondmap all
pytest
```

`beyondmap fetch` rebuilds the processed data from the original sources. It downloads 1.9 GB and checks it against Anthropic's published SHA-256. On Windows, use a short folder path if the mapping libraries fail to load.

## How it works

| File | Job |
|---|---|
| [`config.py`](src/beyondmap/config.py) | Pinned sources, time windows and thresholds |
| [`data.py`](src/beyondmap/data.py) | Download, verify and reduce 15 million rows to small tables |
| [`stats.py`](src/beyondmap/stats.py) | Rank and partial correlations with bootstrap intervals, regression, gap decomposition |
| [`spatial.py`](src/beyondmap/spatial.py) | Great-circle nearest neighbors, global and local Moran's I, false-discovery control |
| [`analysis.py`](src/beyondmap/analysis.py) | Runs everything and writes [`results/`](results) |
| [`maps.py`](src/beyondmap/maps.py) | Equal-area maps, charts and the animation |

Every statistic is in [`results/summary.json`](results/summary.json), and country figures are in [`results/countries.csv`](results/countries.csv). A test fails if this README's main numbers stop matching them.

## Data and licenses

| Source | Used for | License |
|---|---|---|
| [Anthropic Economic Index v1.0, release-2026-10](https://huggingface.co/datasets/Anthropic/EconomicIndex) | Claude usage by country and month | CC-BY |
| [World Bank Indicators](https://data.worldbank.org/) | Income, regions | CC-BY 4.0 |
| [Eurostat `ilc_pw15`](https://ec.europa.eu/eurostat/databrowser/view/ilc_pw15/default/table) | Job satisfaction, 2023 | Eurostat reuse policy (attribution) |
| [Natural Earth 5.1.2](https://www.naturalearthdata.com/) | Borders, simplified | Public domain |

I filtered, averaged and combined these sources. None of the providers, including Anthropic, endorses this analysis. Borders imply no position on disputed territory. Code is under the [MIT License](LICENSE).

**How this was made:** I chose the question, the data to combine and the direction. Claude Code wrote the code and ran the analysis.
