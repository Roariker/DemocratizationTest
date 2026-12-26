# The map that flipped

**In 2024, Claude chats from richer countries were more likely to involve work a person couldn't have done alone. By 2026, that was true of chats from poorer countries.**

![Animated world map of the ranking changing from 2024 to 2026](figures/flip.gif)

This project combines Anthropic's published usage data with World Bank, Eurostat and Natural Earth data to map that reversal, test whether it is real, and look for what explains it.

## What I measured

For each sampled chat, the [Anthropic Economic Index](https://huggingface.co/datasets/Anthropic/EconomicIndex) records whether Claude judged that a person could have done the task without AI. I call the share of chats *not* judged doable the **beyond-human share**. It is a model's judgment, not a measured fact.

## Findings

### 1. The link with income reversed

| | May–Oct 2024 | May–Oct 2026 |
|---|---|---|
| Beyond-human share, typical country | 1.8% | 13.7% |
| Correlation with GDP per person | +0.41 | −0.67 |
| Claude use per person: correlation with GDP per person | +0.66 | +0.91 |

The share rose in every country with data for both periods, and it rose more in poorer ones. The correlation faded to about zero in September 2025 and was clearly negative by October, six months before Anthropic changed how it samples chats.

Access did not flip. People in richer countries still use Claude far more, and that link has been strong since mid-2024. Its apparent rise should be read cautiously, because fewer chats could be located in April and May 2024.

![Two world maps, 2024 and 2026](figures/1_flip_maps.png)
![Monthly correlation with income](figures/2_flip_timeline.png)

### 2. App-building came first, then the work changed

Lower-income countries use Claude chat more for building apps and websites. In 2026, once that is accounted for, the income link is no longer distinguishable from zero (−0.13).

But that gap opened in late 2024, about a year *before* the flip, so it can't be the whole trigger. What changed later is how often the work was judged beyond a person. Countries that were already building more in April–June 2025 saw larger rises afterwards (+0.68, or +0.37 at equal income).

Comparing 95 countries with the US, 65% of the average gap comes from different work *within* the same topics, and the rest from a different mix of topics.

![App-building and beyond-human share by income third](figures/3_apps_came_first.png)

### 3. Geography matters beyond income

Neighboring countries resemble each other. Moran's I, where 0 means no clustering, is 0.60 in 2026 (0.34 in 2024). It is still 0.50 after removing what income predicts, and 0.32 after also removing app-building. Every one of these has a permutation p-value of 0.0001.

At equal income, six Gulf states form a high cluster, and six Nordic and Baltic countries form a low one. This project doesn't explain why.

![Income and beyond-human share, bivariate map](figures/4_income_and_use.png)
![Spatial clusters before and after removing income](figures/5_spatial_clusters.png)

### Side question: does job satisfaction explain it?

Not clearly. Across 33 countries in Eurostat's 2023 survey, places with more satisfied workers have a lower beyond-human share (−0.46). At equal income that shrinks to −0.21, with a 95% interval that includes zero. Thirty-three countries are too few to rule out a modest link.

![Job satisfaction against beyond-human share](figures/6_job_satisfaction.png)

## Does the flip survive scrutiny?

| Check | 2026 income correlation |
|---|---|
| Main result | −0.67 |
| Remove all software development chats | −0.63 |
| High-income countries only | −0.46 |
| All other countries only | −0.37 |
| Drop any one world region | −0.42 to −0.80 |

- **Season:** both windows cover the same calendar months, so school terms can't drive the contrast.
- **Changing sample:** the timeline uses the same 85 countries in every month.
- **Noise:** alternate months rank countries almost identically (0.87 in 2024, 0.97 in 2026).
- **Changing judge:** Anthropic classified every month with the same model, Claude Sonnet 4.6.

## Alternative explanations

- **Claude Code migration is the strongest rival explanation.** The index has no country data for Claude Code. If developers in richer countries moved their hardest work there, chat alone could show a flip like this. Between June–August 2025 and the same months of 2026, the app-building share fell in every income group: by 31% in higher-income countries and 25% in lower-income ones. So it wasn't only a rich-country shift, but the slightly larger drop there fits this explanation too.
- **These are correlations between countries.** They don't show why any person uses Claude, and Claude users aren't typical of their country's population.
- **The judge may not be neutral.** Claude could rate the same request differently by language or writing style, and that could vary by country.
- **Sampling changed** in April and October 2026. The flip came earlier, but 2026 levels may be affected.
- **Coverage is partial.** Countries with little usage, or where Claude isn't offered, are missing.
- **Clustering tests on residuals are approximate**, because permutation tests ignore that the income line was itself estimated.

## Run it

To rebuild from the original sources (a 1.9 GB download, checked against Anthropic's published SHA-256):

```
beyondmap fetch
```

## How it works

| File | Job |
|---|---|
| [`config.py`](src/beyondmap/config.py) | Pinned sources, time windows and every analytical choice |
| [`data.py`](src/beyondmap/data.py) | Download, verify and reduce 15 million rows to small tables |
| [`stats.py`](src/beyondmap/stats.py) | Rank and partial correlations with bootstrap intervals, regression, gap decomposition |
| [`spatial.py`](src/beyondmap/spatial.py) | Great-circle nearest neighbors, global and local Moran's I, false-discovery control |
| [`analysis.py`](src/beyondmap/analysis.py) | Runs everything and writes [`results/`](results) |
| [`maps.py`](src/beyondmap/maps.py) | Equal-area maps, charts and the animation |

Country-level results are in [`results/countries.csv`](results/countries.csv), and every statistic is in [`results/summary.json`](results/summary.json). A test fails if the README's main numbers stop matching the results.

## Data and licenses

| Source | Used for | License |
|---|---|---|
| [Anthropic Economic Index v1.0, release-2026-10](https://huggingface.co/datasets/Anthropic/EconomicIndex) | Claude usage by country and month | CC-BY |
| [World Bank Indicators](https://data.worldbank.org/) | Income, regions | CC-BY 4.0 |
| [Eurostat `ilc_pw15`](https://ec.europa.eu/eurostat/databrowser/view/ilc_pw15/default/table) | Job satisfaction, 2023 | Eurostat reuse policy (attribution) |
| [Natural Earth 5.1.2](https://www.naturalearthdata.com/) | Borders, simplified | Public domain |

I filtered, averaged and combined these sources; none of the providers endorses this analysis. Borders imply no position on disputed territory. The code is under the [MIT License](LICENSE). Built with help from Claude.
