# Real Estate Web Scraping & Market Analytics

Automated real estate data extraction, cleaning pipeline, and statistical visualization suite.

## Pipeline Architecture
- **Web Scraping:** Engineered automated web scraping pipelines using `BeautifulSoup` and HTTP requests to extract closing property prices (`slutpriser`), living areas (`boarea`), and location attributes from real estate portals.
- **Data Cleaning & Normalization:** Handled missing values, parsed raw Swedish monetary units, and normalized tabular features into clean structured datasets.
- **Statistical Analytics & Visualizations:** Visualized market trends, price distributions, and feature correlations via:
  - Closing price histograms (`closing_price_histogram.pdf`)
  - Bivariate scatter plots of living area vs. final price (`closing_price_vs_boarea.pdf`)
  - Categorical/colored trend distributions (`closing_price_vs_boarea_colored.pdf`)
  - Quartile analysis and price-per-square-meter metric distributions.
