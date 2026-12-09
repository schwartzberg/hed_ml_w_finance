"""Build a self-contained notebook that runs in Colab without repository-local imports."""
from pathlib import Path
import argparse
import nbformat as nbf
root=Path(__file__).resolve().parent
code_source=(root/'sector_backtest.py').read_text(encoding='utf-8')
nb=nbf.v4.new_notebook()
nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
nb.metadata.language_info={'name':'python'}
nb.metadata.colab={'provenance':[]}
def md(s):nb.cells.append(nbf.v4.new_markdown_cell(s))
def code(s):nb.cells.append(nbf.v4.new_code_cell(s))
md('''# Can Machine Learning Improve Stock-Sector Selection?

**CSCI E-278 — Applied Quantitative Finance and Machine Learning | Final project**

**Approved aim**

> The final aim is to see whether the machine-learning strategy adds value in unseen historical periods, and this is while recognising that past results cannot guarantee future returns.

This project asks a practical question: can a random forest choose US stock-market sectors better than a simple six-month momentum rule? Each month, the model estimates which sectors are most likely to beat the S&P 500. We buy the three highest-ranked sectors and compare their returns with momentum and with buying and holding SPY, an ETF that tracks the S&P 500.

**What happened?** From January 2022 through September 2026, the forest earned **8.07% a year** after trading costs. Six-month momentum earned **6.18%**, while SPY earned **11.94%**. The forest beat momentum but not SPY.

**Can we expect that lead over momentum to continue?** We cannot tell from one historical test. Later sections examine how reliable the forecasts were and how much uncertainty surrounds the return difference.

We study the nine original Select Sector SPDR ETFs: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV and XLY. Their long histories let us work with the same nine funds throughout the study. Our investment months run from January 2015 to September 2026. We use earlier prices from 2014 to prepare the first indicators.

Sections 1–5 explain our choices and how we make forecasts without seeing the future. Sections 6–8 examine returns and prediction quality. Sections 9–12 discuss costs, uncertainty, changing markets and the conclusion.''')
md('''## 1. Time and experiment design

A fair test must follow the order in which an investor learns things. We cannot use a later market return to make an earlier prediction. Instead, we move forward one month at a time, using only information already available. This is called **walk-forward testing**.

| Period | Investment months | Purpose |
|:--|:--|:--|
| Initial training | Jan 2015–Dec 2018 | Give the model its first set of completed outcomes |
| Validation | Jan 2019–**Nov 2021** | Choose among four forest settings using earlier forecasts |
| Freeze | Last market close of Dec 2021 | Fix the rules and model settings |
| Final test | Jan 2022–Sep 2026 | Measure performance without changing those choices |

**Why stop validation in November 2021?** A position bought at the start of December 2021 is not valued until the first market opening in January 2022. That outcome was still unknown when we made the January trade decision at the end of December. We therefore do not use it to choose the model.

**When do we trade?** At each month-end close, we calculate the indicators and make predictions. We buy at the next month's first market opening. We hold until the first opening of the following month and then rebalance. We add a completed month's result to training only after its exit price is known.

We use an **expanding training window**: as months finish, the model can learn from more completed observations. We refit it each month, but keep its settings fixed during the final test. September 2026's holdings are valued at the first opening in October 2026. October prices do not enter the September prediction.''')
md('''## 2. Data and reproducibility

We obtain daily prices from Yahoo Finance. We use **dividend- and split-adjusted** opening and closing prices. These adjustments matter: a price chart that ignores dividends can understate what an investor earned. Adjusted prices approximate reinvesting dividends, but they are not guaranteed prices for real trades.

We download prices starting in January 2014. That extra year supplies enough history for the six-month return and 200-day moving average when the study begins in January 2015. The download explicitly sets the price-adjustment option to **auto_adjust=True**, rather than relying on a library default.

For the Sharpe ratio, we use the 13-week US Treasury quote (**^IRX**) as an approximate risk-free-rate benchmark. It is a yield quote, not an investment return.

The first successful download saves three data files and their SHA-256 hashes. A later run checks those hashes so changes in the data source cannot silently change the results. If the download fails, the notebook stops. It never substitutes made-up market returns.''')
code('''# Colab bootstrap. With a verified local price snapshot, no network is needed.
from pathlib import Path
import sys, subprocess
snapshot_files=['adjusted_open.csv','adjusted_close.csv','treasury_yield.csv','manifest.json']
if not all((Path('data')/p).is_file() for p in snapshot_files):
    try:
        import yfinance
    except ModuleNotFoundError:
        subprocess.check_call([sys.executable,'-m','pip','install','-q','yfinance>=0.2.40'])
''')
code(code_source)
nb.cells[-1].metadata.jupyter = {'source_hidden': True}
code('''import matplotlib.pyplot as plt
from IPython.display import display, Markdown
import sklearn
print('pandas',pd.__version__,'scikit-learn',sklearn.__version__)
open_px, close_px, yield_pct = load_prices('data')
manifest=json.loads(Path('data/manifest.json').read_text(encoding='utf-8'))
print('Snapshot source:', manifest['source'], '| yfinance', manifest['yfinance_version'])
for filename, digest in manifest['sha256'].items():
    print(filename, digest)
print('Rows:',len(close_px),'available:',close_px.index.min().date(),'-',close_px.index.max().date())
display(close_px.loc[['2026-09-30']].round(2))
print('First October opening for the September exit:', open_px.loc['2026-10':].index[0].date())''')
md('''## 3. Six features and the prediction target

We give the random forest six pieces of information about each sector. All are calculated at the **previous month-end close**, before we buy anything.

| Feature | What it tells us |
|:--|:--|
| Return over 1 month | How the sector has performed recently |
| Return over 3 months | Whether recent strength has lasted |
| Return over 6 months | The longer momentum trend |
| Volatility over 63 trading days | How widely daily returns have varied |
| Distance from the 200-day moving average | Whether the price is above or below its longer trend |
| 3-month return relative to SPY | Whether the sector has recently beaten the broad market |

We chose a small set of familiar measures rather than dozens of indicators. With only a limited number of independent investment months, extra features can make the forest fit historical noise.

**What does the model predict?** It estimates the chance that a sector will beat SPY over the next **first-opening-to-first-opening** holding period. A label of **1** means the sector beats SPY; **0** means it does not. Beating SPY does not necessarily mean making money. For example, a 2% loss beats SPY if SPY loses 4%.

Each month supplies nine sector observations. Those observations share the same market conditions, so they are not nine independent months.''')
code('''panel=make_panel(open_px,close_px,yield_pct)
print('Complete rows:',len(panel),'months:',panel.month.nunique())
assert len(panel)==1269 and panel.month.nunique()==141
assert np.isfinite(panel[list(FEATURES)].to_numpy()).all()
display(panel[['month','ticker','signal_date','entry_date','exit_date',*FEATURES,'label']].head(12))''')
md('''## 4. Walk-forward model selection: prediction quality first

A forest can fit past data well and still predict poorly. To limit that risk, we compare only **four predefined models**. They use either 100 or 200 trees. The shallow versions allow a maximum tree depth of 3 and at least 20 observations per leaf. The deeper versions use a depth of 5 and at least 15 observations per leaf. We choose among these settings **before** examining the final test.

Each month during validation, the model trains on outcomes already known and predicts the nine sectors. We judge the predictions with the **Brier score**. It compares a forecast probability with what actually happened. A lower score means better probability forecasts. We use this measure instead of choosing the model that happened to earn the most money in validation, which might reward a lucky trade.

We also compare the forest with a very simple forecast: the fraction of past sector observations that beat SPY. If the forest cannot improve on that historical frequency, its extra complexity may not help.

Our main model uses all completed past outcomes (an expanding window). As a check, we also try training on only the most recent four years. We report that comparison but do not change the chosen method after seeing final-test returns. A fixed random seed helps us reproduce the calculations.''')
code('''name,chosen_params,validation_table=choose_model(panel)
print('Locked model:',name,chosen_params)
display(validation_table.round(4))
valid_forecasts,_=walkforward(panel,*VALIDATION,chosen_params)
rolling_forecasts,_=walkforward(panel,*VALIDATION,chosen_params,rolling_months=48)
window_results=pd.DataFrame({'training_window':['Expanding','Rolling 48 months'],
    'validation_Brier':[brier_score_loss(valid_forecasts.label,valid_forecasts.probability),
                        brier_score_loss(rolling_forecasts.label,rolling_forecasts.probability)]})
display(window_results.round(4))
assert valid_forecasts.month.max()=='2021-11'
assert rolling_forecasts.training_months.max()==48
print('Lowest validation Brier among the four forests:', round(validation_table.brier.min(),4))
print('Historical-frequency benchmark:', round(validation_table.naive_brier.iloc[0],4))''')
md('''All four forests had **worse validation Brier scores** than the simple historical-frequency forecast. Among the four forests, the shallow 100-tree model had the lowest score. We kept it because our rule was to select the best of the four predefined forests, not to redesign the experiment after seeing an unfavourable result.\n\n## 5. Lock the model and predict January 2022–September 2026

We now apply that choice to the 57-month final test. The six features, forest settings and trading rules remain unchanged.

Before every prediction, the notebook checks the dates of the training outcomes. A label can enter training only when its holding period has finished. For example, the January 2022 forecast cannot learn from the unfinished December 2021 position. These checks make the test more credible, though they cannot guarantee that past patterns will continue.''')
code('''final_forecasts,feature_importance=walkforward(panel,*TEST,chosen_params)
assert audit(panel,final_forecasts)
print('PASS: 57 final monthly forecasts, 513 sector-level predictions. All training labels were known at the signal date.')
display(final_forecasts.head(9))''')
md('''## 6. Three investment strategies and transaction costs

We compare three ways to invest on exactly the same dates:

**Random forest:** buy the three sectors with the highest predicted chances of beating SPY. We still buy three sectors if all predicted chances are below 50%.

**Six-month momentum:** buy the three sectors that earned the highest returns over the preceding six months. This tests whether a simple rule works as well as machine learning.

**SPY buy-and-hold:** buy SPY once and keep it. This is our broad-market comparison.

For the two sector strategies, we start each month with a target of **one-third in each selected ETF**. The weights change while we hold the funds. Rebalancing can therefore involve trades even when we keep the same three sectors.

Trading reduces what an investor keeps. We assume **7.5 basis points (0.075%) per dollar bought or sold**, including the first purchases. For example, buying $10,000 costs $7.50 under this assumption. Selling the same amount would cost another $7.50. We charge costs only on amounts actually traded and pay them from the portfolio itself.

The final holdings are valued, not sold, so there is no extra closing-sale fee. The cost is an assumption, not a verified historical rate. We also test 0, 5, 10 and 20 basis points to see whether our conclusions depend on it.''')
code('''forest_picks=select(panel,final_forecasts,'forest')
momentum_picks=select(panel,final_forecasts,'momentum')
spy_picks={mo:('SPY',) for mo in forest_picks}
strategies={
 'Random forest':simulate(panel,forest_picks,bps=COST_BPS),
 'Six-month momentum':simulate(panel,momentum_picks,bps=COST_BPS),
 'SPY buy-and-hold':simulate(panel,spy_picks,bps=COST_BPS,spy=True)
}
assert all(len(x)==57 for x in strategies.values())
assert all(x.index.equals(strategies['Random forest'].index) for x in strategies.values())
print('PASS: identical 57-month investment horizons, cost and drift accounting')
display(pd.DataFrame({'Forest':pd.Series(forest_picks),'Momentum':pd.Series(momentum_picks)}).head(12))''')
md('''## 7. Performance and downside risk

A higher return is not enough to make an investment strategy better. We also want to know how much its value moved and how far it fell.

- **Annual compound return (CAGR)** describes the average yearly growth of the portfolio, allowing for compounding.
- **Volatility** measures how much monthly returns vary. We convert it to an annual figure by multiplying the monthly standard deviation by the square root of 12.
- **Sharpe ratio** compares the return above a risk-free-rate proxy with the amount of risk taken. We use the Treasury quote known at each signal date, converted to a monthly rate. Higher is better, all else equal.
- **Maximum drawdown** is the largest fall from a previous portfolio peak to a later low. It shows how painful a downturn could have been.

The charts follow **$10,000 invested** in each strategy after the assumed trading costs. We include the initial $10,000 value so a loss in the first month also counts. Drawdowns use monthly valuation dates; a sharp decline between those dates may be missed.''')
code('''performance=pd.DataFrame({k:metrics(v) for k,v in strategies.items()}).T
performance_table = performance.rename(columns={
    'CAGR': 'Annual return', 'volatility': 'Annual volatility', 'sharpe': 'Sharpe',
    'max_monthly_drawdown': 'Maximum drawdown', 'total_return': 'Total return',
    'annual_turnover': 'Annual turnover (x)'})
display(performance_table.style.format({
    'Annual return':'{:.2%}', 'Annual volatility':'{:.2%}', 'Sharpe':'{:.3f}',
    'Maximum drawdown':'{:.2%}', 'Total return':'{:.2%}', 'Annual turnover (x)':'{:.2f}'}))
values=pd.DataFrame({k:v.nav.to_numpy()*10000 for k,v in strategies.items()},
                    index=strategies['Random forest'].valuation_date)
values.index.name='Valuation date'
first_open=panel.loc[panel.month=='2022-01','entry_date'].iloc[0]
values=pd.concat([pd.DataFrame({k:[10000.] for k in values.columns},
                               index=pd.DatetimeIndex([first_open],name='Valuation date')),values])
assert np.allclose(values.iloc[0].to_numpy(),10000)
ax=values.plot(figsize=(11,5),title='Growth of $10,000, after costs')
ax.set_ylabel('Portfolio value (USD)');ax.grid(alpha=.2);plt.tight_layout();plt.show()
drawdowns=values.div(values.cummax()).sub(1)*100
assert all(np.isclose(drawdowns[k].min()/100,performance.loc[k,'max_monthly_drawdown'])
           for k in values.columns), 'Drawdown chart differs from risk table'
ax=drawdowns.plot(figsize=(11,4),title='Drawdown at monthly valuation dates')
ax.set_ylabel('Drawdown (%)');ax.grid(alpha=.2);plt.tight_layout();plt.show()''')
md('''SPY ended with the most money and the highest Sharpe ratio. Momentum had the smallest peak-to-trough decline. The forest beat momentum in return but suffered a much deeper drawdown, losing about a quarter of its value from its previous peak.

The forest also traded heavily: its annual buys and sells totalled about **12.7 times** its portfolio value. More trading means more exposure to transaction costs. SPY needed only its first purchase.

## 8. Does the forest actually predict better?

Investment returns and forecast quality answer different questions. A few large winning trades could increase wealth even when many predictions are wrong.

We therefore check three things. The **Brier score** measures how well predicted probabilities match outcomes. The **top-three hit rate** asks how often the selected sectors beat SPY. We compare that hit rate with the average result of choosing three sectors at random in the same months.

We also check **calibration**: when a model gives events a certain probability, do they happen about that often? We group forecasts into five probability ranges. The random-selection reference helps interpret the hit rate; it is not a simulated investment strategy.''')
code('''quality,calibration=forecast_diagnostics(final_forecasts)
quality['brier_skill_vs_historical_frequency']=1-quality['brier']/quality['naive_brier']
display(pd.DataFrame([quality],index=['Final test']).round(4))
display(calibration.round(3))
valid_bins=calibration.dropna(subset=['mean_probability','observed_frequency'])
fig,ax=plt.subplots(figsize=(7,5))
ax.plot([0,1],[0,1],ls='--',color='grey',label='Perfect calibration')
ax.scatter(valid_bins.mean_probability,valid_bins.observed_frequency,s=60,label='Forest')
for row in valid_bins.itertuples():
    ax.annotate(f'n={row.n}', (row.mean_probability,row.observed_frequency),
                xytext=(7,-12), textcoords='offset points')
ax.set(xlim=(0,1),ylim=(-.02,1.04),xlabel='Mean forecast probability',
       ylabel='Observed outperform frequency',title='Probability calibration, final period')
ax.legend();ax.grid(alpha=.2);plt.tight_layout();plt.show()''')
md('''Most predictions were close to a 50% chance of beating SPY. Of **513 forecasts**, **509** fell in the 40–60% range. Their average forecast was **48.3%**, while **46.4%** actually beat SPY.

The other two occupied ranges held just two observations each. That is too little evidence to judge how well the forest estimates unusually high or low probabilities. The calibration chart is therefore most informative near 50%.

## 9. Cost sensitivity and stability

We rerun the **same sector selections** at five assumed trading costs. This shows how much the results depend on the cost assumption. We do not pick the cost that makes the forest look best.

We also show **feature importance**, averaged across the forests fitted during the final period. Importance describes which features the trees used most often to separate observations. It does not prove those features caused returns or made the forecasts accurate.''')
code('''grid=[]
for bps in [0,5,7.5,10,20]:
    for name,picks,is_spy in [('Random forest',forest_picks,False),
                              ('Six-month momentum',momentum_picks,False),
                              ('SPY buy-and-hold',spy_picks,True)]:
        res=metrics(simulate(panel,picks,bps=bps,spy=is_spy))
        grid.append({'one_way_cost_bps':bps,'strategy':name,**res})
cost_table=pd.DataFrame(grid)
display(cost_table.pivot(index='one_way_cost_bps',columns='strategy',values='CAGR').style.format('{:.2%}'))
ax=feature_importance[list(FEATURES)].mean().sort_values().plot.barh(figsize=(8,4),
      title='Average sequential forest feature importance')
ax.set_xlabel('Mean impurity-based importance');plt.tight_layout();plt.show()''')
md('''SPY led at every tested cost, including zero costs. The forest beat momentum at all five rates, but its heavier trading reduced its returns more as costs rose.

The forest relied most on the one-month return and 63-day volatility when splitting observations. That describes the fitted trees; it does not show that these measures can reliably forecast the next month.

## 10. How uncertain are the differences?

The forest earned slightly more than momentum in our final test. But could that lead have come from the particular months we observed?

To explore this, we repeatedly draw **groups of six consecutive months** from the test period and recalculate the average return difference. Keeping months together preserves some short-term relationships in market returns. This method is called a **six-month circular block bootstrap**.

From 2,000 such resamples, we estimate approximate **95% intervals** for the mean monthly return differences. We use the same method to examine whether the forest's top-three hit rate beats a random three-sector selection. These intervals measure sampling uncertainty, not guaranteed future results.

The table reports **percentage-point differences per month**, not annual compound returns. It uses paired returns for the same months. We report the uncertainty but do not use it to change the model.''')
code('''lift_by_month=top3_monthly_lift(final_forecasts)
bootstrap_tests={
 'Forest minus momentum return':block_bootstrap_ci(
      strategies['Random forest'].return_net.to_numpy()-
      strategies['Six-month momentum'].return_net.to_numpy()),
 'Forest minus SPY return':block_bootstrap_ci(
      strategies['Random forest'].return_net.to_numpy()-
      strategies['SPY buy-and-hold'].return_net.to_numpy()),
 'Top-three hit-rate lift vs random':block_bootstrap_ci(lift_by_month.to_numpy())
}
uncertainty=pd.DataFrame(bootstrap_tests).T
intervals_pp = 100 * uncertainty[['mean_monthly_difference','ci_low','ci_high']]
intervals_pp.columns = ['Mean (pp)', 'Lower 95% (pp)', 'Upper 95% (pp)']
display(intervals_pp.round(2))
print('Approximate 95% intervals from 2,000 draws of six-month blocks.')''')
md('''## 11. Changing market conditions and what the findings mean

A model can do well in one market and poorly in another. We therefore show the returns for each calendar year rather than rely only on the total result. The entry for **2026 covers January to September**, not a full year.

This comparison helps us see when the strategies did well or badly. It does not justify changing the model after seeing the test. We use these yearly results to describe what happened, not to choose a better-looking test period.

A model can make reasonable predictions yet earn less than SPY. It can also earn more over a short sample without having found a reliable pattern. We need to consider returns, risk, prediction quality and trading costs together.''')
code('''monthly=pd.DataFrame({name:out.return_net.to_numpy() for name,out in strategies.items()},
    index=pd.PeriodIndex(strategies['Random forest'].index,freq='M'))
annual=monthly.groupby(monthly.index.year).agg(lambda x:(1+x).prod()-1)
display(annual.rename_axis('Investment year').style.format('{:.2%}'))
print('The 2026 entry covers only the nine months from January through September.')
fr=performance.loc['Random forest','CAGR']; mo=performance.loc['Six-month momentum','CAGR']
spy=performance.loc['SPY buy-and-hold','CAGR']
forest_before_2026 = (1 + monthly.loc[:'2025-12', 'Random forest']).prod() - 1
momentum_before_2026 = (1 + monthly.loc[:'2025-12', 'Six-month momentum']).prod() - 1
conclusion = f"""**Was the forest worth using?** Over the full test it earned **{fr:.2%}** a year after costs. Momentum earned **{mo:.2%}** and SPY earned **{spy:.2%}**. The timing matters. Through December 2025 the forest had gained **{forest_before_2026:.1%}**, while momentum had gained **{momentum_before_2026:.1%}**. The forest overtook momentum in the final nine months, when it earned **{annual.loc[2026, 'Random forest']:.1%}**.

**Could it pick winners?** The three selected sectors beat SPY in **{quality['top3_hit_rate']:.1%}** of cases. Random selection would have averaged **{quality['random_top3_reference']:.1%}** across the same months. The Brier score was **{quality['brier']:.4f}**, slightly worse than the historical-frequency forecast of **{quality['naive_brier']:.4f}**. A sector can miss SPY by a small amount or beat it by a large one. The hit rate counts both events equally, while portfolio returns depend on the size of each gain or loss.

**How much confidence is warranted?** All three block-bootstrap intervals include zero. This sample gives little evidence of a repeatable sector-selection advantage. The difference in realised wealth is meaningful to an investor who lived through this period, but 57 monthly decisions provide limited evidence about the next period."""
display(Markdown(conclusion))''')
md('''## 12. Conclusion against the approved aim

We began with a simple question: **does machine learning improve sector selection?** In this historical test, the answer is mixed.

Starting with **$10,000**, the forest finished with **$14,455**, momentum with **$13,293** and SPY with **$17,085**. The forest earned more than momentum, but less than SPY. It also had a deeper maximum monthly drawdown than momentum: **26.52%**, compared with **12.20%**. Higher returns over this test therefore came with greater downside risk.

**Could we expect the forest to beat momentum again?** We do not know. Its average monthly return exceeded momentum by **0.16 percentage points**. But our approximate 95% interval runs from **0.74 points behind** momentum to **1.11 points ahead**. Because the interval includes zero, the evidence is too weak to claim a repeatable advantage. This interval describes uncertainty about the average historical return difference; it is not a probability of winning next time.

The forecast checks also give reason for caution. The forest's probabilities did not improve on a simple past-frequency forecast, and its top-three hit rate was close to the random-selection reference. **Past results cannot guarantee future returns.**

### What limits the conclusion?

We used the nine original sector ETFs, not today's full eleven-sector set. Sector classifications have also changed over time. Dividend-adjusted opening prices approximate reinvested returns, but a real order might fill at another price. Our 7.5-basis-point transaction cost is a modelling assumption; we do not separately estimate spreads, taxes, market impact or commissions. The 13-week Treasury quote is only an approximate risk-free-rate benchmark.

We measured drawdowns at monthly dates, which can miss larger falls within a month. We tested only 57 final investment months, and markets may behave differently in another period. These limits matter more than a small difference in realised returns.

**Reproduce the work.** Run the notebook cells in order and keep the Yahoo Finance data snapshot and its SHA-256 manifest. Check any errors or unusual prices instead of silently removing them. The automated tests use artificial examples to check the code; the investment findings come from saved Yahoo Finance data.

**Sources.** We used the CSCI E-278 Fall 2026 syllabus, Modules I–IV and the course notebooks on walk-forward testing, random forests and portfolio risk. We reviewed the sample final project for presentation only; we did not copy its work. Market prices and 13-week Treasury yields came from Yahoo Finance using yfinance 1.8.0. The saved snapshot's three CSV hashes appear in section 2; that original snapshot has no recorded retrieval timestamp.

**Methods and documentation.** [Yahoo Finance](https://finance.yahoo.com/) · [yfinance price download](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) · [scikit-learn random forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) · [Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html) · [William F. Sharpe, The Sharpe Ratio (1994)](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm).''')
nbf.validate(nb)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=root/'notebooks'/'Finance_with_ML_CSCI_E278.ipynb')
out = parser.parse_args().output
nbf.write(nb,out)
print('Created',out,len(nb.cells),'cells')
