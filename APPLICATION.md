# Application: Air Conditioners in the United States

**What incidence would we predict, and how much would we trust it?**

| | |
|---|---|
| Predicted US incidence | **36.2%** |
| 80% interval | 26.6% to 50.0% |
| Australian observation used as the anchor | 34.6% (n about 1,966) |
| Wording-only model estimate (never saw the Australian value) | 47.3% |
| Comparable AU/US category pairs used to learn the shift | 75 |

## How it was built
1. Anchor: the Australian value, 34.6%, taken as the starting point on the logit scale (logit -0.64).
2. Shift: 75 categories were measured in both countries with the same wording window. Their incidence moved on average by +0.18 logit points (SD 0.33) from Australia to the US.
   Four ways to predict a category's shift were compared on held-out categories; the rule (simplest within 1 standard error of the best)
   chose S2_by_AU_level: shift depends on how common the category already is in Australia. Its shift for Air Conditioners: +0.02 logit.
3. Blend: the data supported giving 90% weight to the anchor and 10% to the wording-only model estimate.
4. Interval: the spread of held-out errors gives a half-width of 0.37 logit points; the interval is then widened so it spans the
   predictions of all four shift models (they differ from one another by 5 points).

## Trust statement
Reasonable. The anchor and the wording-only model broadly agree, and the anchor method was validated on comparable categories.
The interval is calibrated on typical comparable categories. The factors listed below cannot be tested with those pairs, so for this
product the true uncertainty is probably somewhat larger than the interval shows; read it as a floor, not a ceiling.
It is narrower than the model-only interval (28 points) because a measured value in a neighbouring market tells us more than wording alone.

## What the estimate does not see
* Climate and housing stock: a large share of US homes already have air conditioning, so purchases are mostly replacements, which
  could move the incidence away from the average category's shift in either direction.
* Owner versus renter mix and who buys the unit (a landlord, a tenant, a builder) differ between the countries.
* Price points and product mix (window units, portable, central systems) differ, and the question says 'for your home' over 2 years.
* The pairs: only 7 are home durables, so a home-durable-specific shift rests on very few categories.
* One survey wave and one question wording: nothing here describes change over time.
* The US LLM prior is assumed equal to the Australian one.

## Recommendation
The sales threshold(s) 25%, 50% lie inside or within 3 points of the interval. If the real cut-off is among them, run a real US incidence test:
it would replace the largest remaining uncertainty (the category-specific shift) with a measurement, leaving only survey noise.

Full report, tables and pictures: `outputs/Step_9_Prediction_AirCon_USA/`.
