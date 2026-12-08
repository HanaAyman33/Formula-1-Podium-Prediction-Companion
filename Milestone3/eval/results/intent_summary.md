# Intent classification: rule-based vs embedding similarity

Labelled set: 70 questions, 7-7 per intent, worded differently from the classifier examples.

Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, minimum score 0.5, margin 0.02.

| Method | Accuracy | Asks to rephrase | ms / question |
| --- | --- | --- | --- |
| rules | 94.3% | 2.9% | 1.4 |
| embedding | 85.7% | 10.0% | 16.3 |
| hybrid | 95.7% | 0.0% | 0.5 |

| Intent | rules | embedding | hybrid |
| --- | --- | --- | --- |
| driver_stats | 71% | 71% | 86% |
| constructor_stats | 100% | 100% | 100% |
| head_to_head | 86% | 86% | 86% |
| race_result | 100% | 86% | 100% |
| circuit_info | 100% | 86% | 100% |
| qualifying | 100% | 86% | 100% |
| pit_stops | 100% | 86% | 100% |
| season_history | 86% | 57% | 86% |
| out_of_scope | 100% | 100% | 100% |
| predict_podium | 100% | 100% | 100% |

## Errors: rules

- gold `driver_stats`, predicted `unclear`: Where does Esteban Ocon usually end up at the Hungaroring on average?
- gold `driver_stats`, predicted `unclear`: How has Lewis Hamilton performed at Silverstone over the years?
- gold `head_to_head`, predicted `qualifying`: Who won the qualifying duel Ocon or Perez at Force India?
- gold `season_history`, predicted `out_of_scope`: Who topped the points in the 2011 season?

## Errors: embedding

- gold `driver_stats`, predicted `unclear`: How many Grands Prix did Nico Rosberg win across his whole career?
- gold `driver_stats`, predicted `circuit_info`: How has Lewis Hamilton performed at Silverstone over the years?
- gold `head_to_head`, predicted `unclear`: Pit Sainz against Norris: who had more finishes ahead?
- gold `race_result`, predicted `qualifying`: Which driver took the chequered flag first at the 2011 Canadian Grand Prix?
- gold `circuit_info`, predicted `unclear`: In what year was the final Grand Prix at Magny-Cours?
- gold `qualifying`, predicted `unclear`: Who climbed the most places at the 2023 Brazilian GP compared to where they started?
- gold `pit_stops`, predicted `unclear`: Which driver spent the least time stationary at the 2019 Brazilian Grand Prix?
- gold `season_history`, predicted `out_of_scope`: Who topped the points in the 2011 season?
- gold `season_history`, predicted `unclear`: Who took the drivers' title in 1994?
- gold `season_history`, predicted `unclear`: Which team ended 2021 with the most points?

## Errors: hybrid

- gold `driver_stats`, predicted `circuit_info`: How has Lewis Hamilton performed at Silverstone over the years?
- gold `head_to_head`, predicted `qualifying`: Who won the qualifying duel Ocon or Perez at Force India?
- gold `season_history`, predicted `out_of_scope`: Who topped the points in the 2011 season?
