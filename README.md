**English** · [Русский](README.ru.md)

# DualDock · One target or two?

A molecule that scores well for one protein may score poorly for another. DualDock asks whether considering both proteins from the start increases the fraction of candidates that meet the study criteria for both.

**This repository contains a research protocol and a draft manuscript.** The [primary results table](report/manuscript.tex#L642) is still a placeholder. The question above remains open in this version of the study.

## Reading the study

| Question | Document |
| --- | --- |
| What did the team set out to test? | [Research question and definitions · Russian](docs/goal.md) |
| Which outcomes were specified in advance? | [Preregistration document · English](docs/preregistration.md) |
| How will the comparisons be assessed? | [Statistical analysis plan · English](docs/statistical_analysis_plan.md) |
| What could the study establish? | [Limitations · English](report/chapters/06_limitations.tex) |

Maksim Kleshchenok wrote a [Python tool](https://github.com/gulldan/SWW2026/commit/877cb4213d8cfa2916df42cea1c0f12a3706b1c5) to check the study documentation against the code and configuration files.

The [manuscript source](report/manuscript.tex) credits the SWW2026 Workshop Team. The study uses computational predictions. A candidate that passes a score threshold still needs independent experimental evidence of binding.

[Project documentation](docs/README.md) · [Original technical guide](GUIDE.md)
