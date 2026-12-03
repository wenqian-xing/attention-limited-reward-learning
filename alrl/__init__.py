# -*- coding: utf-8 -*-
"""Shared machinery for the two case studies of
"Attention-Limited Reward Learning: Information-Theoretic Limits of Human
Comparisons".

The package is deliberately small: `graph` holds the comparison-graph
estimators that both Arena analyses use, and `plotstyle` holds the figure
style shared by both case studies.  Analysis entry points live in
`scripts/`.
"""

__all__ = ["graph", "plotstyle"]
