# Evaluation code thread (pasted by owner 2026-12-08)

Host: the exact main-track metric is rnNSE.py in github.com/IPL-UV/ClimX (copy in refs/ClimX/rnNSE.py).
Validity mask is per index: a cell is valid when the population variance (ddof=0) of its ground-truth time series
exceeds 1e-6. Per index: nNSE per valid cell, cosine-latitude weighted mean within each AR6 land region, equal-weight
mean over regions, then equal-weight mean over the 15 indices.
