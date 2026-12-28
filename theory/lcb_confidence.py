"""Posterior confidence of the LCB rule with k predictive standard deviations per hop
(SM Appendix A.4). Usage: python3 lcb_confidence.py"""
from scipy.stats import norm

print('H   associated k=0.5, 1    any dependence k=0.5, 1')
for H in (1, 2, 4, 7):
    a = [norm.cdf(k) ** H for k in (0.5, 1)]
    b = [max(0.0, 1 - H * (1 - norm.cdf(k))) for k in (0.5, 1)]
    print(f'{H}   {a[0]:.2f}  {a[1]:.2f}              {b[0]:.2f}  {b[1]:.2f}')
