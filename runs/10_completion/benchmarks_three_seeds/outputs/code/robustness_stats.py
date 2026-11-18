"""Exact small-sample follow-up statistics; no SciPy dependency."""
from itertools import product
from math import comb

def chance_iou(region_size, total=196, selected=40):
    """Expected IoU for a uniform random subset WITHOUT replacement.

    Intersection X ~ Hypergeometric(total, region_size, selected).
    Average the ratio X/(selected+region_size-X), not a ratio of expectations.
    """
    if not 0 <= region_size <= total or not 1 <= selected <= total:
        raise ValueError('Invalid region or selection size')
    denominator = comb(total, selected)
    return sum(comb(region_size, x) * comb(total-region_size, selected-x)
               / denominator * x / (selected+region_size-x)
               for x in range(max(0, selected-(total-region_size)), min(selected, region_size)+1))

def signed_rank_exact(differences):
    """Two-sided Wilcoxon signed-rank via exhaustive sign flips.

    Input integer correct-count differences on the SAME split avoids floating
    point ties. Drop zero differences (Wilcox rule); use average absolute ranks
    for ties, then enumerate all 2**n signs. Assumes symmetry/exchangeability of
    paired seed differences. Conditional on one dataset, not patient uncertainty.
    """
    values = [int(x) for x in differences if x != 0]
    if len(values)>20:raise ValueError('Exact enumeration limited to 20 nonzero pairs')
    if not values:return {'statistic':0.0,'p_two_sided':1.0,'nonzero_pairs':0,'sign_assignments':1}
    ordered=sorted(abs(x) for x in values)
    ranks=[sum(i+1 for i,v in enumerate(ordered) if v==abs(x))/ordered.count(abs(x)) for x in values]
    observed=abs(sum(r if x>0 else -r for x,r in zip(values,ranks)))
    extreme=sum(abs(sum(s*r for s,r in zip(signs,ranks)))>=observed-1e-12
                for signs in product((-1,1),repeat=len(values)))
    positive=sum(r for x,r in zip(values,ranks) if x>0)
    return {'statistic':min(positive,sum(ranks)-positive),
            'p_two_sided':extreme/2**len(values),'nonzero_pairs':len(values),
            'sign_assignments':2**len(values)}
