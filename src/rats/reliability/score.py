"""R(t) = sum_k w_k * s_k(t), plus the two hard rules."""

def reliability_score(s, weights):
    return float(sum(weights[k] * s[k] for k in weights))

def hard_rules(gap, anomaly_flag, T_out):
    """Returns dict of overrides: force_fallback (camera dead > T_out), no_normal (implausible jump)."""
    return {"force_fallback": gap > T_out, "no_normal": bool(anomaly_flag)}
