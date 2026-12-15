"""Conservative public-observation hem evidence, not a threading certificate."""
import numpy as np


def vertical_states(metrics, hands, margin=.01, min_samples=8):
    """Distinguish a measured non-straddle from weak or missing evidence."""
    out=[]
    for j,h in enumerate(hands):
        s=None if metrics is None else metrics["sides"][j]
        if s is None or s["samples"]<min_samples:
            out.append("unknown"); continue
        if s["lower_m"]>h[2]+margin: out.append("above")
        elif s["upper_m"]<h[2]-margin: out.append("below")
        elif s["lower_m"]<h[2]<s["upper_m"]: out.append("straddles")
        else: out.append("unknown")
    return out


def persistent_vertical(rows):
    """Three fresh observations must agree on the same hand and direction."""
    if len(rows)<3: return [None,None]
    return [rows[-1][j] if rows[-1][j] in ("above","below")
            and all(r[j]==rows[-1][j] for r in rows[-3:]) else None for j in range(2)]


def longitudinal_sample(points, hands, axes, radii, fitted):
    """Local-frame hem samples, signed positive toward the wrist/shoulder.
    Quantiles describe the visible gold rim only, not the hidden aperture.
    """
    out=[]
    for j,h in enumerate(hands):
        d=points-h
        q=d[(abs(d[:,0])<=.045)&(abs(d[:,2])<=.12)]
        row=dict(samples=int(len(q)),fitted_axis=bool(fitted[j]),state="unknown")
        if len(q)>=8:
            longitudinal=q@axes[j]
            lo,hi=np.percentile(longitudinal,[10,90])
            row.update(lower_m=float(lo),upper_m=float(hi),median_m=float(np.median(longitudinal)),
                       axial_radius_m=float(radii[j]))
            # A narrow visible fragment can be trim on just one side of a hand.
            # Require vertical support on both sides before a strong distal/proximal inference.
            zlo,zhi=np.percentile(q[:,2],[10,90])
            row["vertical_bounds_m"]=[float(zlo),float(zhi)]
            row["bilateral_vertical_support"]=bool(zlo<0<zhi)
            if lo>radii[j]+.01: row["state"]="proximal"
            elif hi<-radii[j]-.01: row["state"]="distal"
            else: row["state"]="overlapping"
        out.append(row)
    return out


def passage_summary(baseline, history):
    """Require a distal baseline and persistent final evidence; unknown is not failure."""
    result=[]
    for j in range(2):
        initial=baseline[j] if baseline else {}
        last=[r["hands"][j] for r in history[-3:]]
        state="uncertain"
        distal=initial.get("state")=="distal"
        if (distal and initial.get("fitted_axis") and len(last)==3
                and all(r["state"]=="proximal" and r.get("fitted_axis") for r in last)):
            state="probable_passage"
        elif (distal and initial.get("fitted_axis") and len(last)==3
              and all(r["state"]=="distal" and r.get("fitted_axis")
                      and r.get("bilateral_vertical_support") for r in last)
              and not any(r["hands"][j]["state"]=="proximal" for r in history)):
            state="probable_nonpassage"
        result.append(dict(side_index=j,state=state,baseline=initial,latest=last[-1] if last else None))
    return result
