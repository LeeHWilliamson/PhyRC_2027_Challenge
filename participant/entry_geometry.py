"""Experimental public RGB-D entry-region diagnostic. Not a collision certificate."""
import numpy as np
from garment_opening import inspect_opening
from approach_mapping import free_space_evidence
from human_localization import localize
from hand_localization import propose_hands

def unit(x):
    x=np.asarray(x,float)
    return x/max(np.linalg.norm(x),1e-9)

def hand_shapes(obs,matrix,hfov,model,reference,return_samples=False):
    """Estimate visible fist extents and proximal arm axis; retain unknowns."""
    r=localize(obs,matrix,hfov,model)
    if r["geometry_hold"]: return []
    f=unit(reference["forward_xy"])
    proposals=propose_hands(r,reference["head_proxy_world_m"],f)
    out=[]
    for h in reference["hands"]:
        c=np.asarray(h["center_world_m"])
        ps=[p for p in proposals if p["side"]==h["side"] and
            np.linalg.norm(np.asarray(p["center_world_m"])-c)<.07]
        if not ps: continue
        p=min(ps,key=lambda x:np.linalg.norm(np.asarray(x["center_world_m"])-c))
        q=r["points"][p["indices"]]
        _,ix=np.unique(np.floor(q/.005).astype(int),axis=0,return_index=True)
        q=q[ix]
        if len(q)<8: continue
        delta=r["points"]-c
        along=delta[:,:2]@f
        side=delta[:,:2]@np.array([-f[1],f[0]])
        arm=r["points"][(along<-.04)&(along>-.20)&(abs(side)<.065)&(abs(delta[:,2])<.10)]
        if len(arm)<8: continue
        proximal=np.median(arm,axis=0)
        axis=unit(c-proximal)
        lateral=unit(np.cross([0,0,1],axis))
        if np.linalg.norm(lateral)<.5: continue
        vertical=unit(np.cross(axis,lateral))
        basis=np.stack([axis,lateral,vertical],axis=1)
        local=(q-c)@basis
        lo,hi=np.percentile(local,[2,98],axis=0)
        center=c+basis@((hi+lo)/2)
        # Visible surface bounds are lower bounds; add provisional padding.
        radii=np.maximum((hi-lo)/2,.012)+.010
        out.append(dict(side=h["side"],center_world_m=center.tolist(),axis_world=axis.tolist(),
            basis=basis.tolist(),radii_m=radii.tolist(),visible_points=len(q),
            proximal_proxy_world_m=proximal.tolist(),leading_proxy_world_m=(center+axis*radii[0]).tolist(),
            status="provisional_visible_surface",cameras=p["cameras"]))
        if return_samples:
            out[-1]["samples_world_m"]=q
            out[-1]["sample_sources"]=r["sources"][p["indices"]]
    return out

def fuse_hand_shapes(frames,reference,bilateral=True):
    """Fuse static, same-episode observations in world coordinates.

    Equal spatial voxel weighting; reject distant points and incoherent axes.
    Preserve raw fits, per-camera pixel counts and size-prior adjustments.
    """
    out=[]
    for h in reference["hands"]:
        side=h["side"]; anchor=np.asarray(h["center_world_m"],float)
        rows=[(frame,row) for frame,shapes in frames for row in shapes if row["side"]==side]
        if not rows: continue
        axes=np.asarray([row["axis_world"] for _,row in rows])
        axis=unit(np.median(axes,axis=0))
        rows=[(frame,row) for frame,row in rows if np.asarray(row["axis_world"])@axis>=np.cos(np.deg2rad(25))]
        if not rows: continue
        q=np.concatenate([row["samples_world_m"] for _,row in rows])
        q=q[np.linalg.norm(q-anchor,axis=1)<=.09]
        if len(q)<8: continue
        _,ix=np.unique(np.floor(q/.005).astype(int),axis=0,return_index=True)
        q=q[ix]
        if len(q)<8: continue
        # Robustly remove isolated points, without filling unseen surfaces.
        neighbors=np.zeros(len(q),int)
        for start in range(0,len(q),128):
            neighbors[start:start+128]=np.sum(np.sum((q[start:start+128,None,:]-q[None,:,:])**2,axis=2)<=.018**2,axis=1)
        q=q[neighbors>=3]
        if len(q)<8: continue
        proximal=np.median([row["proximal_proxy_world_m"] for _,row in rows],axis=0)
        lateral=unit(np.cross([0,0,1],axis))
        if np.linalg.norm(lateral)<.5: continue
        vertical=unit(np.cross(axis,lateral))
        basis=np.stack([axis,lateral,vertical],axis=1)
        lo,hi=np.percentile((q-anchor)@basis,[2,98],axis=0)
        center=anchor+basis@((lo+hi)/2)
        radii=np.maximum((hi-lo)/2,.012)+.010
        sources=np.concatenate([row["sample_sources"] for _,row in rows])
        cameras=sorted(set(sources[:,0].tolist()))
        out.append(dict(side=side,center_world_m=center.tolist(),axis_world=axis.tolist(),
            basis=basis.tolist(),radii_m=radii.tolist(),raw_radii_m=radii.tolist(),
            visible_points=len(q),frames=len(rows),source_frames=[frame for frame,_ in rows],
            cameras=cameras,camera_pixel_counts={str(k):int((sources[:,0]==k).sum()) for k in cameras},
            proximal_proxy_world_m=proximal.tolist(),
            leading_proxy_world_m=(center+axis*radii[0]).tolist(),
            status="provisional_fused_surface",bilateral_prior_applied=False))
    if bilateral and len(out)==2:
        strong,weak=sorted(out,key=lambda h:(len(h["cameras"]),h["visible_points"]),reverse=True)
        if strong["visible_points"]>=30 and (len(weak["cameras"])<len(strong["cameras"]) or weak["visible_points"]<.6*strong["visible_points"]):
            # Conservative size floor only; never copy the opposite pose.
            raw=np.asarray(weak["raw_radii_m"])
            corrected=np.maximum(raw,.90*np.asarray(strong["raw_radii_m"]))
            weak["radii_m"]=corrected.tolist()
            weak["bilateral_prior_applied"]=bool(np.any(corrected>raw+1e-9))
            weak["bilateral_prior_source_side"]=strong["side"]
            weak["leading_proxy_world_m"]=(np.asarray(weak["center_world_m"])+np.asarray(weak["axis_world"])*corrected[0]).tolist()
    return out

def opening_frame(rim,forward):
    """PCA plane; normal points toward the person, not into the garment."""
    rim=np.asarray(rim,float)
    _,ix=np.unique(np.floor(rim/.006).astype(int),axis=0,return_index=True)
    rim=rim[ix]
    if len(rim)<12: raise ValueError("insufficient rim voxels")
    c=rim.mean(0)
    _,s,v=np.linalg.svd(rim-c,full_matrices=False)
    if s[1]/np.sqrt(len(rim))<.008: raise ValueError("rim nearly linear")
    n=v[-1]
    if n@np.r_[forward,0.]>0: n=-n
    x=unit(np.cross([0,0,1],n))
    if np.linalg.norm(x)<.5: raise ValueError("opening plane nearly horizontal")
    y=unit(np.cross(n,x))
    return c,np.stack([x,y,n],axis=1),float(s[-1]/np.sqrt(len(rim)))

def hull(points):
    """Convex OUTER bound only; concavities are not assumed traversable."""
    p=sorted(set(map(tuple,points)))
    def cross(a,b,c):
        # Scalar 2D determinant; compatible with NumPy versions requiring 3D cross products.
        u=np.subtract(b,a); v=np.subtract(c,a)
        return u[0]*v[1]-u[1]*v[0]
    def half(seq):
        out=[]
        for q in seq:
            while len(out)>1 and cross(out[-2],out[-1],q)<=0: out.pop()
            out.append(q)
        return out
    return np.asarray(half(p)[:-1]+half(p[::-1])[:-1])

def inside_hull(p,poly):
    if len(poly)<3: return np.zeros(len(p),bool)
    a=poly; b=np.roll(poly,-1,axis=0)
    d=b-a; q=p[:,None,:]-a
    return np.all(d[:,0]*q[:,:,1]-d[:,1]*q[:,:,0]>=-1e-9,axis=1)

def estimate(obs,matrix,hfov,model,reference,shapes,res=.005,depth=.06,view="rim_normal"):
    evidence={}
    rim,proposals=inspect_opening(obs,matrix,hfov,model,evidence)
    report=dict(status="uncertain",rim=rim,hands=shapes,
        limitation="Convex outer bound and sampled visible clearance only; no verified aperture or sleeve path.")
    if rim["status"]!="provisional": return report,None
    selected=next(p for p in proposals if p["center_world_m"]==rim["selected"]["center_world_m"])
    ids=set(map(tuple,selected["sources"]))
    p=evidence["points"]; gold=evidence["gold"]
    q=p[np.array([tuple(s) in ids for s in evidence["sources"]])]
    try: c,b,roughness=opening_frame(q,reference["forward_xy"])
    except ValueError as e:
        report["reason"]=str(e); return report,None
    rim_basis=b.copy()
    if view=="hand_approach":
        if not shapes:
            report["reason"]="no observed hand axes"; return report,None
        n=-unit(np.mean([h["axis_world"] for h in shapes],axis=0))
        x=unit(np.cross([0,0,1],n)); y=unit(np.cross(n,x))
        if np.linalg.norm(x)<.5:
            report["reason"]="degenerate approach frame"; return report,None
        b=np.stack([x,y,n],axis=1)
    elif view!="rim_normal": raise ValueError("unknown projection view")
    local=(p-c)@b; edge=(q-c)@b
    poly=hull(edge[:,:2])
    lo=edge[:,:2].min(0)-.015; hi=edge[:,:2].max(0)+.015
    # Include actual projected hand silhouettes, even when far outside the rim.
    for h in shapes:
        loc=(np.asarray(h["center_world_m"])-c)@b
        axis=np.asarray(h["axis_world"])@b
        target=loc[:2]-loc[2]*axis[:2]/axis[2] if abs(axis[2])>.25 else loc[:2]
        hb=np.asarray(h["basis"]); hr=np.asarray(h["radii_m"])
        radius=np.sqrt(np.diag(b[:,:2].T@hb@np.diag(hr**2)@hb.T@b[:,:2]))
        lo=np.minimum(lo,target-radius-.02); hi=np.maximum(hi,target+radius+.02)
    if np.any(hi-lo>1.): report["reason"]="implausible aperture extent"; return report,None
    xs=np.arange(lo[0],hi[0]+res,res); ys=np.arange(lo[1],hi[1]+res,res)
    uv=np.stack(np.meshgrid(xs,ys),axis=-1); flat=uv.reshape(-1,2)
    inside=inside_hull(flat,poly)
    # Inspect both sides of the plane, since inward folds may cross it.
    # Only a thin local entry corridor, not the full interior of the shirt.
    # In oblique view include the entire observed rim depth range; otherwise
    # a tilted rim can hide folds outside a fixed plane-centered slab.
    zlo=min(-depth,float(edge[:,2].min())-depth) if view=="hand_approach" else -depth
    zhi=max(depth,float(edge[:,2].max())+depth) if view=="hand_approach" else depth
    near=local[(local[:,2]>=zlo)&(local[:,2]<=zhi)&~gold]
    blocked=np.zeros(len(flat),bool)
    for chunk in np.array_split(near,max(1,int(np.ceil(len(near)/128)))):
        if len(chunk):
            blocked|=np.any(np.sum((flat[:,None,:]-chunk[None,:,:2])**2,axis=2)<=.012**2,axis=1)
    visible=inside.copy()
    for z in np.linspace(zlo,zhi,max(5,int(np.ceil((zhi-zlo)/.03))+1)):
        world=c+np.column_stack([flat,np.full(len(flat),z)])@b.T
        visible &= free_space_evidence(world,obs,matrix,hfov,margin=.015)
    state=np.zeros(len(flat),np.uint8) # 0 outside, 1 unknown, 2 observed clear, 3 fabric
    state[inside]=1; state[inside&visible]=2; state[inside&blocked]=3
    entries=[]
    for h in shapes:
        hc=np.asarray(h["center_world_m"]); hb=np.asarray(h["basis"]); hr=np.asarray(h["radii_m"])
        # Project ellipsoid into plane, then rasterize its full silhouette.
        cov=b[:,:2].T@hb@np.diag(hr**2)@hb.T@b[:,:2]
        inv=np.linalg.inv(cov)
        radius=np.sqrt(np.diag(cov))
        dx=np.arange(-np.ceil(radius[0]/res),np.ceil(radius[0]/res)+1,dtype=int)
        dy=np.arange(-np.ceil(radius[1]/res),np.ceil(radius[1]/res)+1,dtype=int)
        offsets=np.stack(np.meshgrid(dx,dy),axis=-1).reshape(-1,2)
        d=offsets*res
        offsets=offsets[np.einsum("ni,ij,nj->n",d,inv,d)<=1.]
        image=state.reshape(uv.shape[:2]); feasible=np.ones_like(image,bool)
        possible=np.ones_like(image,bool)
        yy,xx=np.indices(image.shape)
        for ox,oy in offsets:
            x=xx+ox; y=yy+oy
            valid=(x>=0)&(x<len(xs))&(y>=0)&(y<len(ys))
            v=image[np.clip(y,0,len(ys)-1),np.clip(x,0,len(xs)-1)]
            feasible &= valid&(v==2)
            possible &= valid&((v==1)|(v==2))
        loc=(hc-c)@b
        # Project along observed forearm axis to the rim plane.
        axis=np.asarray(h["axis_world"])@b
        target=loc[:2]-loc[2]*axis[:2]/axis[2] if abs(axis[2])>.25 else loc[:2]
        row=dict(side=h["side"],projected_center_m=target.tolist(),plane_standoff_m=float(loc[2]),
            axis_normal_angle_deg=float(np.degrees(np.arccos(np.clip(abs(axis[2]),0,1)))),
            projection_mode="axis_intersection" if abs(axis[2])>.25 else "orthogonal_only_grazing_axis",
            projected_covariance_m2=cov.tolist(),clear_centers=int(feasible.sum()),
            possible_centers=int(possible.sum()))
        for label,mask in (("observed_clear",feasible),("unknown_permitted",possible)):
            candidates=uv[mask]
            if len(candidates):
                best=candidates[np.argmin(np.linalg.norm(candidates-target,axis=1))]
                row[label]=dict(center_m=best.tolist(),alignment_delta_m=(best-target).tolist(),
                    distance_m=float(np.linalg.norm(best-target)))
        entries.append(row)
    report.update(status="provisional",view=view,origin_world_m=c.tolist(),basis=b.tolist(),
        rim_basis=rim_basis.tolist(),corridor_depth_bounds_m=[zlo,zhi],
        rim_plane_rms_m=roughness,outer_hull_m=poly.tolist(),resolution_m=res,
        corridor_half_depth_m=depth,entries=entries,
        cell_counts={str(k):int((state==k).sum()) for k in range(4)})
    return report,dict(x=xs,y=ys,state=state.reshape(uv.shape[:2]),rim=edge,cloth=local,
                       sources=evidence["sources"],gold=gold)
