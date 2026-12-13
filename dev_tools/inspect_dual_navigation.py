"""Inspect failed dual navigation allocation without launching Isaac."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"participant"))
from dual_tabletop_navigation import DualTabletopNavigation
from occupancy_nav import Grid

def load(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trial",type=Path,required=True)
    args=p.parse_args()
    folder=args.trial
    report=json.loads((folder/"report.json").read_text())
    initial=load(folder/"initial.npz")
    obs=load(folder/"final.npz")
    c=DualTabletopNavigation(report["params"])
    c.hem=report["diagnostics"]["hem"]
    c.grid=Grid(np.mean(initial["base_pose_world"][:,:2],axis=0),half=7.)
    g=c.grid
    # Recover persistent raw hits from actual saved map. Robot markers
    # obscure a few cells; compare against fresh endpoint RGB-D separately.
    ppm=folder/"debug_views"/"final_occupancy.ppm"
    with ppm.open("rb") as f:
        assert f.readline().strip()==b"P6"
        w,h=map(int,f.readline().split())
        assert f.readline().strip()==b"255"
        im=np.frombuffer(f.read(),np.uint8).reshape(h,w,3)
    im=im[1::3,1::3][::-1].transpose(1,0,2)
    assert im.shape[:2]==g.hits.shape
    saved=np.all(im==[80,38,35],axis=2)
    g.seen=np.any(im!=[52,57,65],axis=2)
    g.observe(obs,c.matrix,c.hfov)
    fresh=g.hits.copy()
    c.generate(obs)
    poses=obs["base_pose_world"][:,:2]
    out={"base_world_xy":poses.tolist(),"saved_hits":int(saved.sum()),"fresh_hits":int(fresh.sum()),"maps":{}}
    for name,hits in (("fresh",fresh),("persistent",fresh|saved)):
        g.hits=hits.copy()
        rows=[]
        for (i,side),goal in c.goals.items():
            for other_label,other in (("initial_partner",poses[1-i]),("parked_partner",c.goals[1-i,-side]["goal_world_xy"])):
                g.inflate(c.clearance,other,max(.48,2*c.clearance))
                start=g.cell(poses[i]); stage=g.cell(goal["stage_world_xy"]); end=g.cell(goal["goal_world_xy"])
                def state(q):
                    if not g.inside(q): return {"outside":True}
                    return dict(raw=bool(g.hits[q]),inflated=bool(g.blocked[q]),partner=bool(g.holder_exclusion[q]))
                blocked=[g.world(q).tolist() for q in g.line(stage,end) if g.inside(q) and g.blocked[q]]
                paths=g.search(poses[i],[stage])
                rows.append(dict(robot=i,side=side,partner=other_label,goal=goal,
                    start_state=state(start),stage_state=state(stage),goal_state=state(end),
                    final_segment_blocked_xy=blocked,stage_reachable=stage in paths,
                    stage_cost=float(paths[stage][0]) if stage in paths else None))
        out["maps"][name]=rows
    print(json.dumps(out,indent=2))
    (folder/"allocation_inspection.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__": main()
