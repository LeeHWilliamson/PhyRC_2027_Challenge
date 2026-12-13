"""Human-only synchronized contact overlays. Never imported by policy."""
import json
import numpy as np
from geometry import rotation_wxyz
from overlay_grasp_targets import project, marker

def line(im,a,b,color):
    if not np.isfinite([a,b]).all(): return
    n=min(4096,max(2,int(np.linalg.norm(b-a))+1))
    p=np.rint(np.linspace(a,b,n)).astype(int)
    h,w=im.shape[:2]
    p=p[(p[:,0]>=0)&(p[:,0]<w)&(p[:,1]>=0)&(p[:,1]<h)]
    im[p[:,1],p[:,0]]=color

def ppm(path,im):
    h,w=im.shape[:2]
    with path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        f.write(np.ascontiguousarray(im,dtype=np.uint8).tobytes())

def capture_contact(folder,label,obs,c,step,before,after,action):
    i=c.robot
    pose=obs["base_pose_world"][i]
    r=rotation_wxyz(pose[3:])
    tips=c.tips(obs,i)
    j=int(np.argmin(tips[:,2]))
    side=("left","right")[j]
    names=("gripper_finger_"+side+"_link","gripper_fingertip_"+side+"_link",
           "aruco_fingertip_"+side+"_link")
    boxes=[]
    for link,name,lo,hi in c.physical.boxes:
        if name not in names: continue
        t=c.transforms[i][link]
        corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        world=(corners@t[:3,:3].T+t[:3,3])@r.T+pose[:3]
        boxes.append((name,world))
    if not boxes: raise ValueError("No lower finger boxes")
    all_corners=np.concatenate([p for _,p in boxes])
    box_lowest=all_corners[np.argmin(all_corners[:,2])]
    mesh_parts=[(name,p@r.T+pose[:3]) for name,p in c.finger_vertices(obs,side)]
    vertices=np.concatenate([p for _,p in mesh_parts])
    lowest=vertices[np.argmin(vertices[:,2])]
    # Local table patch under the finger and insertion corridor. World Z
    # is the controller's independently estimated support height.
    local=(vertices-pose[:3])@r
    x0=min(local[:,0].min(),c.edge_x)-.04
    x1=max(local[:,0].max(),c.edge_x)+.10
    y0=local[:,1].min()-.05; y1=local[:,1].max()+.05
    def plane(xy):
        p=np.c_[np.asarray(xy),np.zeros(len(xy))]@r.T+pose[:3]
        p[:,2]=c.table_z
        return p
    patch=plane([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
    edge=plane([[c.edge_x,y0],[c.edge_x,y1]])
    foot=lowest.copy(); foot[2]=c.table_z
    meta=dict(observation_step=step,controller_step=c.total,phase_before=before,
        phase_after=after,simulation_time_s=float(obs["simulation_time_s"]),
        next_action=action.tolist(),robot=i,lower_side=side,table_z_m=float(c.table_z),
        fabric_z_m=float(c.surface[i]),lowest_box_corner_world_m=box_lowest.tolist(),
        lowest_mesh_vertex_world_m=lowest.tolist(),
        box_clearance_m=float(box_lowest[2]-c.table_z),
        mesh_component_extrema=[dict(component=name,vertex_count=len(p),lowest_world_z_m=float(p[:,2].min())) for name,p in mesh_parts],
        measured_lower_tip_world_m=tips[j].tolist(),
        mesh_clearance_m=float(lowest[2]-c.table_z),
        controller_clearance_m=float(c.geometry(obs,i)-c.table_z),
        estimated_edge_base_x_m=float(c.edge_x),
        boxes=[dict(component=name,corners_world_m=p.tolist()) for name,p in boxes],
        table_patch_world_m=patch.tolist(),views=[])
    np.savez_compressed(folder/(label+".npz"),**obs)
    for k in (0,1):
        cam=k+3
        raw=np.asarray(obs["rgb"][cam,:,:,:3],np.uint8).copy()
        im=raw.copy(); h,w=im.shape[:2]
        def uv(p):
            return project(np.asarray(p),obs["base_pose_world"][k],c.matrix,h,w,c.hfov)
        q,z=uv(patch)
        for a,b in ((0,1),(1,2),(2,3),(3,0)):
            if min(z[a],z[b])>0: line(im,q[a],q[b],[0,255,255])
        q,z=uv(edge)
        if min(z)>0: line(im,q[0],q[1],[255,255,0])
        for name,p in boxes:
            q,z=uv(p)
            for a in range(8):
                for bit in (1,2,4):
                    b=a^bit
                    if a<b and min(z[a],z[b])>0: line(im,q[a],q[b],[255,80,220])
        # Mesh point overlay, in addition to conservative wireframe boxes.
        q,z=uv(vertices)
        good=(z>0)&np.isfinite(q).all(axis=1)
        pixels=np.rint(q[good]).astype(int)
        pixels=pixels[(pixels[:,0]>=0)&(pixels[:,0]<w)&(pixels[:,1]>=0)&(pixels[:,1]<h)]
        im[pixels[:,1],pixels[:,0]]=[180,80,255]
        q,z=uv([lowest,foot,tips[j]])
        if min(z[:2])>0: line(im,q[0],q[1],[255,140,0])
        if z[0]>0: marker(im,q[0],[255,140,0])
        if z[2]>0: marker(im,q[2],[0,255,0],ring=True)
        samples=[]
        for name,p,d in zip(("lowest_mesh_vertex","table_below_vertex","measured_tip"),q,z):
            row=dict(kind=name,uv=p.tolist() if np.isfinite(p).all() else None,optical_depth_m=float(d))
            if np.isfinite(p).all():
                x,y=np.rint(p).astype(int)
                if 0<=x<w and 0<=y<h and bool(np.asarray(obs["depth_valid"][cam,y,x]).item()):
                    actual=float(np.asarray(obs["depth"][cam,y,x]).item())
                    if np.isfinite(actual): row.update(observed_depth_m=actual,projected_minus_observed_m=float(d-actual))
            samples.append(row)
        meta["views"].append(dict(camera=cam,samples=samples))
        ppm(folder/f"{label}_head{k}_raw.ppm",raw)
        ppm(folder/f"{label}_head{k}_overlay.ppm",im)
    (folder/(label+".json")).write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
