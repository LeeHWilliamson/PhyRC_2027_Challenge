"""Passive, public RGB-D circumferential fabric evidence; not a threading certificate."""
import numpy as np
from geometry import rotation_wxyz
from perception import blue_mask
from occupancy_nav import Grid
from robot_mask_model import RobotMaskModel
from entry_geometry import hand_shapes
from approach_mapping import free_space_evidence

SECTORS = ["top", "top_right", "right", "bottom_right",
           "bottom", "bottom_left", "left", "top_left"]
OFFSETS = (0., .05, .10)  # toward elbow from frozen hand center


def sector_counts(points, center, basis, radii, offset):
    """Voxel counts in a thin axial slab and an elliptical radial shell."""
    q = (np.asarray(points).reshape(-1, 3)-center) @ basis
    # basis is distal, lateral, up; proximal offsets have negative axial sign.
    radial = q[:, 1:] / radii[1:]
    rho = np.linalg.norm(radial, axis=1)
    keep = (abs(q[:, 0]+offset)<=.025)&(rho>=.8)&(rho<=2.5)
    q, radial = q[keep], radial[keep]
    if len(q):
        _, ix = np.unique(np.floor(q/.005).astype(int), axis=0, return_index=True)
        radial = radial[ix]
    angle = np.arctan2(radial[:,0], radial[:,1])
    bins = np.floor((angle+np.pi/8)/(np.pi/4)).astype(int)%8
    return np.bincount(bins, minlength=8)


class HandCoverage:
    def __init__(self, params):
        self.matrix = np.asarray(params["head_base_from_optical"], float)
        self.hfov = float(params.get("horizontal_fov_deg", 70.))
        self.model = RobotMaskModel.load(params["robot_mask_model_path"], .025)
        self.refs = None

    def freeze(self, obs, reference):
        fits = {h["side"]:h for h in hand_shapes(obs,self.matrix,self.hfov,self.model,reference)}
        rows = []
        for h in sorted(reference["hands"], key=lambda x:x["side"]):
            fit = fits.get(h["side"])
            if fit is None:
                f = np.r_[reference["forward_xy"],0.]  # human forward points distally
                f /= np.linalg.norm(f)
                lateral = np.cross([0.,0.,1.],f)
                fit = dict(center_world_m=h["center_world_m"],
                           basis=np.stack([f,lateral,[0.,0.,1.]],axis=1).tolist(),
                           radii_m=[.04,.035,.035])
                source = "coarse_prior"
            else:
                source = "visible_fit"
            rows.append(dict(side=h["side"], source=source,
                             center_world_m=fit["center_world_m"],basis=fit["basis"],
                             radii_m=fit["radii_m"]))
        self.refs = rows

    def sample(self, obs, reference):
        if self.refs is None:
            self.freeze(obs,reference)
        prepared = self.model.prepare(obs,runtime=True)
        if self.model.runtime_hold:
            return dict(status="unknown",reason="robot FK mismatch",reference=self.refs)
        grid = Grid(np.asarray(reference["hand_midpoint_world_m"])[:2] if
                    "hand_midpoint_world_m" in reference else
                    np.mean([h["center_world_m"][:2] for h in reference["hands"]],axis=0))
        grid.robot_geometry = self.model
        clouds = []
        for i in (0,1):
            k=i+3
            rgb=obs["rgb"][k]; z=obs["depth"][k,...,0]
            valid=obs["depth_valid"][k,...,0].astype(bool)&np.isfinite(z)&(z>.08)&(z<8.)
            v,u=np.nonzero(valid&blue_mask(rgb))
            h,w=z.shape; f=w/(2*np.tan(np.deg2rad(self.hfov)/2))
            d=z[v,u]
            p=np.column_stack(((u-(w-1)/2)*d/f,(v-(h-1)/2)*d/f,d))
            pose=np.asarray(obs["base_pose_world"][i],float)
            p=(p@self.matrix[:3,:3].T+self.matrix[:3,3])@rotation_wxyz(pose[3:]).T+pose[:3]
            clouds.append(p[~grid.robot_mask(p,obs,prepared)])
        merged=np.concatenate(clouds)
        result=[]
        angles=np.arange(8)*np.pi/4
        # Three radial probes per sector; absence of returns is not free space.
        for ref in self.refs:
            c=np.asarray(ref["center_world_m"]); b=np.asarray(ref["basis"])
            r=np.asarray(ref["radii_m"])
            sections=[]
            for offset in OFFSETS:
                counts=sector_counts(merged,c,b,r,offset)
                camera_counts=[sector_counts(p,c,b,r,offset).tolist() for p in clouds]
                probes=np.array([[-offset,np.sin(a)*r[1]*rr,np.cos(a)*r[2]*rr]
                                 for a in angles for rr in (1.1,1.6,2.1)])
                clear=free_space_evidence(c+probes@b.T,obs,self.matrix,self.hfov,margin=.015).reshape(8,3).sum(axis=1)
                states=["fabric" if n>=3 else "sampled_free" if n==0 and k==3 else "unknown"
                        for n,k in zip(counts,clear)]
                sections.append(dict(proximal_offset_m=offset,voxel_counts=counts.tolist(),
                    camera_voxel_counts={"3":camera_counts[0],"4":camera_counts[1]},
                    free_probe_counts=clear.tolist(),states=states,
                    opposing_vertical_fabric=bool(counts[0:2].sum()+counts[7]>=3 and counts[3:6].sum()>=3)))
            result.append(dict(side=ref["side"],sections=sections))
        return dict(status="sampled",reference=self.refs,sector_order=SECTORS,hands=result)
