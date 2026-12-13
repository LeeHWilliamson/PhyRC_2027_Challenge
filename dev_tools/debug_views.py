"""Human-only local debug views. Never use as policy/training inputs.

Robot cameras use public poses; garment cameras read live simulator cloth
vertices exclusively for human inspection. Nothing is returned to the policy.
No physics, object transforms or official sensor configuration are modified.
"""
import struct
import zlib
import numpy as np
from geometry import rotation_wxyz, base_to_world


def png(path, rgb):
    rgb = np.ascontiguousarray(rgb[:,:,:3], dtype=np.uint8)
    h,w = rgb.shape[:2]
    def chunk(kind, data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data)&0xffffffff)
    raw = b"".join(b"\x00"+row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))


class DebugViews:
    def __init__(self, env, size=512):
        from pxr import UsdGeom, Gf
        import omni.replicator.core as rep
        self.env=env
        self.size=size
        self.items=[]
        self.root="/World/LocalDebugViews"
        try:
            for name in ("side","front","oblique","robot0_top","robot1_top","shirt_top","shirt_front45"):
                cam=UsdGeom.Camera.Define(env.stage,self.root+"/"+name)
                cam.CreateProjectionAttr("perspective")
                cam.CreateHorizontalApertureAttr(20.955)
                cam.CreateVerticalApertureAttr(20.955)
                cam.CreateFocalLengthAttr(20.955/(2*np.tan(np.deg2rad(55)/2)))
                cam.CreateClippingRangeAttr(Gf.Vec2f(.03,20.))
                item={"name":name,"op":cam.AddTransformOp()}
                self.items.append(item)
                item["product"]=rep.create.render_product(str(cam.GetPath()),(size,size))
                item["rgb"]=rep.AnnotatorRegistry.get_annotator("rgb")
                item["rgb"].attach([item["product"]])
        except Exception:
            self.close()
            raise

    def garment_view_geometry(self):
        """Live cloth center and approximate front direction, no perception."""
        clouds=[]
        for cloth in self.env.cloths:
            points=cloth.get_world_positions()
            if hasattr(points,"detach"): points=points.detach().cpu().numpy()
            points=np.asarray(points,dtype=float).reshape(-1,3)
            points=points[np.isfinite(points).all(axis=1)]
            if len(points): clouds.append(points)
        if not clouds: return None
        p=np.concatenate(clouds,axis=0)
        center=(p.min(axis=0)+p.max(axis=0))/2
        q=p-p.mean(axis=0)
        _,_,axes=np.linalg.svd(q,full_matrices=False)
        up=np.array([0.,0.,1.])
        # For suspended fabric, look toward its approximate broad face.
        # For tabletop fabric, look from the narrower end (usually the hem).
        if len(axes)==3 and abs(axes[-1]@up)<.65:
            inward=axes[-1,:2].copy()
        else:
            _,_,xy_axes=np.linalg.svd(q[:,:2],full_matrices=False)
            inward=xy_axes[0].copy()
            along=q[:,:2]@inward
            across=q[:,:2]@xy_axes[1]
            lo=across[along<=np.quantile(along,.25)]
            hi=across[along>=np.quantile(along,.75)]
            if np.ptp(lo)>np.ptp(hi): inward=-inward
        norm=np.linalg.norm(inward)
        inward=inward/norm if norm>1e-8 else np.array([0.,1.])
        return center,np.r_[inward,0.]

    def capture(self, folder, label, obs, robot):
        from pxr import Gf
        from Policy.sensors import look_at
        import omni.replicator.core as rep
        pose=np.asarray(obs["base_pose_world"][robot],dtype=float)
        grasp=base_to_world(obs["grasp_pose_base"][robot,:3],pose)
        r=rotation_wxyz(pose[3:])
        forward=r[:,0].copy()
        forward[2]=0.
        forward/=np.linalg.norm(forward)
        left=np.cross([0.,0.,1.],forward)
        up=np.array([0.,0.,1.])
        # Track the wrist and include the table edge and nearby arm.
        target=grasp-.10*up-.10*forward
        offsets=(1.15*left+.12*up,1.25*forward+.15*up, .80*forward+.95*left+.85*up)
        t=float(self.env.world.current_time)
        placements={}
        for item,offset in zip(self.items[:3],offsets):
            placements[item["name"]]=(target+offset,target,up)
        for i in (0,1):
            base=np.asarray(obs["base_pose_world"][i,:3],float)
            center=base.copy(); center[2]=.6
            placements[f"robot{i}_top"]=(center+np.array([0.,0.,3.]),center,np.array([0.,1.,0.]))
        garment=self.garment_view_geometry()
        if garment is not None:
            center,inward=garment
            placements["shirt_top"]=(center+2.1*up,center,inward)
            placements["shirt_front45"]=(center-1.5*inward+1.5*up,center,up)
        active=[item for item in self.items if item["name"] in placements]
        for item in active:
            eye,aim,camera_up=placements[item["name"]]
            matrix=look_at(eye,aim,camera_up)
            item["op"].Set(Gf.Matrix4d(matrix.T.tolist()))
        self.env.world.render()
        rep.orchestrator.step(rt_subframes=4,delta_time=0.,pause_timeline=False,wait_for_render=True)
        if abs(float(self.env.world.current_time)-t)>1e-9:
            raise RuntimeError("Debug rendering advanced simulation time")
        for item in active:
            rgb=np.asarray(item["rgb"].get_data())
            if rgb.shape not in ((self.size,self.size,3),(self.size,self.size,4)):
                raise RuntimeError(f"Unexpected debug RGB shape {rgb.shape}")
            name=item["name"]
            prefix=f"{label}_r{robot}" if name in ("side","front","oblique") else label
            png(folder/f"{prefix}_{name}.png",rgb)

    def close(self):
        for item in self.items:
            if "rgb" in item:
                try: item["rgb"].detach([item["product"]])
                except Exception: pass
            if "product" in item:
                try: item["product"].destroy()
                except Exception: pass
        self.items.clear()
        try: self.env.stage.RemovePrim(self.root)
        except Exception: pass
