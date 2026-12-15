"""Private simulator telemetry for human debugging ONLY.
Never import from participant policy, training data, or action generation.
Read existing compliance state after each native control tick; no physics changes.
"""
import json
import math

class ClothLoadDiagnostics:
    def __init__(self,env,folder):
        self.env=env
        self.path=folder/"cloth_load_private.jsonl"
        self.stream=self.path.open("w",buffering=1)
        self.original=env._tick
        self.step=0
        self.phase="initial"
        self.action=None
        self.tick=0
        self.rows=[]
        self.error=None
        env._tick=self.capture_tick

    @staticmethod
    def number(v):
        if v is None: return None
        v=float(v)
        return v if math.isfinite(v) else None

    def capture_tick(self,decoded):
        self.original(decoded)
        if self.error is not None: return
        try:
            rows=[]
            for i,rig in enumerate(self.env.rigs):
                st=rig["state"]
                held=st.get("grabbed") is not None
                c=st.get("_cloth_compliance",{})
                h=st.get("_compliance_history")
                valid=held and h is not None and h[0] is st.get("grabbed") and all(k in c for k in ("p95","p99","scale"))
                row=dict(robot=i,held=held,valid=valid,
                         admitted_base_local_m_s=[self.number(st.get("base_fwd")),self.number(st.get("base_strafe"))],
                         admitted_turn_rad_s=self.number(st.get("base_turn")))
                if valid:
                    row.update({k:self.number(c.get(k)) for k in ("p95","p99","scale","antiwindup")})
                    row["strain_growth_per_s"]=[self.number(x) for x in h[2]]
                rows.append(row)
            entry=dict(policy_step=self.step,control_tick=self.tick,phase=self.phase,
                       time_s=float(self.env.world.current_time),action=self.action,robots=rows)
            self.stream.write(json.dumps(entry,allow_nan=False)+"\n")
            self.rows.append(entry)
            self.tick+=1
        except Exception as exc:
            # Diagnostics must never terminate or change the policy trajectory.
            self.error=repr(exc)

    def close(self):
        self.env._tick=self.original
        self.stream.close()
        def summarize(rows):
            valid=[r for e in rows for r in e["robots"] if r["valid"]]
            result={"valid_robot_ticks":len(valid)}
            for key in ("p95","p99","scale","antiwindup"):
                values=[r[key] for r in valid if r[key] is not None]
                if values:
                    result[key]={"mean":sum(values)/len(values),"min":min(values),"max":max(values)}
            scales=[r["scale"] for r in valid if r["scale"] is not None]
            if scales:
                result["fraction_scale_below_0_5"]=sum(s<.5 for s in scales)/len(scales)
                result["fraction_scale_below_0_99"]=sum(s<.99 for s in scales)/len(scales)
            return result
        phases=sorted({e["phase"] for e in self.rows})
        return dict(development_only=True,policy_input=False,control_ticks=len(self.rows),
                    error=self.error,trace=self.path.name,
                    all=summarize(self.rows),
                    by_phase={p:summarize([e for e in self.rows if e["phase"]==p]) for p in phases},
                    first_second=summarize(self.rows[:60]),
                    first_two_seconds=summarize(self.rows[:120]),
                    note="Existing compliance strain samples are pre-physics measurements from the just-completed control tick. No calibrated traction magnitude is exposed; released or missing history excluded. Base strafe uses backend right-positive convention.")
