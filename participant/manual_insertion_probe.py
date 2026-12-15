"""Development probe: skip preparation, retain all V2 collision guards.
Public observations only; checkpoint restoration is external to controller.
"""
from bilateral_insertion import BilateralInsertion

class ManualInsertionProbe(BilateralInsertion):
    def reset(self):
        super().reset()
        self.diagnose_distal_margin=True
        self.distal_margin_only_count=0
        self.distal_margin_events=[]

    def initialize(self,obs):
        super().initialize(obs)
        if self.phase=="failure":
            return
        self.observe_rim(obs)
        self.result["manual_preparation_metrics"]=self.latest
        self.result["preparation_skipped"]=True
        self.start_advance(obs)

    def diagnostics(self,obs):
        out=super().diagnostics(obs)
        out.update(distal_margin_only_count=self.distal_margin_only_count,
                   distal_margin_events=self.distal_margin_events,
                   threading_verified=False)
        return out

def make_controller(params):
    return ManualInsertionProbe(params)
