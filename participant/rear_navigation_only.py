"""Stop after front navigation and wrist preparation, before target selection."""
from rear_collar_footprint import RearCollarFootprint

class RearNavigationOnly(RearCollarFootprint):
    def reset(self):
        super().reset()
        self.staged=False

    def status(self,obs):
        status=super().status(obs)
        if self.phase=="locate":
            self.staged=True
            self.result["completion"]="Front staging finished; no grasp attempted"
            return "success"
        return status

def make_controller(params):
    return RearNavigationOnly(params)
