"""Compare equal amounts of navigation work after warmup."""
import argparse
import json
from pathlib import Path


def summarize(root, paired):
    def interval(name):
        path = root/"pair_b.json" if name=="pair_b" else root/name/"trial_0000/report.json"
        r = json.loads(path.read_text())
        if r["status"]!="timeout" or r["steps"]!=140 or r["seed"]!=47:
            raise ValueError(f"{name} did not complete the intended 140-step timing window")
        start, end = r["loop_start_s"], r["loop_end_s"]
        if end<=start:
            raise ValueError("Invalid benchmark clock")
        print(f"{name}: {120/(end-start):.2f} steps/s, policy inference {r['diagnostics']['inference_s']:.2f}s over 140 steps")
        return start, end

    a,b = interval("views")
    c,d = interval("lean")
    print(f"Single worker speed ratio without debug cameras: {(b-a)/(d-c):.2f}x", flush=True)
    if paired:
        x,y = interval("pair_a")
        u,v = interval("pair_b")
        overlap = max(0,min(y,v)-max(x,u))/max(y-x,v-u)
        if overlap<.8:
            print(f"Only {overlap:.0%} overlap. Inconclusive parallel result.")
            return
        ratio = 2*(d-c)/(max(y,v)-min(x,u))
        print(f"Paired throughput vs one lean worker: {ratio:.2f}x ({overlap:.0%} overlap)")
        print("Short navigation sample only. Check full-trial inference costs before scaling.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--paired",action="store_true")
    args=parser.parse_args()
    summarize(args.root,args.paired)
