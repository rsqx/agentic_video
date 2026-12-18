"""Exercise multi-task LLM scheduling without loading models or video tools."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from baseline.config import load_config
from baseline.agents.router import Router
from baseline.orchestrator.experience import ExperienceStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="deepseek", choices=["deepseek", "glm", "zhipu", "minimax", "myds"])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    cfg = load_config(backend=args.llm)
    router_cfg = cfg["agents"]["router"]
    if args.offline:
        router_cfg["type"] = "offline"
    router = Router(router_cfg, {**cfg["llm"], "data": cfg["llm_cfg"]})
    experience = ExperienceStore(router_cfg["schedule_experience_path"],
                                 use_image_history=router_cfg.get("use_image_history", False))
    print(f"experience domain={experience.domain} path={experience.provenance.get('path')}")
    for agenda in (["denoising", "brightening"], ["dehazing", "deraining", "super-resolution"]):
        plan = router.schedule(list(agenda), experience)
        print(f"agenda={agenda}; plan={plan}")
        print(f"reroute={router.reschedule(plan[0], plan, experience, [{'task': plan[0], 'status': 'rejected'}])}")


if __name__ == "__main__":
    main()
