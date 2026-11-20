"""Index immutable sources, configuration and verification evidence for reproduction."""
from pathlib import Path
import re
import subprocess

from t5_adaptation.common import atomic_json, file_hash, read_json
from .paths import CODE, FEW_RELEASE, PROJECT, ROOT


def write():
    smoke=read_json(ROOT/"smoke/passed.json")
    rev=smoke["release"]
    source=ROOT/"releases"/rev
    patterns=("direct_l5/*.py","posttrain/*.py","src/modules/*.py","src/utils/*.py","src/train_step.py","src/configs/config.py",
              "teacher_qualification/scorer.py","equal_length/objective.py","method_b_losses/losses.py","method_b_losses/anchors.py","pa_fluency/objective.py")
    files={str(p.relative_to(source)):file_hash(p) for pattern in patterns for p in sorted(source.glob(pattern))}
    atomic_json(ROOT/"TRAINING_RELEASE.json",{"commit":rev,"workspace":str(source),"files":files,"config_sha256":smoke["plan_sha256"],
        "resolved_config":str(ROOT/"plan.json"),"smoke_sha256":file_hash(ROOT/"smoke/passed.json"),"gate_completed_posix":smoke["end"],
        "initial_live_and_ema_hash":read_json(ROOT/"INPUTS.json")["ELF-Base"]["ema_state_hash"],"checkpoint_updates":[500,1000,1500,2000]})
    report_rev=CODE.name if re.fullmatch(r"[a-f0-9]{40}",CODE.name) else subprocess.check_output(["git","-C",str(CODE),"rev-parse","HEAD"],text=True).strip()
    report_files=("report.py","curves.py","compute.py","observe.py","provenance.py","short_check.py","checkpoints.py","REPRODUCE.md")
    feature_submit=next((ROOT/"jobs").glob("elf_dl5_features_control_*.submission.json"))
    eval_rev=Path(read_json(feature_submit)["workdir"]).name
    atomic_json(ROOT/"REPORTING_RELEASE.json",{"git":report_rev,"worktree":str(CODE),
        "files":{str(Path("direct_l5")/n):file_hash(CODE/"direct_l5"/n) for n in report_files},"training_release":rev,
        "evaluation_release":eval_rev,"original_generation_release":FEW_RELEASE.name,
        "original_mauve_code":{n:file_hash(PROJECT/"mauve_pilot"/n) for n in ("features.py","score.py","common.py","protocol.json","deps.lock")}})
