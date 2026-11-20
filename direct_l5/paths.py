from pathlib import Path

PROJECT = Path("/home/toolkit/ELF")
ART = PROJECT / "artifacts"
ROOT = ART / "l5_elf_finetune_20261120"
OLD = ART / "posttrain_pilot_20261116"
FEW = ART / "elf_pivot_20261116/few_step"
FEW_RELEASE = FEW.parent / "evaluation_releases/135202e76f40a301323dd5dec444416ef5520750"
MAUVE = ART / "mauve_saved_outputs"
CODE = Path(__file__).resolve().parents[1]
ACCOUNT = "snow.research.er"
ARMS = ("Control", "V1", "V2")
