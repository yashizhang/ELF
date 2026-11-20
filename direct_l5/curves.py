"""Plot all official clustering curves at both generation budgets."""
import csv
import sys
from .paths import ART, ROOT

sys.path.append(str(ART/"elf_pivot_20261116/report_deps"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot():
    with (ROOT/"mauve/divergence_curves.csv").open() as f: points=list(csv.DictReader(f))
    colors={"Base":"#505a66","Control":"#267b92","V1":"#b85b13","V2":"#6850a1"}
    styles={"Base":":","Control":"--","V1":"-","V2":"-."}
    fig,axes=plt.subplots(2,3,figsize=(10.8,6.9),sharex=True,sharey=True)
    for row,steps in enumerate((4,32)):
        for seed in (0,1,2):
            ax=axes[row,seed]
            detail=ax.inset_axes([.39,.39,.55,.55]) if steps==4 else None
            for arm,color in colors.items():
                subset=[r for r in points if (r["arm"],int(r["steps"]),int(r["clustering_seed"]))==(arm,steps,seed)]
                assert len(subset)==27
                x,y=([float(r[k]) for r in subset] for k in ("x","y"))
                for part in ((ax,detail) if detail is not None else (ax,)):
                    part.plot(x,y,color=color,linestyle=styles[arm],linewidth=1.5,label=arm)
            ax.set_aspect("equal")
            ax.set(xlim=(0,1.01),ylim=(0,1.01),xticks=[0,.5,1],yticks=[0,.5,1])
            ax.grid(alpha=.16)
            if detail is not None:
                detail.set(xlim=(0,.12),ylim=(0,.12),xticks=[0,.1],yticks=[0,.1])
                detail.tick_params(labelsize=6)
                detail.grid(alpha=.16)
            if row==0: ax.set_title(f"Clustering seed {seed}",fontsize=11)
            if seed==0: ax.set_ylabel(f"SDE-{steps}",fontsize=11)
    fig.subplots_adjust(left=.11,right=.985,top=.91,bottom=.18,hspace=.13,wspace=.14)
    fig.text(.023,.53,"exp[−5 KL(OWT ‖ mixture)]",rotation=90,ha="center",va="center",fontsize=11)
    fig.text(.54,.115,"exp[−5 KL(generated ‖ mixture)]",ha="center",fontsize=11)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.53,.025))
    fig.savefig(ROOT/"mauve/divergence_curves.png",dpi=170,bbox_inches="tight",facecolor="white")
    plt.close(fig)
