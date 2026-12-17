from assessment import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
D=ROOT/'figures';D.mkdir(exist_ok=True)
C='#196E71';BURN='#B35D36';S='#566D93';K='#213545';G='#7C7353';PALE='#E2EBEA';GRAY='#A2ACB1'
colors=[GRAY,G,S,C,G,S,C,'#0E4C4E']
labels=['FEM','3U bias','3U GP','3U NN','Local bias','Local GP','Local NN','Adapted NN']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8.5,'axes.labelsize':9,
    'axes.titlesize':10,'axes.titleweight':'bold','axes.titlepad':8,'axes.labelcolor':K,'text.color':K,'axes.edgecolor':GRAY,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.color':K,'ytick.color':K,'xtick.major.size':3,
    'ytick.major.size':3,'legend.frameon':False,'legend.fontsize':8,'pdf.fonttype':42,'savefig.facecolor':'white','svg.fonttype':'none'})
def export(fig,name,check=True):
    fig.canvas.draw()
    fig.savefig(D/(name+'.pdf'),dpi=400)
    fig.savefig(D/(name+'.png'),dpi=360)
    plt.close(fig)
