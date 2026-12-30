"""Figure 1: schematic of a feature map and of the quantum kernel computation. Needs a LaTeX installation."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap, to_rgb
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path

from style import save_figure

EL, AZ, ZM = 14, 25, 0.85  # elevation, azimuth and zoom of the surface
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                     "text.latex.preamble": r"\usepackage{amsmath}", "font.size": 10, "savefig.dpi": 450})
BLUE,ORANGE,INK,INK2="#44AA99","#882255","#191919","#666666"
W,H=5.4,4.25
fig=plt.figure(figsize=(W,H))
bg=fig.add_axes([0,0,1,1]); bg.set_xlim(0,W); bg.set_ylim(0,H); bg.axis("off")
mix=lambda c,t:tuple(np.array(to_rgb(c))*(1-t)+t)

# ---------- (a) data ----------
cols,rows=np.meshgrid(np.arange(8),np.arange(10)); X=cols.ravel()-3.5; Y=rows.ravel()-4.5
def f(x,y):
    g=lambda y0:np.exp(-((x/2.6)**2+((y-y0)/1.2)**2)/1.5)
    return g(2.5)+g(-2.5)
lab=np.zeros(80,bool)
for r0 in (2,7):
    for dr,(a,b) in {-1:(2,5),0:(1,6),1:(2,5)}.items():
        lab|=(rows.ravel()==r0+dr)&(cols.ravel()>=a)&(cols.ravel()<=b)
Z=f(X,Y); print("orange min",Z[lab].min(),"blue max",Z[~lab].max()); assert Z[lab].min()>Z[~lab].max()
P=(Z[lab].min()+Z[~lab].max())/2
bg.text(0.02,H-0.17,"(a)",fontsize=11)
px,py=0.55+(X+3.5)*0.175,2.42+(Y+4.5)*0.148
bg.scatter(px+.012,py-.014,s=25,color="k",alpha=.13,lw=0)
for m,c in((~lab,BLUE),(lab,ORANGE)):
    bg.scatter(px[m],py[m],s=22,color=c,lw=0); bg.scatter(px[m]-.012,py[m]+.013,s=3.5,color="w",alpha=.55,lw=0)
bg.text(px.mean(),H-0.2,"Input space",ha="center"); 
bg.add_patch(FancyArrowPatch((2.02,3.1),(2.62,3.1),arrowstyle="-|>,head_length=5,head_width=2.4",mutation_scale=1.2,lw=1.3,color=INK,shrinkA=0,shrinkB=0))
bg.text(2.31,3.2,r"$\boldsymbol{\phi}$",ha="center",fontsize=12)
ax=fig.add_axes([0.402,0.425,0.68,0.68],projection="3d",computed_zorder=False); ax.patch.set_alpha(0)
g=np.linspace(-1,1,521); GX,GY=np.meshgrid(g*4.3,g*5.3); GZ=f(GX,GY)
cm=LinearSegmentedColormap.from_list("s",[(0,mix(BLUE,.72)),(P/1.05*.8,mix(BLUE,.45)),(P/1.05*1.15,mix(ORANGE,.6)),(1,mix(ORANGE,.25))])
rgb=LightSource(azdeg=320,altdeg=50).shade(GZ,cmap=cm,vert_exag=2.2,dx=.0165,dy=.02,blend_mode="soft",vmin=0,vmax=1.05)
def surf(mask,zo):
    c=rgb.copy(); c[...,3]=np.where(mask,1,0); z=np.where(mask,np.minimum(GZ,P) if zo==1 else np.maximum(GZ,P),np.nan)
    ax.plot_surface(GX,GY,z,facecolors=c,rstride=2,cstride=2,lw=0,antialiased=False,shade=False,zorder=zo,rasterized=True)
surf(GZ<=P+.05,1)
BA=np.array([8.6,10.6,6.2]); sc=BA/np.array([8.6,10.6,1.05])
el,az=np.radians(EL),np.radians(AZ); vd=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
def visible(x,y):  # march from the point towards the viewer; hidden if the surface is in the way
    st=(vd/sc)[:,None]*np.linspace(.35,14,500); return ~np.any(f(x+st[0],y+st[1])>f(x,y)+.015+st[2]+.01)
vis=np.array([visible(a,b) for a,b in zip(X,Y)]); print("hidden",(~vis).sum())
pts=dict(depthshade=False,lw=.35,edgecolors="w")
m=~lab&vis; ax.scatter(X[m],Y[m],Z[m]+.015,s=13,color=BLUE,zorder=2,**pts)
qx,qy=np.meshgrid([-4.6,4.6],[-5.6,5.6]); ax.plot_surface(qx,qy,0*qx+P,color="#8a8f98",alpha=.32,lw=0,shade=False,zorder=3)
ax.plot([-4.6,4.6,4.6,-4.6,-4.6],[-5.6,-5.6,5.6,5.6,-5.6],[P]*5,color="#6d727b",lw=.6,zorder=3)
surf(GZ>=P-.006,4)
m=lab&vis; ax.scatter(X[m],Y[m],Z[m]+.02,s=13,color=ORANGE,zorder=6,**pts)
ax.set_axis_off(); ax.view_init(EL,AZ); ax.set_box_aspect((8.6,10.6,6.2),zoom=ZM); ax.set_xlim(-4.3,4.3,auto=False); ax.set_ylim(-5.3,5.3); ax.set_zlim(0,1.05)
top=fig.add_axes([0,0,1,1]); top.set_xlim(0,W); top.set_ylim(0,H); top.axis("off"); top.patch.set_alpha(0)
top.text(4.0,H-0.2,"Feature space",ha="center")

# ---------- (b) ----------
def shadow(mk,n=7,d=.028,a=.022):
    for k in range(n): bg.add_patch(mk(k*.011,d))
bg.text(0.02,1.98,"(b)",fontsize=11)
def blob(cx,cy,rx,ry,c,seed):
    r=np.random.default_rng(seed); t=np.linspace(0,2*np.pi,721); K=8
    ph=np.arange(K)*2*np.pi/K+r.uniform(-.1,.1,K)+.2; d=r.uniform(.6,.68,K); q=r.uniform(.36,.42,K)
    D=t[:,None]-ph; v=q**2-(d*np.sin(D))**2
    R=np.where((v>0)&(np.cos(D)>0),d*np.cos(D)+np.sqrt(np.clip(v,0,None)),0)
    rad=np.log(np.exp(38*R).sum(1))/38  # soft union of the lobes: rounded notches
    p=np.c_[rx*rad*np.cos(t),ry*rad*np.sin(t)]
    for k in range(8): bg.add_patch(PathPatch(Path(p*(1+.012*k)+[cx+.025,cy-.035]),fc="k",alpha=.022,lw=0,zorder=1))
    n=300; u,v=np.meshgrid(np.linspace(-1.2,1.2,n),np.linspace(-1.2,1.2,n))
    s=np.clip(np.hypot(u+.35,v-.45)/1.7,0,1)[...,None]
    im=np.array(mix(c,.86))*(1-s)+np.array(mix(c,.5))*s
    pp=PathPatch(Path(p+[cx,cy]),fc="none",ec=mix(c,.15),lw=.8,zorder=3); 
    h=bg.imshow(im,extent=(cx-1.2*rx,cx+1.2*rx,cy-1.2*ry,cy+1.2*ry),origin="lower",zorder=2,aspect="auto"); bg.add_patch(pp); h.set_clip_path(pp)
blob(.68,1.0,.5,.62,"#6f62b5",3); blob(2.2,1.0,.66,.66,"#1f9e93",8)
bg.set_xlim(0,W); bg.set_ylim(0,H)
bg.text(.68,.12,"Input space",ha="center"); bg.text(2.2,.12,"Operator space",ha="center")
bg.text(1.42,1.98,"Quantum feature mapping",ha="center"); bg.text(4.25,1.98,"Quantum kernel computation",ha="center")
dot=lambda x,y:bg.plot(x,y,"o",ms=3.6,color=INK,zorder=6,mec="w",mew=.4)
A=[(.70,1.18),(.67,.80)]; B=[(2.07,1.36),(1.78,.68)]
for (a,b,s,t) in((A[0],B[0],r"$\chi_i$",r"$A(\chi_i)$"),(A[1],B[1],r"$\chi_j$",r"$A(\chi_j)$")):
    dot(*a);dot(*b); bg.text(a[0]-.08,a[1],s,ha="right",va="center",zorder=6); bg.text(b[0]+.09,b[1]+(.02 if s=="$\\chi_i$" else -.03),t,va="center",zorder=6)
    bg.add_patch(FancyArrowPatch(a,b,connectionstyle="arc3,rad=%g"%(-.24 if s==r"$\chi_i$" else -.17),arrowstyle="-|>,head_length=4.5,head_width=2",lw=1,color=INK,shrinkA=3.5,shrinkB=3.5,zorder=5))
bg.add_patch(FancyArrowPatch(B[0],B[1],arrowstyle="<|-|>,head_length=4,head_width=1.8",lw=1,color=ORANGE,shrinkA=4,shrinkB=4,zorder=5))
bg.text(1.975,1.0,r"$\mathrm{Tr}[A(\chi_i)A(\chi_j)]$",va="center",fontsize=8,zorder=6)
ys=[1.6,1.33,1.06,.79]; x0,x1=3.32,5.12
for k,y in enumerate(ys):
    bg.plot([x0,x1 if k else 4.98],[y,y],color=INK,lw=.9,zorder=2); bg.text(3.24,y,"C" if k==0 else "A",ha="center",va="center",fontsize=9,zorder=4)
bg.add_patch(Ellipse((3.24,1.195),.25,1.14,fc="#f3f4f6",ec=INK2,lw=.7,zorder=3)); bg.text(3.0,1.195,r"$\rho_0$",ha="center",va="center")
def box(x,y,w,h,fc,ec,t,z=4,fs=10):
    for k in range(7): bg.add_patch(FancyBboxPatch((x-.008*k+.02,y-.008*k-.028),w+.016*k,h+.016*k,boxstyle="round,pad=0,rounding_size=.05",fc="k",alpha=.022,lw=0,zorder=z-.5))
    bg.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.05",fc=fc,ec=ec,lw=.8,zorder=z)); bg.text(x+w/2,y+h/2,t,ha="center",va="center",zorder=z+1,fontsize=fs)
box(3.47,.68,.58,1.03,"#e3f9e3","#7fae7f",r"$V(\chi_i)$"); box(4.2,.68,.62,1.03,"#fdefe3","#d0a27e",r"$V^\dagger(\chi_j)$")
box(4.97,1.49,.3,.22,"w",INK,"")
bg.add_patch(Arc((5.12,1.535),.2,.2,theta1=15,theta2=165,color=INK,lw=.9,zorder=6)); bg.add_patch(FancyArrowPatch((5.12,1.535),(5.205,1.68),arrowstyle="-|>,head_length=2.2,head_width=1.1",lw=.8,color=INK,shrinkA=0,shrinkB=0,zorder=7))
box(3.78,.2,.8,.26,mix(ORANGE,.8),mix(ORANGE,.2),r"$k(\chi_i,\chi_j)$")
kw=dict(color="#24786a",lw=1.1,zorder=5)
bg.plot([5.2,5.2],[1.49,.33],**kw); bg.add_patch(FancyArrowPatch((5.2,.33),(4.58,.33),arrowstyle="-|>,head_length=4.5,head_width=2",shrinkA=0,shrinkB=1,**kw))
bg.plot([3.1,3.1],[.33,.33],**kw)
bg.add_patch(FancyArrowPatch((3.78,.33),(2.6,.9),connectionstyle="angle,angleA=180,angleB=90,rad=5",arrowstyle="<|-|>,head_length=4.5,head_width=2",shrinkA=1,shrinkB=1,**kw))
save_figure(fig, "fig1_kernel_concept", png_dpi=300)
